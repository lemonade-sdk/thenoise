#!/usr/bin/env python
"""One codec at one shape: production, and production with the fused path switched off.

``vae_bench.py`` is the camera — every codec, a ladder of shapes, a snapshot to diff against.
This is the tool for the question a snapshot cannot answer: *why* one codec moved. It builds a
camera case, times the two arms around each other, attributes the pass to the codec's own
modules, and says whether the fused kernels were served by the HIP backend at all.

Two arms, and only two. ``fused`` is whatever the codec does on this machine; ``plain`` is the
same codec with ``fused_available`` answering no wherever a module holds that name — the gate
every fused walk here consults, so the second arm is the shipped code minus the fusion rather
than a reimplementation of it. An arm that is a reimplementation drifts from what it claims to
measure, and this repo has been misled by one, which is why ``--check`` exists.

    MIOPEN_FIND_MODE=FAST .venv/bin/python bench-scripts/vae_probe.py \\
        --models h3_video --ops encode --res 512x512 --frames 29
    MIOPEN_FIND_MODE=FAST .venv/bin/python bench-scripts/vae_probe.py \\
        --models ltx_video --ops decode --res 512x768 --frames 33 --repeats 5 --blocks

Arms are timed one group each per repeat, never one arm to completion and then the next: the
Halo drifts by several percent across a pass, and a ratio taken across passes is that drift.
What is reported is the paired difference — this group against the other arm's group from the
same repeat — with its spread, because that is the only quantity the drift cancels out of, and
a paired gain inside its own spread is not a gain.

``--blocks`` gives self time per module class: a child's milliseconds come out of its parent's,
because a codec's blocks nest and a resnet that reports its convolutions twice explains
nothing. This is how a conv win that vanishes end to end gets found — it was never the conv, it
was the code between the convs turning a channels-last tensor over, which costs 27 to 37 times
what it costs to lay it out the other way.
"""
from __future__ import annotations

import argparse
import contextlib
import inspect
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import torch
from comfy_kitchen.registry import registry

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vae_bench import DTYPES, FIXTURES, Ctx, Res, env_info  # noqa: E402

PLAIN, FUSED, AGAIN = "plain", "fused", "again"
#: The module classes a codec's cost is usually discussed in. ``--match`` narrows or widens it.
DEFAULT_MATCH = r"Block|Attention|Resample|Patch|Pack|Upsample|Downsample|Midblock|MidBlock"


# ---------------------------------------------------------------------------- arms
@contextlib.contextmanager
def arm(fused: bool):
    """Switch the fused path wherever a loaded codec asks about it, for one timed group.

    Every fused branch in ``thenoise.vae`` consults ``fused_available`` at call time — a codec
    that also threads a ``fused`` flag from its constructor still refuses when the answer is no
    — so answering no here is the shipped walk without the fusion. ``ltx_video`` latches the
    answer per device and dtype, so its cache goes with the switch: an arm that left it warm
    would time the other arm.
    """
    saved, latched = [], []
    switched = []
    for module in list(sys.modules.values()):
        name = getattr(module, "__name__", "")
        if not name.startswith("thenoise."):
            continue
        function = getattr(module, "fused_available", None)
        if callable(function):
            saved.append((module, function))
            module.fused_available = lambda *_a, **_k: fused
            switched.append(name)
        if callable(getattr(module, "_fused_at", None)):
            latched.append(module)
    for module in latched:
        module._fused_at.cache_clear()
    try:
        yield switched
    finally:
        for module, function in saved:
            module.fused_available = function
        for module in latched:
            module._fused_at.cache_clear()


def consults_gate(case) -> bool:
    """Does this codec ask ``fused_available`` while it runs?

    Deciding the arm from the module tree instead: a codec can hold the symbol imported and
    unused, and then the second arm is the same code twice, whose difference is machine drift
    wearing a gain's clothes — which is how a Wan table once showed +10% on a norm.
    """
    seen = []
    with arm(True) as switched:
        if not switched:
            return False
        real = {name: sys.modules[name].fused_available for name in switched}

        def counting(*args, **kwargs):
            seen.append(True)
            return True

        for name in switched:
            sys.modules[name].fused_available = counting
        try:
            case.run()
        except Exception:                   # a shape the box refuses says nothing either way
            pass
        finally:
            for name, function in real.items():
                sys.modules[name].fused_available = function
    return bool(seen)


# ------------------------------------------------------------------------ backends
@dataclass
class Spy:
    """Which backend took each fused call, counted per call and per distinct shape.

    kitchen declines a shape it does not want and runs torch instead, whose ``fp16_conv3d`` is a
    convolution plus a layout copy — so a run can measure neither the kernel nor the codec.
    Every fused VAE call goes through ``thenoise.vae.fused``, which is what makes this spy
    possible at all: it patches one module rather than each codec.
    """
    calls: Counter = field(default_factory=Counter)
    distinct: Counter = field(default_factory=Counter)
    shapes: dict = field(default_factory=dict)
    handles: list = field(default_factory=list)

    def install(self) -> None:
        module = sys.modules.get("thenoise.vae.fused")
        if module is None:
            return
        for op in ("fp16_conv3d", "group_norm_silu_pad3d"):
            real = getattr(module, op, None)
            if real is None:
                continue
            self.handles.append((module, op, real))
            setattr(module, op, self._wrap(op, real))

    def _wrap(self, op: str, real):
        signature = inspect.signature(real)

        def probe(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            weight = arguments.get("weight")
            short = ("pad" if weight is None else "norm+pad") if op.startswith("group") else "conv"
            key = (op, tuple(arguments["x"].shape), None if weight is None
                   else tuple(weight.shape), str(arguments.get("pad")
                                                 or arguments.get("stride")))
            backend = self.shapes.get(key)
            if backend is None:
                impl = registry.get_implementation(op, kwargs=arguments)
                backend = "hip" if impl.__module__.endswith(".hip") else "torch"
                self.shapes[key] = backend
                self.distinct[(short, backend)] += 1
            self.calls[(short, backend)] += 1
            return real(*args, **kwargs)
        return probe

    def remove(self) -> None:
        for module, op, real in self.handles:
            setattr(module, op, real)
        self.handles.clear()

    def report(self) -> str:
        if not self.calls:
            return "no fused op ran"
        rows: dict = {}
        for (short, backend), count in self.calls.items():
            rows.setdefault(short, []).append(
                f"{backend} {count} calls / {self.distinct[(short, backend)]} shapes")
        return "  ".join(f"{short}: " + ", ".join(sorted(back)) for short, back in
                         sorted(rows.items()))


# ------------------------------------------------------------------------- blocks
class _Call:
    __slots__ = ("key", "start", "stop", "children")

    def __init__(self, key: str, start):
        self.key, self.start, self.stop, self.children = key, start, None, []


@dataclass
class Blocks:
    """Self time per module class, from a pair of CUDA events per call.

    A forward hook cannot time anything on its own: by the time it runs, the block's work is
    only enqueued. So the pre hook records an event, the post hook records another, and nesting
    is kept as a tree so a parent can give its children's time back.
    """
    self_ms: dict = field(default_factory=dict)
    sums: dict = field(default_factory=dict)
    total_ms: float = 0.0
    calls: Counter = field(default_factory=Counter)
    armed: bool = False
    tree: list = field(default_factory=list)
    open: list = field(default_factory=list)
    pending: dict = field(default_factory=dict)
    handles: list = field(default_factory=list)

    @classmethod
    def attach(cls, root, pattern: str):
        self = cls()
        matcher = re.compile(pattern)

        def pre(module, args):
            if not self.armed:
                return
            event = torch.cuda.Event(True)
            event.record()
            call = _Call(type(module).__name__, event)
            self.pending[id(module)] = call
            self.open.append(call)

        def post(module, inputs, output):
            call = self.pending.pop(id(module), None)
            if call is None:
                return
            stop = torch.cuda.Event(True)
            stop.record()
            call.stop = stop
            # Unwind to this call: a child whose post hook never fired is dropped rather than
            # left to adopt the next sibling.
            while self.open and self.open[-1] is not call:
                self.open.pop()
            if self.open:
                self.open.pop()
            if self.open:
                self.open[-1].children.append(call)
            else:
                self.tree.append(call)
            self.calls[call.key] += 1

        for module in root.modules():
            if matcher.search(type(module).__name__):
                self.handles.append(module.register_forward_pre_hook(pre))
                self.handles.append(module.register_forward_hook(post))
        return self

    def collect(self) -> None:
        """Resolve the events and fold each child into its parent's total."""
        torch.cuda.synchronize()
        self.armed = False
        self.sums = {}

        def self_time(call: _Call) -> tuple[float, float]:
            """(self, total): what the call took, and what it took that its children also
            measured. The parent gives back the children's TOTALS — subtracting only their own
            time would leave every grandchild inside the parent's self, and the column would
            add up to more than the run did.
            """
            total = call.start.elapsed_time(call.stop)
            own = total - sum(self_time(child)[1] for child in call.children)
            own = max(own, 0.0)              # event granularity, not a negative block
            got = self.sums.setdefault(call.key, [0.0, 0.0])
            got[0] += own
            got[1] += total
            return own, total

        for call in self.tree:
            self_time(call)
        self.self_ms = {key: got[0] for key, got in self.sums.items()}
        self.total_ms = sum(self.self_ms.values())
        self.open.clear()
        self.tree.clear()

    def detach(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def report_blocks(passes: dict, limit: int) -> None:
    named = list(passes)
    keys = sorted({k for p in passes.values() for k in p.self_ms},
                  key=lambda k: -max(p.self_ms.get(k, 0.0) for p in passes.values()))
    print(f"\n  self ms, {'  '.join(f'{n}: {p.total_ms:.0f} attributed' for n, p in passes.items())}")
    print(f"  {'module':<26} " + " ".join(f"{n:>21}" for n in named) + "   calls")
    for key in keys[:limit]:
        cells = []
        for name in named:
            ms = passes[name].self_ms.get(key)
            if ms is None:
                cells.append(f"{'-':>21}")
                continue
            other = passes[named[0]].self_ms.get(key, ms)
            gain = 100 * (1 - ms / other) if other else 0.0
            cells.append(f"{ms:8.1f} ms" if name == named[0]
                         else f"{ms:8.1f} ms {gain:+7.1f}%")
        print(f"  {key:<26} " + " ".join(cells) + f"   {passes[named[0]].calls[key]}")


# -------------------------------------------------------------------------- timing
def measure_arms(run, ctx: Ctx, wanted: list[str]) -> dict:
    """Alternate the arms, one timed group each per repeat.

    Peaks are read per group, so an arm is credited with what it peaked at and not with the
    other arm's high-water mark left in the allocator.
    """
    sync = torch.cuda.synchronize if ctx.cuda else (lambda: None)
    groups: dict = {name: [] for name in wanted}
    peaks: dict = {name: 0.0 for name in wanted}
    lost = []
    with torch.no_grad():
        for name in wanted:                       # MIOpen finds its algorithm per shape here
            with arm(name == FUSED):
                run()
            if ctx.cuda:
                sync()
                torch.cuda.empty_cache()
        for _ in range(max(1, ctx.repeats)):
            for name in list(wanted):
                if ctx.cuda:
                    torch.cuda.reset_peak_memory_stats()
                try:
                    with arm(name == FUSED):
                        start = perf_counter()
                        run()
                        sync()
                except torch.cuda.OutOfMemoryError:
                    lost.append(name)
                    wanted.remove(name)
                    continue
                groups[name].append((perf_counter() - start) * 1000)
                if ctx.cuda:
                    peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated() / 2**30)
            if ctx.cuda:
                torch.cuda.empty_cache()

    out: dict = {}
    for name in wanted:
        got = sorted(groups[name])
        mean = sum(got) / len(got)
        cov = 100 * (sum((g - mean) ** 2 for g in got) / len(got)) ** 0.5 / mean
        pair = [100 * (1 - a / b) for a, b in zip(groups[name], groups[wanted[0]])]
        out[name] = dict(median=got[len(got) // 2], lo=got[0], hi=got[-1], cov=cov,
                         peak=peaks[name], paired=sum(pair) / len(pair),
                         dev=(max(pair) - min(pair)) / 2)
    for name in lost:
        print(f"  {name}: OOM at this shape, dropped")
    return out


def check(run, wanted: list[str]) -> None:
    """The arms' answers against each other, before either is timed."""
    with torch.no_grad():
        held = {}
        for name in wanted:
            with arm(name == FUSED):
                out = run()
            held[name] = out[0] if isinstance(out, (tuple, list)) else out
        base = held[wanted[0]].float()
        scale = base.abs().amax().item() or 1.0
        print(f"\n  against {wanted[0]}, whose own scale is {scale:.1f}")
        for name in wanted:
            diff = (held[name].float() - base).abs()
            worst = diff.amax().item()
            print(f"    {name:<6} max {worst:9.2e}  rms {diff.pow(2).mean().sqrt().item():9.2e}"
                  + ("   <-- not the same codec" if worst > 0.05 * scale else ""))


def codec_module(case):
    """The module a camera case closes over, which is what the hooks go on."""
    for cell in getattr(case.run, "__closure__", None) or ():
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if isinstance(value, torch.nn.Module):
            return value
    raise SystemExit("this codec's case does not close over its module")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="one codec from vae_bench.py --list")
    ap.add_argument("--ops", default="decode", help="one op (default decode)")
    ap.add_argument("--res", default="512x512")
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--dtype", default="auto", choices=sorted(DTYPES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--blocks", action="store_true", help="attribute one pass per arm")
    ap.add_argument("--match", default=DEFAULT_MATCH, help="class names --blocks hooks")
    ap.add_argument("--top", type=int, default=22)
    ap.add_argument("--check", action="store_true",
                    help="compare the arms' answers first: an arm that is not the same codec "
                         "times something else and prints a confident number for it")
    args = ap.parse_args()

    model, op = args.models.strip(), args.ops.split(",")[0].strip()
    ctx = Ctx(device=args.device, repeats=args.repeats,
              dtype=None if args.dtype == "auto" else DTYPES[args.dtype])
    fixture = next((f for f in FIXTURES if f.model == model), None)
    if fixture is None:
        raise SystemExit(f"{model!r} is not in the camera: vae_bench.py --list")
    if op not in fixture.ops:
        raise SystemExit(f"{model} does not {op}; it does {', '.join(fixture.ops)}")
    res = Res.parse(args.res)
    case = (fixture.build(ctx, res, op, args.frames) if fixture.temporal
            else fixture.build(ctx, res, op))

    print(env_info(args.device))
    print(f"\n{model} {op} @ {res}" + (f" x {args.frames}f" if fixture.temporal else "")
          + f" | dtype {case.dtype} | latent {case.latent}")
    print(f"  {case.detail}")

    if args.check:
        check(case.run, [PLAIN, FUSED])

    spy = Spy()
    spy.install()
    try:
        # An arm needs something to switch. Where the codec never consults the gate, the second
        # run is the same code again, and its difference is drift — say so rather than calling
        # it a loss.
        names = [PLAIN, FUSED if consults_gate(case) else AGAIN]
        if names[1] is AGAIN:
            print("  this codec has no fused path on this box: the second arm is the same code "
                  "again, so its difference is machine drift")
        results = measure_arms(case.run, ctx, names)
    finally:
        spy.remove()

    print(f"\n  {'arm':<6} {'median':>9} {'groups':>15} {'cov':>6} {'peak':>7}  paired vs plain")
    for name, got in results.items():
        print(f"  {name:<6} {got['median']:8.0f}ms {got['lo']:6.0f}…{got['hi']:<7.0f}"
              f" {got['cov']:5.1f}% {got['peak']:6.2f}G"
              + (f"  {got['paired']:+6.1f}% ±{got['dev']:.1f}" if name != PLAIN else ""))

    if args.blocks and len(results) > 1:
        root = codec_module(case)
        passes = {}
        for name in results:
            blocks = Blocks.attach(root, args.match)
            with arm(name == FUSED), torch.no_grad():
                blocks.armed = True
                case.run()
                blocks.collect()
            blocks.detach()
            passes[name] = blocks
        report_blocks(passes, args.top)

    print(f"\nbackends: {spy.report()}")
    print("a gain inside its own spread is not a gain; a gain carried across shapes and "
          "devices is a different measurement")


if __name__ == "__main__":
    main()

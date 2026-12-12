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
import statistics
import sys
from collections import Counter
from typing import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import torch
import torch.nn as nn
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



# --------------------------------------------------------------------------- micro
#: A candidate for one module class: ``fn(state, module, x)``, where ``state`` lives as long as
#: this shape's measurement and holds what must not be rebuilt per call — a transposed weight —
#: ``module`` is the live one with its real weights, and ``x`` is what the module was fed.
Substitute = Callable[[dict, nn.Module, torch.Tensor], torch.Tensor]


def wan_conv(state: dict, module, x: torch.Tensor) -> torch.Tensor:
    """Wan's causal 3D conv, padded and convolved by the fused kernel.

    ``_CausalConv3D`` pads ``(0,0,0,0,2p,0)`` with zeros, which is what the fused pad does with
    ``zero_pad`` set: no reflect, and no numerics change beyond the accumulation width.
    """
    from thenoise.vae.fused import pad_conv3d

    left, right, top, bottom, front, back = module._causal_padding
    assert back == 0, "a causal conv that pads the future is not what this candidate describes"
    return pad_conv3d(x, module.weight, module.bias, stride=tuple(module.stride),
                      pad=(left, right, top, bottom, front), zero_pad=True)


def audio_conv(state: dict, module, x: torch.Tensor) -> torch.Tensor:
    """The audio codec's Conv2d through the same kernel, which reads 5D.

    Its causal padding is ``(left, right, top, bottom)`` — asymmetric, and exactly the tuple the
    fused pad takes — with zeros, so the shape needs no approximating. The 5D weight is made once
    into ``state``: converted per call it would be timed as part of the conv.
    """
    from thenoise.vae.fused import fp16_conv3d, group_norm_silu_pad3d

    conv = getattr(module, "conv", module)
    weight = state.get("weight")
    if weight is None:
        weight = conv.weight.unsqueeze(2).contiguous(memory_format=torch.channels_last_3d)
        state["weight"] = weight
    padded = group_norm_silu_pad3d(x.unsqueeze(2), None, None, 1, 0.0, (*pad4(module), 0), False,
                                   zero_pad=True)
    stride = (1, *conv.stride)      # the kernel's axes are (T, H, W); this codec's are (H, W)
    return fp16_conv3d(padded, weight, conv.bias, None, stride).squeeze(2)


def pad4(module) -> tuple:
    """The module's padding as ``(left, right, top, bottom)``.

    The codec's own causal wrapper spells all four and leaves them asymmetric; a plain
    ``nn.Conv2d`` gives ``(h, w)``, symmetric, and says nothing about which edge.
    """
    pad = getattr(module, "padding", (1, 1))
    if isinstance(pad, int):
        pad = (pad, pad)
    if len(pad) == 2:
        return (pad[1], pad[1], pad[0], pad[0])
    return tuple(pad)


def _one_tap(module) -> bool:
    """A ``Conv3d`` that is a channel mixing and nothing more: one tap, unit stride.

    The isinstance is not fuss: a codec's own wrapper around a convolution is named like one,
    and holds no weight of its own to read.
    """
    return (isinstance(module, nn.Conv3d)
            and tuple(module.weight.shape[2:]) == (1, 1, 1)
            and tuple(module.stride) == (1, 1, 1))


def pointwise_conv3d(state: dict, module, x: torch.Tensor) -> torch.Tensor:
    """A 1x1x1 ``Conv3d`` through kitchen, which runs it as the GEMM it is.

    Kitchen's HIP entry sends a pointwise weight at unit stride to ``F.linear`` over the
    channel rows a channels-last tensor already lays out, with the bias folded in, rather than
    to its conv kernel — which is what 0.2.43 made worth asking, since the codec's own
    ``nn.Conv3d`` reaches MIOpen as a convolution either way.
    """
    from thenoise.vae.fused import fp16_conv3d

    weight = state.get("weight")
    if weight is None:
        weight = module.weight.contiguous(memory_format=torch.channels_last_3d)
        state["weight"] = weight
    return fp16_conv3d(x.contiguous(memory_format=torch.channels_last_3d), weight, module.bias)


#: A candidate may narrow what it is offered. The class name matches the 3x3x3 convolutions
#: inside the codec's own wrapper as readily as the shortcuts, and a row that can only decline
#: costs the question its place in the table.
pointwise_conv3d.accepts = _one_tap

#: What to try, per codec and module class. A codec absent from here has no candidate, which is
#: an answer only for the shapes it runs — the codecs left out were measured and came out flat.
SUBSTITUTES: dict[str, dict[str, Substitute]] = {
    "wan21": {"_CausalConv3D": wan_conv},
    "ltx_audio": {"_CausalConv2d": audio_conv, "Conv2d": audio_conv},
    "ltx_video": {"Conv3d": pointwise_conv3d},
}


@dataclass
class Shape:
    """One module class at one input geometry, seen in a shipped pass."""

    cls: str
    module: nn.Module
    shape: tuple
    dtype: torch.dtype
    layout: torch.memory_format = torch.contiguous_format
    ms: float = 0.0
    calls: int = 0
    #: Some call site took a second argument — a feature cache the pass carried in. The
    #: candidate gets only what ``forward``'s first argument got, so it would be measured against
    #: a production arm doing extra work, which flatters it.
    stateful: bool = False

    @property
    def label(self) -> str:
        """The geometry as the table names it, the layout included when it is not the plain one.

        A layout is part of the shape a candidate is offered: MIOpen and kitchen are a factor of
        three apart on the same conv depending on which of the two they are handed.
        """
        short = {torch.channels_last_3d: "cl3d", torch.channels_last: "cl"}.get(self.layout)
        return f"{self.shape} {short}" if short else str(self.shape)


def layout_of(x: torch.Tensor) -> torch.memory_format:
    """The layout a captured activation arrived in, which the rebuilt one has to be handed in.

    Geometry alone would rebuild NCHW where the codec hands channels-last, and the pair would
    then measure a transpose rather than the kernel either way it fell.
    """
    if x.dim() == 5 and x.is_contiguous(memory_format=torch.channels_last_3d):
        return torch.channels_last_3d
    if x.dim() == 4 and x.is_contiguous(memory_format=torch.channels_last):
        return torch.channels_last
    return torch.contiguous_format


def capture(case, pattern: str, keeps=lambda module: True) -> tuple[list[Shape], float]:
    """Every matched module's calls in one shipped pass, each with its own time and geometry.

    An event pair per call with a sync after it, which serialises the pass: fine here, where the
    output is a shape table to micro rather than a wall time. The module is kept so the candidate
    meets the weights it will really get; the activation is not, so a table of hundreds of shapes
    costs nothing.
    """
    root = codec_module(case)
    # A causal wrapper and the ``Conv2d`` inside it can both be offered, and timing both counts
    # every convolution twice — and the inner one sees a padded tensor, which the candidate then
    # pads again. Only the outermost one a candidate will take is a call site.
    matched = [m for m in root.modules()
               if re.fullmatch(pattern, type(m).__name__) and keeps(m)]
    inside = {id(child) for m in matched for child in m.modules() if child is not m}
    found: dict[tuple, Shape] = {}
    stateful: set[int] = set()
    open_call: dict[int, torch.cuda.Event] = {}
    handles = []
    for module in matched:
        if id(module) in inside:
            continue

        def pre(target, args, **_kw):
            if not isinstance(args[0], torch.Tensor):
                return
            if len(args) > 1 and args[1] is not None:
                stateful.add(id(target))
            start = torch.cuda.Event(True)
            start.record()
            open_call[id(target)] = start

        def post(target, args, output, **_kw):
            start = open_call.pop(id(target), None)
            if start is None or not isinstance(output, torch.Tensor):
                return
            stop = torch.cuda.Event(True)
            stop.record()
            stop.synchronize()
            key = (type(target).__name__, tuple(args[0].shape), str(args[0].dtype),
                   layout_of(args[0]))
            seen = found.setdefault(key, Shape(type(target).__name__, target, tuple(args[0].shape),
                                               args[0].dtype, layout_of(args[0])))
            seen.ms += start.elapsed_time(stop)
            seen.calls += 1
            seen.stateful |= id(target) in stateful

        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))
    wall = _pass(case)
    for handle in handles:
        handle.remove()
    return list(found.values()), wall


@torch.inference_mode()
def _pass(case) -> float:
    start = perf_counter()
    case.run()
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000


def _once(fn) -> float:
    start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop)


def _paired(fns: dict, rounds: int) -> dict:
    """``{arm: (median ms, gain against the first arm, spread of the pairs)}``.

    One timed group per arm per round, the arms alternating: the box drifts across a pass and a
    ratio taken arm-to-completion is that drift. Two uncounted groups first, so every arm has
    found its kernels before any of them is timed.
    """
    base = next(iter(fns))
    for _ in range(2):
        for fn in fns.values():
            _once(fn)
    groups: dict = {name: [] for name in fns}
    for _ in range(rounds):
        for name, fn in fns.items():
            groups[name].append(_once(fn))
    first = sorted(groups[base])
    out = {}
    for name, got in groups.items():
        got = sorted(got)
        pair = [(a - b) / a * 100 for a, b in zip(first, got)]
        out[name] = (got[len(got) // 2], statistics.median(pair), max(pair) - min(pair))
    return out


def micro(case, model: str, top: int, rounds: int) -> None:
    """Each shape a shipped pass hit, against its candidate, one shape at a time.

    The activation is rebuilt from the captured geometry and layout with fresh noise, so what is
    measured is the call site and not one tensor's values; the weights are the module's own, and
    the production arm is the module's own ``forward`` — pad included, so a candidate that pads
    and convolves is compared against a module that pads and convolves. Then alternately, median
    of the paired rounds, with the spread. The weighted line is the only one that decides
    anything: a codec spends its time in proportion to calls, not to how interesting a shape looks.
    """
    table = SUBSTITUTES.get(model)
    if not table:
        print(f"  no candidate registered for {model!r}. Either add one to SUBSTITUTES, or use "
              f"the arms: a codec already fused has its candidate in production, and the gate "
              f"switches it off to show what it is worth.")
        return

    def keeps(module) -> bool:
        accepts = getattr(table.get(type(module).__name__), "accepts", None)
        return accepts is None or accepts(module)

    shapes, wall = capture(case, "|".join(table), keeps)
    if not shapes:
        print("  nothing matched: this op ran no module of that class")
        return
    shapes.sort(key=lambda item: -item.ms)   # Shape.ms is already the pass's sum
    print(f"\n  captured {len(shapes)} shapes over {sum(item.calls for item in shapes)} calls, "
          f"{sum(item.ms for item in shapes) / 1000:.2f} s of a {wall:.0f} ms pass\n")
    print(f"    {'shape':<32} {'calls':>5} {'prod':>8} {'cand':>8} {'gain':>9} "
          f"{'spread':>7} {'max rel':>9}")
    totals = {"prod": 0.0, "cand": 0.0, "calls": 0}
    covered, skipped = 0, 0
    for item in shapes[:top]:
        if item.stateful:
            print(f"    {item.label:<32} {item.calls:>5}  skipped: this call site takes a "
                  f"second argument the candidate cannot reproduce")
            skipped += item.calls
            continue
        sample = torch.randn(item.shape, device="cuda", dtype=torch.float32).to(item.dtype)
        if item.layout is not torch.contiguous_format:
            sample = sample.contiguous(memory_format=item.layout)
        production = lambda: item.module(sample)          # noqa: E731
        state: dict = {}
        candidate = lambda: table[item.cls](state, item.module, sample)  # noqa: E731
        try:
            ref, got = production(), candidate()
            rel = ((ref.float() - got.float()).abs()
                   / ref.float().abs().clamp_min(1e-2)).max().item()
            stats = _paired({"prod": production, "cand": candidate}, rounds)
        except Exception as error:
            print(f"    {item.label:<32} {item.calls:>5}  declined: "
                  f"{type(error).__name__}: {str(error)[:60]}")
            del sample
            torch.cuda.empty_cache()
            continue
        prod, cand = stats["prod"][0], stats["cand"][0]
        gain, spread = stats["cand"][1], stats["cand"][2]
        totals["prod"] += prod * item.calls
        totals["cand"] += cand * item.calls
        totals["calls"] += item.calls
        covered += item.calls
        print(f"    {item.label:<32} {item.calls:>5} {prod:>7.2f} {cand:>7.2f} "
              f"{gain:>+8.1f}% ±{spread:5.1f} {rel:>9.1e}")
        del sample, state
        torch.cuda.empty_cache()
    hit = sum(item.ms for item in shapes[:top] if not item.stateful)
    total = sum(item.ms for item in shapes)
    if totals["cand"]:
        gain = (totals["prod"] - totals["cand"]) / totals["prod"] * 100
        print(f"\n    these {covered} calls weighted by their calls: {totals['prod']:.0f} ms -> "
              f"{totals['cand']:.0f} ms ({gain:+.1f}%), out of a {wall:.0f} ms pass. Weighted gain "
              f"below the pass's own spread is not a win.")
    print(f"    coverage: {covered} of {covered + skipped} calls, "
          f"{100 * hit / max(total, 1e-9):.0f}% of the pass's conv time"
          + (". A codec that streams its cache hides its dominant call sites from this screen: "
             "the line above is what it covers, not what the codec would do." if skipped else "."))

# -------------------------------------------------------------- pointwise convs
#: Any ``Conv3d``, a codec's own subclass included.
CONV3D = r"\w*Conv3[Dd]"


def pointwise_probe(case, rounds: int) -> None:
    """Every 1x1x1 ``Conv3d`` a shipped pass runs, computed the three ways a box can.

    A pointwise convolution is a channel mixing and nothing else. Kitchen has computed it as the
    GEMM that is since 0.2.43; before that its conv kernel took the shape, and a codec with no
    fused path handed it to MIOpen as a five-dimensional convolution. The columns are those
    three, so the table says what the box pays now and what the bump moved.

    Each arm is handed the layout it reads: MIOpen the one the codec hands the module, the two
    being a factor of three apart for the same weights, and kitchen channels-last, which is what
    its kernel indexes. A kernel returning nothing declined the shape and ran torch in its place,
    which the row says rather than times.

    Of the codecs here, H3's encoder runs three of these — the width-doubling resnet shortcuts,
    which since 0.2.43 reach the GEMM through the fused path they already took — and the LTX
    video codec runs none: every ``_Resnet`` its released geometry builds gets equal widths, so
    ``conv_shortcut`` is a branch that is never constructed. Ask either one with
    ``--models h3_video --ops encode --pointwise``.
    """
    from torch.nn import functional as F
    from thenoise.vae.fused import fp16_conv3d

    try:    # the HIP extension is not even loaded under a CUDA torch build
        from comfy_kitchen.backends import hip as hip_backend
        kernel = getattr(hip_backend, "_wmma_fp16_conv3d", None)
    except ImportError:
        kernel = None
    shapes, wall = capture(case, CONV3D, _one_tap)
    if not shapes:
        print("  nothing matched: this op runs no pointwise Conv3d. The 1x1s of a codec are "
              "usually 2D,\n  folded into the layer beside them at load, or a branch its "
              "released geometry never builds.")
        return
    shapes.sort(key=lambda item: -item.ms)
    labels = ["miopen", "kitchen"] + (["conv_kernel"] if kernel is not None else [])
    print(f"\n  {len(shapes)} pointwise shapes over {sum(item.calls for item in shapes)} calls, "
          f"{sum(item.ms for item in shapes) / 1000:.2f} s of a {wall:.0f} ms pass"
          + ("\n  the conv kernel is what a pointwise shape cost before 0.2.43"
             if kernel is not None else "\n  no HIP conv kernel here, so that arm is absent"))
    print(f"    {'shape':<32} {'calls':>5} " + " ".join(f"{name:>15}" for name in labels)
          + f" {'max rel':>9}")
    totals: dict = {name: 0.0 for name in labels}
    calls = 0
    for item in shapes:
        if item.stateful:
            print(f"    {item.label:<32} {item.calls:>5}  skipped: this call site takes "
                  f"arguments the arms cannot reproduce")
            continue
        sample = torch.randn(item.shape, device="cuda", dtype=torch.float32).to(item.dtype)
        if item.layout is not torch.contiguous_format:
            sample = sample.contiguous(memory_format=item.layout)
        cl3d = sample.contiguous(memory_format=torch.channels_last_3d)
        weight = item.module.weight.contiguous(memory_format=torch.channels_last_3d)
        bias, stride = item.module.bias, tuple(item.module.stride)
        arms = {"miopen": lambda: F.conv3d(sample, item.module.weight, bias, stride=stride),
                "kitchen": lambda: fp16_conv3d(cl3d, weight, bias, None, stride)}
        if kernel is not None:
            arms["conv_kernel"] = lambda: kernel(cl3d, weight, bias, None, stride)

        runs, outs, notes = {}, {}, []
        for name, arm in arms.items():
            try:
                out = arm()
            except Exception as error:
                notes.append(f"{name}: {type(error).__name__}: {str(error)[:44]}")
                continue
            if out is None:
                notes.append(f"{name}: the kernel declines it and ran torch here")
                continue
            runs[name], outs[name] = arm, out
        if not runs:
            print(f"    {item.label:<32} {item.calls:>5}  declined: " + "; ".join(notes)[:80])
            del sample, cl3d, weight
            torch.cuda.empty_cache()
            continue
        base = outs[next(iter(runs))].float()
        rel = max(((out.float() - base).abs() / base.abs().clamp_min(1e-2)).max().item()
                  for out in outs.values())
        stats = _paired(runs, rounds)
        head = next(iter(runs))
        cells = []
        for name in labels:
            if name not in stats:
                cells.append(f"{'-':>15}")
            elif name == head:
                cells.append(f"{stats[name][0]:>15.2f}")
            else:
                cells.append(f"{stats[name][0]:>8.2f}{stats[name][1]:>+7.1f}")
        print(f"    {item.label:<32} {item.calls:>5} " + " ".join(cells)
              + (f" {rel:>9.1e}" if len(runs) > 1 else f"{'-':>9}"))
        for note in notes:
            print(f"    {'':<32} {'':>5}  {note}")
        calls += item.calls
        for name, got in stats.items():
            totals[name] += got[0] * item.calls
        del sample, cl3d, weight, runs, outs
        torch.cuda.empty_cache()
    ran = [name for name in labels if totals[name]]
    if len(ran) > 1:
        against = ran[0]
        print(f"\n    over {calls} calls, weighted by them: " + ", ".join(
                f"{name} {totals[name]:.0f} ms "
                f"({(totals[against] - totals[name]) / totals[against] * 100:+.1f}%)"
                for name in ran) + f" — on {against}. A gain inside one shape's spread is "
                "not a gain; one carried across shapes and devices is a measurement.")
    elif ran:
        print(f"\n    over {calls} calls: {ran[0]} alone, {totals[ran[0]]:.0f} ms weighted.")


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
    with torch.inference_mode():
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
    with torch.inference_mode():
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
    ap.add_argument("--micro", action="store_true",
                    help="time every shape a shipped pass hits against a registered candidate, "
                         "then stop: this asks whether a kernel is worth porting, where the arms "
                         "ask what the codec did")
    ap.add_argument("--pointwise", action="store_true",
                    help="time every 1x1x1 Conv3d a shipped pass hits against MIOpen, kitchen's "
                         "GEMM path and kitchen's conv kernel, then stop")
    ap.add_argument("--micro-top", type=int, default=10,
                    help="shapes to micro, most expensive first (default 10)")
    ap.add_argument("--micro-rounds", type=int, default=5,
                    help="alternating rounds per shape (default 5)")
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

    if args.micro:
        micro(case, model, args.micro_top, args.micro_rounds)
        return

    if args.pointwise:
        pointwise_probe(case, args.micro_rounds)
        return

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
            with arm(name == FUSED), torch.inference_mode():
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

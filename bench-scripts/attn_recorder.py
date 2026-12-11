#!/usr/bin/env python
"""Record a project's attention inputs into a buffer repository, without touching its code.

The point is to pay for one real generation and then answer configuration questions offline: with
Q, K, V and the scale in hand, sparse attention needs no checkpoint, no codec and no sampling loop,
so a candidate costs seconds instead of a render. See
``docs/research/sparse-attention-methods.md`` §10 for what the repository can and cannot decide.

Nothing here imports the engine. A *patch* says which module holds which function, where the
tensors are in its signature, and which callable marks the start of a denoising step:

    from attn_recorder import Capture, Patch
    patches = [Patch("pkg.dit.trunk", "attend"), Patch("pkg.dit.trunk", "sol_attention"),
               Patch("pkg.dit.av", "H3AVDiT.forward", kind="step")]
    with Capture("buffers", patches) as cap:
        generate()

Layer identity comes from the call order inside one step, not from a module tree: the recorder never
needs the model object, which is what keeps it portable. ``mid`` and ``-1`` in a layer spec resolve
against the number of calls the first step produced, so the default step range deliberately skips
step 0.

The wrapper records and then calls the original untouched, so the run being captured is the ordinary
run. ``dense`` recomputes an fp32 attention over the same tensors, in row chunks, for whoever wants a
reference beside the capture; leave it off if memory is tight.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class Patch:
    """One function to wrap, and how to read the tensors out of its arguments.

    ``axes`` names what the four dimensions of the captured Q mean, in order, so the offline sweep
    can put them back: ``B,T,H,D`` is what a trunk hands a routing kernel, ``B,H,L,D`` is what an
    SDPA wrapper reads. Left empty, the recorder writes the shape and a human decides.
    """

    module: str
    name: str
    q: int | str = 0
    k: int | str = 1
    v: int | str = 2
    scale: int | str | None = None
    kind: str = "attention"
    axes: str = "B,T,H,D"

    def _one(self, args, kwargs, spec, what):
        value = kwargs[spec] if isinstance(spec, str) else (args[spec] if spec < len(args) else None)
        if value is None:
            raise KeyError(f"{self.module}.{self.name}: no {what} at {spec!r}")
        return value

    def qkv(self, args, kwargs):
        """The three operands, whether passed apart or as one ``[q, k, v]`` argument."""
        first = self._one(args, kwargs, self.q, "q")
        if isinstance(first, (list, tuple)):
            if len(first) < 3:
                raise KeyError(f"{self.module}.{self.name}: expected q,k,v; got "
                               f"{type(first).__name__} of {len(first)}")
            return tuple(first[:3])
        return first, self._one(args, kwargs, self.k, "k"), self._one(args, kwargs, self.v, "v")

    def pick_scale(self, args, kwargs):
        if self.scale is None:
            return None
        try:
            first = self._one(args, kwargs, self.q, "q")
            if isinstance(first, (list, tuple)) and len(first) > 3:
                return float(first[3])
            return float(self._one(args, kwargs, self.scale, "scale"))
        except (KeyError, TypeError, ValueError):
            return None


def caller_module(max_depth: int = 10):
    """The ``nn.Module`` whose method is asking, found by walking up a bounded number of frames.

    A module-level attention helper (``attend(q, k, v, bufs)``) carries no identity of its own, and
    the layer it belongs to is what the selection is written against — so it comes from the caller.
    Bounded because this runs on every attention call of the captured run.
    """
    depth = 1
    try:
        frame = sys._getframe(depth)
    except ValueError:
        return None
    while frame and depth < max_depth:
        target = frame.f_locals.get("self")
        if isinstance(target, torch.nn.Module):
            return target
        frame = frame.f_back
        depth += 1
    return None


def module_path(target: torch.nn.Module, max_depth: int = 8) -> str:
    """Where this module sits in the model, e.g. ``H3AVDiT.blocks.23.attn``.

    The code path says ``Attention.forward`` for every block of the trunk, which names nothing: a
    layer selection is written against the architecture, and the architecture's own names come from
    walking the enclosing ``self`` objects and locating each one inside the next. Runs once per
    distinct caller, not per call.
    """
    parts = []
    child = target
    frame = sys._getframe(1)
    while frame and len(parts) < 3:
        above = frame.f_locals.get("self")
        if isinstance(above, torch.nn.Module) and above is not child:
            name = next((n2 for n2, m2 in above.named_modules() if m2 is child), None)
            if name:
                parts.append((type(above).__name__, name))
                child = above
        frame = frame.f_back
    if not parts:
        return type(target).__name__
    root, path = parts[-1]
    return ".".join([f"{root}.{path}"] + [inner for _, inner in reversed(parts[:-1])])


def caller_chain(max_depth: int = 8) -> str:
    """The project frames above the hook, innermost first — what a layer ordinal actually is.

    Ordinals say "the fifth thing that called attention", which is only useful once you know whether
    that was a trunk block, a refiner block or the audio branch. Recorded once per ordinal, so the
    frame walk costs what a run of layers costs, not what a run of calls costs.
    """
    parts = []
    frame = sys._getframe(1)
    while frame and len(parts) < 3:
        name = frame.f_code.co_qualname or frame.f_code.co_name
        # Our own frames, and the shim torch._dynamo.disable puts in front of the hook.
        if not name.startswith(("caller_", "Capture.", "DisableContext", "_fn")):
            parts.append(name)
        frame = frame.f_back
    return "<".join(parts)


def _resolve(spec: str, n: int) -> set[int]:
    """``"0,mid,-1"`` over ``n`` calls."""
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        out.add(n // 2 if part == "mid" else int(part) % n)
    return out


class Capture:
    """Wraps the given functions, writes what they are called with, restores them on exit."""

    def __init__(self, out: str | Path, patches: Sequence[Patch], *,
                 layers: str = "0,mid,-1", steps: str = "all",
                 dense: bool = False, stats: bool = False,
                 max_bytes: int = 1 << 30, note: str = "", mode: str = "dense") -> None:
        self.out = Path(out)
        self.mode = mode
        self.patches = list(patches)
        self.layers, self.steps = layers, steps
        self.dense, self.stats, self.max_bytes, self.note = dense, stats, max_bytes, note
        self.step = -1
        self.calls = 0
        self.per_step: list[int] = []
        self.seen: dict[int, int] = {}
        self.layer_of: dict[int, int] = {}
        self.records: list[dict] = []
        self.who: dict[int, str] = {}
        self._saved: list[tuple[object, str, object]] = []
        self.has_step_marker = any(p.kind == "step" for p in self.patches)
        self.skipped = {"layer": 0, "step": 0, "size": 0}

    # ------------------------------------------------------------------ plumbing

    def __enter__(self) -> "Capture":
        self.out.mkdir(parents=True, exist_ok=True)
        for patch in self.patches:
            holder = importlib.import_module(patch.module)
            target, attr = self._target(holder, patch.name)
            original = getattr(target, attr)
            if getattr(original, "_attn_capture", False):
                raise RuntimeError(f"{patch.module}.{patch.name} is already wrapped")
            if patch.kind == "step":
                wrapper = self._step_wrapper(original, patch)
            else:
                wrapper = self._record_wrapper(original, patch)
            wrapper._attn_capture = True
            setattr(target, attr, wrapper)
            self._saved.append((target, attr, original))
            if patch.kind != "step":
                self.rebind_stale(original, wrapper, patch)
        return self

    def __exit__(self, *_exc) -> None:
        for target, attr, original in reversed(self._saved):
            setattr(target, attr, original)
        self._saved.clear()
        self._write_manifest()
        return False

    @staticmethod
    def _target(holder, name: str):
        """``"attend"`` names a module attribute; ``"Klass.forward"`` a method on one."""
        if "." in name:
            cls_name, meth = name.split(".", 1)
            return getattr(holder, cls_name), meth
        return holder, name

    def _step_wrapper(self, original, patch):
        def wrapper(*args, **kwargs):
            self.per_step.append(self.calls)
            self.step += 1
            self.calls = 0
            return original(*args, **kwargs)
        return wrapper

    def _record_wrapper(self, original, patch):
        def wrapper(*args, **kwargs):
            if not wrapper._fanned:
                wrapper._fanned = True
                self.rebind_stale(original, wrapper, patch)
            self.calls += 1
            key = caller_module() or original
            ordinal = self.layer_ordinal(key)
            if ordinal not in self.who:
                self.who[ordinal] = (module_path(key) if isinstance(key, torch.nn.Module)
                                     else caller_chain())
            within = max(self.calls - 1, 0)
            if self.wanted(ordinal, within):
                try:
                    self._record(patch, args, kwargs, ordinal, within)
                except Exception as exc:  # a failed capture must not break the run
                    print(f"attn_capture: {patch.module}.{patch.name}: "
                          f"{type(exc).__name__}: {exc}")
            return original(*args, **kwargs)
        wrapper._fanned = False
        # A capture hook is Python, and Dynamo guarding on ``id(module)`` recompiles until it gives
        # up (seen: 64 recompiles of the block containing it). One deliberate break per call site is
        # cheaper and honest: the operands are recorded as they really are, and the surrounding
        # graph continues on either side of it.
        return torch._dynamo.disable(wrapper)

    def rebind_stale(self, original, wrapper, patch) -> None:
        """Point every module that had already imported the original at the wrapper instead.

        ``from pkg import attention`` copies the binding, so patching the defining module only catches
        whoever imports after the patch. It runs at install, for everything already imported, and
        again on the first call, for whatever the run imported in between; what was rebound goes into
        the manifest, so a silent miss cannot look like a capture.
        """
        hit = []
        for mod in list(sys.modules.values()):
            namespace = getattr(mod, "__dict__", None)
            if not isinstance(namespace, dict):
                continue
            for attr, value in list(namespace.items()):
                if value is original:
                    try:
                        setattr(mod, attr, wrapper)
                        self._saved.append((mod, attr, original))
                        hit.append(f"{getattr(mod, '__name__', '?')}.{attr}")
                    except Exception:
                        pass
        if hit:
            self.rebound = getattr(self, "rebound", []) + [f"{patch.module}.{patch.name}: {hit}"]

    # ----------------------------------------------------------------- selection

    def layer_ordinal(self, key) -> int:
        """Which layer this is inside the current step, by first sight."""
        token = id(key)
        if token not in self.layer_of:
            self.layer_of[token] = len(self.layer_of)
        return self.layer_of[token]

    def wanted(self, ordinal: int, within: int | None = None) -> bool:
        """Whether this call is one we keep.

        ``0,mid,-1`` is a statement about a *step* — first, middle and last attention call inside it —
        so it resolves against the position in the step, not the global first-sight ordinal. Those
        differ by whatever calls attention outside the block loop, which on H3 is two call sites
        before the first step and shifts every block by two if you use the ordinal.

        Step 0 is never recorded when the run has a step marker: it is the step that discovers how
        many calls a step holds, which is what ``mid`` and ``-1`` resolve against. With no marker
        installed there is no step to wait for, so nothing is filtered on it and the ordinal is used.
        """
        if self.has_step_marker and self.step < 1:
            self.skipped["step"] += 1
            return False
        if self.layers != "all":
            slot = within if (self.has_step_marker and within is not None) else ordinal
            n = self.per_step[-1] if (self.has_step_marker and self.per_step) else len(self.layer_of)
            if slot not in _resolve(self.layers, max(n, 1)):
                self.skipped["layer"] += 1
                return False
        if self.steps != "all" and self.step not in {int(x) for x in self.steps.split(",") if x.strip() != ""}:
            self.skipped["step"] += 1
            return False
        return True

    # -------------------------------------------------------------------- record

    def _record(self, patch: Patch, args, kwargs, ordinal: int, within: int | None) -> None:
        q, k, v = patch.qkv(args, kwargs)
        nbytes = sum(t.numel() * t.element_size() for t in (q, k, v))
        if nbytes > self.max_bytes:
            self.skipped["size"] += 1
            return
        scale = patch.pick_scale(args, kwargs)
        slot = within if (self.has_step_marker and within is not None) else ordinal
        name = (f"{self.mode}_step{self.step:03d}_i{slot:03d}_{patch.name.replace('.', '_')}")
        tensors = {"q": q.detach().contiguous(), "k": k.detach().contiguous(),
                   "v": v.detach().contiguous()}
        meta = {
            "mode": self.mode,
            "step": str(self.step), "index": str(slot), "layer": str(ordinal),
            "who": self.who.get(ordinal, ""), "kind": patch.kind,
            "patch": f"{patch.module}.{patch.name}", "call": str(self.calls),
            "shape": json.dumps(list(q.shape)), "axes": patch.axes,
            "dtype": str(q.dtype).replace("torch.", ""),
            "scale": "" if scale is None else repr(scale),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if self.stats:
            meta["stats"] = json.dumps(block_stats(q, k, scale, axes=patch.axes))
        if self.dense:
            tensors["dense"] = dense_attention(q, k, v, scale, axes=patch.axes)
            meta["dense"] = "fp32 softmax attention over these same tensors, row-chunked"
        self._save(name, tensors, meta)
        self.records.append({"name": name, **meta})

    def _save(self, name: str, tensors: dict, meta: dict) -> None:
        from safetensors.torch import save_file
        save_file({k2: t.detach().cpu().contiguous() for k2, t in tensors.items()},
                  str(self.out / f"{name}.safetensors"),
                  metadata={k2: v if isinstance(v, str) else json.dumps(v)
                            for k2, v in meta.items()})

    def _write_manifest(self) -> None:
        manifest = {
            "captured": len(self.records),
            "skipped": self.skipped,
            "calls_per_step": self.per_step[:2],
            "rebound": getattr(self, "rebound", []),
            "who": {str(k2): v for k2, v in sorted(self.who.items())},
            "note": self.note,
            "torch": torch.__version__,
            "records": self.records,
        }
        (self.out / f"manifest-{self.mode}.json").write_text(json.dumps(manifest, indent=2))


# ------------------------------------------------------------------- computation

def _axes(axes: str) -> str:
    return axes.replace(",", "").replace(" ", "").upper()


def _bhtd(x: torch.Tensor, axes: str) -> torch.Tensor:
    """``(B, T, H, D)`` or ``(B, H, L, D)`` into ``(B, H, T, D)``, the one layout the maths wants."""
    key = _axes(axes)
    if key == "BTHD":
        return x.permute(0, 2, 1, 3)
    if key == "BHLD":
        return x
    raise ValueError(f"unknown axes {axes!r}: a patch says B,T,H,D or B,H,L,D")


def dense_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None,
                    axes: str = "B,T,H,D", rows: int = 1024) -> torch.Tensor:
    """fp32 attention over the captured tensors, in row chunks, returned as they came in."""
    head_major = _axes(axes) == "BTHD"
    qh, kh, vh = (_bhtd(x, axes).float() for x in (q, k, v))
    b, h, t, d = qh.shape
    scale = scale if scale is not None else d ** -0.5
    out = torch.empty((b, h, t, d), dtype=torch.float32, device=q.device)
    for r0 in range(0, t, rows):
        r1 = min(r0 + rows, t)
        s = qh[:, :, r0:r1] @ kh.transpose(-1, -2) * scale
        out[:, :, r0:r1] = s.softmax(-1) @ vh
        del s
    out = out.permute(0, 2, 1, 3) if head_major else out
    return out.to(q.dtype)


def block_stats(q: torch.Tensor, k: torch.Tensor, scale: float | None,
                block: int = 64, budgets=(0.05, 0.1, 0.2), axes: str = "B,T,H,D") -> dict:
    """What a router sees: per-head proxy-row moments and the mass a budget would keep.

    Cheap enough to collect during a capture, and small enough to leave in the manifest — it is what
    tells whether a threshold's distribution assumption holds on real activations, which is the
    question a synthetic probe can only assume an answer to.
    """
    qh, kh = _bhtd(q, axes).float(), _bhtd(k, axes).float()
    b, h, t, d = qh.shape
    scale = scale if scale is not None else d ** -0.5
    n = t // block
    if n < 2:
        return {}
    qb = qh[:, :, :n * block].reshape(b, h, n, block, d).mean(3)
    kb = kh[:, :, :n * block].reshape(b, h, n, block, d).mean(3)
    p = qb @ kb.transpose(-1, -2) * scale
    mu, sd = p.mean(-1, keepdim=True), p.std(-1, keepdim=True).clamp_min(1e-9)
    z = (p - mu) / sd
    out = {"proxy_sigma_max": round(float(z.max()), 3),
           "proxy_kurtosis": round(float(((z ** 4).mean())), 3),
           "proxy_skew": round(float(((z ** 3).mean())), 3)}
    weights = torch.softmax(p.float(), dim=-1)
    for budget in budgets:
        j = max(1, int(round(budget * n)))
        top = weights.topk(j, dim=-1).values.sum(-1)
        out[f"mass_at_{int(budget * 100)}"] = round(float(top.mean()), 4)
    return out

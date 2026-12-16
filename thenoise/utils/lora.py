"""LoRA reading, placing on layers, combining and application to a model.

Everything up to ``apply_lora_to_model`` is pure algebra: nothing here knows what
kind of layer a LoRA lands on. A module takes one by exposing
``apply_lora(factors) -> LoraMode``; a LoRA naming anything else is reported unused.
"""
from __future__ import annotations

import enum
import logging
import re
from functools import partial
from typing import (
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
import torch.nn as nn
import torch.nn.functional as F

from thenoise.inference import inference
from thenoise.utils.lora_names import Alias, Name, lora_names
from thenoise.utils.setup_logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


class LoraMode(enum.Enum):
    """How a target took a LoRA, i.e. what undo has to revert for it."""

    BAKED = "baked"                      # added to a float weight
    BAKED_QUANTIZED = "baked_quantized"  # requantized into a low-bit weight
    BAKED_PATCH = "baked_patch"          # added to a float module through its patch
    RUNTIME = "runtime"                  # runtime branch, weight untouched


class LoraFactors(NamedTuple):
    """One target's whole LoRA as a single rank-summed factor pair.

    ``up`` carries every alpha and strength, so the weight delta is exactly
    ``up @ down``. A layer asks it for that delta to bake, its row norms to decide
    whether a bake survives, or a branch to carry it at runtime instead.
    """

    down: torch.Tensor
    up: torch.Tensor

    def delta(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """The full ``[out, in]`` weight delta this pair stands for."""
        down = self.down.to(device=device, dtype=dtype)
        up = self.up.to(device=device, dtype=dtype)
        return up @ down

    def row_sq(self) -> torch.Tensor:
        """The squared norm of each row of the delta, in float32.

        Row ``j`` of ``up @ down`` has squared norm ``up_j (down @ down.T) up_j.T``,
        so the row norms cost two ``[out, r] x [r, r]`` products instead of building
        the ``[out, in]`` delta.
        """
        down = self.down.to(torch.float32)
        up = self.up.to(torch.float32)
        return ((up @ (down @ down.t())) * up).sum(dim=1).clamp_min_(0)

    def runtime_branch(self, device: torch.device, dtype: torch.dtype) -> nn.Module:
        """This pair as an add-on to a layer's output, leaving its weight untouched.

        Costs two rank-sized GEMMs per step and ``r * (in + out)`` of memory.
        """
        return _LowRankBranch(
            self.down.detach().to(device, dtype), self.up.detach().to(device, dtype)
        )

    def patch(self, module: nn.Module, negate: bool = False) -> None:
        """Add this pair's delta to a layer's weight, or subtract it back out."""
        weight = module.weight
        weight.data.add_(self.delta(weight.device, weight.dtype),
                         alpha=-1.0 if negate else 1.0)


class _LowRankBranch(nn.Module):
    """``x @ (up @ down).T`` as two rank-sized GEMMs."""

    def __init__(self, down: torch.Tensor, up: torch.Tensor) -> None:
        super().__init__()
        # Non-persistent buffers, so they follow the layer across devices and dtype
        # casts but never reach a state_dict.
        self.register_buffer("down", down, persistent=False)
        self.register_buffer("up", up, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``F.linear`` keeps the branch on the layer's GEMM path."""
        x = x.to(self.down.dtype)
        return F.linear(F.linear(x, self.down), self.up)


class LowRank(NamedTuple):
    """A LoRA on a module's rows from ``row`` on: ``scale * up @ down``."""

    row: int
    down: torch.Tensor
    up: torch.Tensor
    scale: float

    @property
    def rows(self) -> int:
        return self.up.size(0)

    @property
    def cols(self) -> int:
        return self.down.size(1)

    @property
    def device(self) -> torch.device:
        return self.down.device

    def delta(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """The ``[rows, cols]`` block this adapter adds, in float32."""
        up = self.up.to(device=device, dtype=torch.float32) * self.scale
        return up @ self.down.to(device=device, dtype=torch.float32)

    def row_sq(self) -> torch.Tensor:
        """The squared norm of each row of the block, in float32."""
        return LoraFactors(self.down, self.up).row_sq() * self.scale**2


class Kron(NamedTuple):
    """A LyCORIS LoKr on a module's rows from ``row`` on: ``scale * kron(w1, w2)``.

    ``w2`` is ``w2_up @ w2_down``, or ``w2_up`` alone when stored whole.
    """

    row: int
    w1: torch.Tensor
    w2_up: torch.Tensor
    w2_down: Optional[torch.Tensor]
    scale: float

    @property
    def rows(self) -> int:
        return self.w1.size(0) * self.w2_up.size(0)

    @property
    def cols(self) -> int:
        w2_cols = (self.w2_up if self.w2_down is None else self.w2_down).size(1)
        return self.w1.size(1) * w2_cols

    @property
    def device(self) -> torch.device:
        return self.w1.device

    def _w2(self, device: Optional[torch.device] = None) -> torch.Tensor:
        w2 = self.w2_up.to(device=device, dtype=torch.float32)
        if self.w2_down is not None:
            w2 = w2 @ self.w2_down.to(device=device, dtype=torch.float32)
        return w2

    def delta(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """The ``[rows, cols]`` block this adapter adds, in float32."""
        w1 = self.w1.to(device=device, dtype=torch.float32)
        return torch.kron(w1, self._w2(device)) * self.scale

    def row_sq(self) -> torch.Tensor:
        """The squared norm of each row of the block, in float32.

        Row ``(i, r)`` of ``kron(w1, w2)`` is ``w1[i, j] * w2[r]`` over ``j``, so its
        squared norm is ``|w1[i]|^2 * |w2[r]|^2``.
        """
        w1_sq = self.w1.to(torch.float32).pow(2).sum(dim=1)
        return torch.outer(w1_sq, self._w2().pow(2).sum(dim=1)).flatten() * self.scale**2

    def runtime_branch(
        self, out_features: int, device: torch.device, dtype: torch.dtype
    ) -> nn.Module:
        """This product as an add-on to a layer's output, without building it.

        A decomposed ``w2`` runs as two GEMMs of rank ``w1 cols * rank(w2)``; a whole
        ``w2`` has no such pair and holds only ``w1`` and ``w2``.
        """
        w1 = self.w1.detach().to(device, torch.float32) * self.scale
        w2_up = self.w2_up.detach().to(device, torch.float32)
        if self.w2_down is None:
            return _KronBranch(self.row, out_features, w2_up.to(dtype), w1=w1.to(dtype))
        up = torch.kron(w1, w2_up).to(dtype)
        w2_down = self.w2_down.detach().to(device, dtype)
        return _KronBranch(self.row, out_features, w2_down, up=up, slices=w1.size(1))


class _KronBranch(nn.Module):
    """``x @ kron(w1, w2).T`` on rows ``[row, row + rows)`` of the output.

    With each row of ``x`` viewed as ``X``, ``[w1 cols, w2 cols]``, that is
    ``w1 @ X @ w2.T``. A decomposed ``w2 = w2_up @ w2_down`` takes ``X @ w2_down.T``
    and then one GEMM with ``kron(w1, w2_up)``, which beats contracting a tiny ``w1``;
    a whole ``w2`` contracts ``w1`` instead.
    """

    def __init__(
        self,
        row: int,
        out_features: int,
        w2_in: torch.Tensor,
        *,
        w1: Optional[torch.Tensor] = None,
        up: Optional[torch.Tensor] = None,
        slices: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.row = row
        self.out_features = out_features
        self.slices = w1.size(1) if w1 is not None else slices
        self.register_buffer("w2_in", w2_in, persistent=False)  # w2 whole, or w2_down
        self.register_buffer("w1", w1, persistent=False)
        self.register_buffer("up", up, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x.to(self.w2_in.dtype).unflatten(-1, (self.slices, self.w2_in.size(1)))
        z = F.linear(xs, self.w2_in)
        y = (self.w1 @ z).flatten(-2) if self.up is None else F.linear(z.flatten(-2), self.up)
        if y.size(-1) == self.out_features:
            return y
        return F.pad(y, (self.row, self.out_features - self.row - y.size(-1)))


class Dense(NamedTuple):
    """A whole-layer weight, and maybe bias, addend.

    Weight-injection formats name a layer and hand its full addition rather than a
    product: ``X.diff`` for the weight, ``X.diff_b`` for the bias. The file's strength
    scales low-rank pairs and never this: the tensor is the value trained for the
    layer, so scaling it would rescale the layer, not an update to it.
    """

    weight: Optional[torch.Tensor] = None
    bias: Optional[torch.Tensor] = None

    @property
    def row(self) -> int:
        return 0

    @property
    def rows(self) -> int:
        return (self.weight if self.weight is not None else self.bias).size(0)

    @property
    def cols(self) -> int:
        """0 for a vector weight: it joins no matrix delta, only :meth:`patch`."""
        return self.weight.size(1) if self.weight is not None and self.weight.dim() == 2 else 0

    def delta(self, device: Optional[torch.device] = None) -> torch.Tensor:
        return self.weight if device is None else self.weight.to(device)

    def row_sq(self) -> torch.Tensor:
        p = self.weight.float()
        return p.pow(2).sum(dim=-1) if p.dim() == 2 else p.pow(2)


class Replacement(NamedTuple):
    """A whole-layer weight, and maybe bias, stated as the module's new absolute value.

    Weight-patch formats name a layer and hand what it must be now, not a difference
    against one base file. Applying computes the diff against the live weight — so a
    patch cut against one repack survives being loaded over another — and hands that to
    :class:`Dense`, whose undo then takes it back. Strength scales the low-rank pairs
    beside it and never this, as with a trained addend.
    """

    weight: Optional[torch.Tensor] = None
    bias: Optional[torch.Tensor] = None

    @property
    def row(self) -> int:
        return 0

    @property
    def rows(self) -> int:
        return (self.weight if self.weight is not None else self.bias).size(0)

    @property
    def cols(self) -> int:
        return self.weight.size(1) if self.weight is not None and self.weight.dim() == 2 else 0

    def to_addend(self, module: torch.nn.Module) -> Dense:
        """The difference between what the file states and what the module holds."""
        weight = bias = None
        if self.weight is not None:
            current = module.weight
            if self.weight.shape != current.shape:
                raise ValueError(
                    f"a replacement of a {tuple(current.shape)} layer carries "
                    f"{tuple(self.weight.shape)}")
            weight = (self.weight.to(current.device, torch.float32)
                      - current.detach().to(current.device, torch.float32))
        if self.bias is not None:
            if getattr(module, "bias", None) is None:
                raise ValueError("a replacement carries a bias the module does not have")
            if self.bias.shape != module.bias.shape:
                raise ValueError(
                    f"a replacement of a {tuple(module.bias.shape)} bias carries "
                    f"{tuple(self.bias.shape)}")
            bias = (self.bias.to(module.bias.device, torch.float32)
                    - module.bias.detach().to(module.bias.device, torch.float32))
        return Dense(weight, bias)


#: Any adapter a LoRA file can carry.
Adapter = Union[LowRank, Kron, Dense, Replacement]

#: What a LoRA file carries, by the name of the module each adapter targets.
Adapters = Dict[str, Tuple[Adapter, ...]]


class AdapterSum(NamedTuple):
    """Every adapter on a target, when they are not all low-rank pairs.

    A Kronecker product has no small ``up @ down``, so this answers what a layer asks
    of ``LoraFactors`` adapter by adapter, each in its own form.
    """

    adapters: Tuple[Adapter, ...]
    out_features: int

    def delta(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """The full ``[out, in]`` weight delta these adapters stand for.

        Vector weights, biases and stated whole weights belong to :meth:`patch` alone.
        """
        matrix = [a for a in self.adapters
                  if a.cols and not isinstance(a, Replacement)]
        if not matrix:
            raise ValueError("an AdapterSum of nothing but vector parts has no matrix delta")
        first = matrix[0]
        delta = torch.zeros(self.out_features, first.cols, device=device or first.device)
        for a in matrix:
            delta[a.row : a.row + a.rows] += a.delta(device)
        return delta if dtype is None else delta.to(dtype)

    def row_sq(self) -> torch.Tensor:
        """The squared norm of each row of the delta, in float32.

        Adapters on rows of their own add up row by row; where they overlap, their
        rows mix, so the dense delta is measured instead.
        """
        spans = sorted((a.row, a.row + a.rows) for a in self.adapters)
        if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
            return self.delta().pow(2).sum(dim=1)
        row_sq = torch.zeros(self.out_features, device=self.adapters[0].device)
        for a in self.adapters:
            row_sq[a.row : a.row + a.rows] += a.row_sq()
        return row_sq

    def patch(self, module: nn.Module, negate: bool = False) -> None:
        """Add every part of this sum to a layer — weight matrix, vector weight and
        bias — or subtract it all back out.

        A Replacement states the layer instead of adding to it: it is copied in, and
        only reloading the original takes it back — subtraction has no way to a
        value it never saw.
        """
        stated = [a for a in self.adapters if isinstance(a, Replacement)]
        if stated:
            if negate:
                raise RuntimeError(
                    "a stated weight is undone by reloading the layer,"
                    " not by subtraction")
            (stated,) = stated
            if stated.weight is not None:
                module.weight.data.copy_(stated.weight.to(module.weight))
            if stated.bias is not None:
                if module.bias is None:
                    raise ValueError(
                        f"a stated bias lands on a {type(module).__name__}, which has none")
                module.bias.data.copy_(stated.bias.to(module.bias))
        sign = -1.0 if negate else 1.0
        weight = module.weight
        if any(a.cols and not isinstance(a, Replacement) for a in self.adapters):
            weight.data.add_(self.delta(weight.device, weight.dtype), alpha=sign)
        for a in self.adapters:
            if isinstance(a, Dense):
                if a.weight is not None and a.weight.dim() == 1:
                    weight.data.add_(a.weight.to(weight), alpha=sign)
                if a.bias is not None:
                    if module.bias is None:
                        raise ValueError("a dense bias lands on a layer without one")
                    module.bias.data.add_(a.bias.to(module.bias), alpha=sign)

    def runtime_branch(self, device: torch.device, dtype: torch.dtype) -> nn.Module:
        """The low-rank adapters as one pair and each product as itself, added."""
        pairs = [a for a in self.adapters if isinstance(a, LowRank) and a.down.size(0)]
        branches = [
            a.runtime_branch(self.out_features, device, dtype)
            for a in self.adapters
            if isinstance(a, Kron)
        ]
        if pairs:
            pair = _combine(pairs, self.out_features)
            branches.append(pair.runtime_branch(device, dtype))
        return branches[0] if len(branches) == 1 else _BranchSum(branches)


class _BranchSum(nn.Module):
    """Several branches on one layer, added."""

    def __init__(self, branches: Sequence[nn.Module]) -> None:
        super().__init__()
        self.branches = nn.ModuleList(branches)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.branches[0](x)
        for branch in self.branches[1:]:
            y = y + branch(x)
        return y


#: What a layer is handed: one pair, or adapters that are not all pairs.
Factors = Union[LoraFactors, AdapterSum]


#: PEFT writes ``<target>.lora_A.<adapter>.weight``, with the adapter name
#: between the factor and the leaf.
_PEFT_FACTOR = re.compile(r"^(?P<base>.+\.lora_[AB])\.[^.]+\.weight$")

_RENAMES = (
    (".lora_down.weight", ".lora_A.weight"),   # sd-scripts
    (".lora_up.weight", ".lora_B.weight"),
    (".lora.down.weight", ".lora_A.weight"),   # ComfyUI
    (".lora.up.weight", ".lora_B.weight"),
    (".lora_A", ".lora_A.weight"),             # no leaf name
    (".lora_B", ".lora_B.weight"),
)


def _normalize_lora_suffix(lora_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Rewrite every factor spelling to the canonical ``lora_A``/``lora_B`` one."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in lora_sd.items():
        for old, new in _RENAMES:
            if k.endswith(old):
                k = k[: -len(old)] + new
                break
        else:
            if (m := _PEFT_FACTOR.match(k)):
                k = f"{m['base']}.weight"
        out[k] = v
    return out


_FACTOR_A = ".lora_A.weight"
_FACTOR_B = ".lora_B.weight"


def _projection_scale(lora_sd: Dict[str, torch.Tensor], alpha_key: str, rank: int) -> float:
    """``alpha / rank``, or ``1.0`` when there is no alpha key."""
    alpha = lora_sd.get(alpha_key)
    return 1.0 if alpha is None else float(alpha) / max(rank, 1)


def _parse_lora(
    lora_sd: Dict[str, torch.Tensor],
) -> Tuple[Adapters, Dict[str, torch.Tensor]]:
    """Every complete factor pair at row 0 with its ``alpha / rank``, and the rest.

    Half a factor pair is not a LoRA, so it stays in the rest, and is reported unused.
    """
    lora_sd = _normalize_lora_suffix(lora_sd)
    adapters: Adapters = {}
    for key, down in lora_sd.items():
        if not key.endswith(_FACTOR_A):
            continue
        name = key[: -len(_FACTOR_A)]
        up = lora_sd.get(f"{name}{_FACTOR_B}")
        if up is not None:
            scale = _projection_scale(lora_sd, f"{name}.alpha", down.size(0))
            adapters[name] = (LowRank(0, down, up, scale),)
    used = {f"{name}{leaf}" for name in adapters for leaf in (_FACTOR_A, _FACTOR_B, ".alpha")}
    return adapters, {k: v for k, v in lora_sd.items() if k not in used}


_LOKR = re.compile(r"^(?P<name>.+)\.lokr_(?P<part>\w+)$")
_LOKR_PARTS = {"w1", "w1_a", "w1_b", "w2", "w2_a", "w2_b"}


def _parse_lokr(
    lora_sd: Dict[str, torch.Tensor],
) -> Tuple[Adapters, Dict[str, torch.Tensor]]:
    """Every LoKr module at row 0 with its scale, and the rest.

    The scale is LyCORIS': ``alpha / dim`` when a side is stored decomposed, ``dim``
    being its rank (``w2``'s if both are), else 1. A module this cannot rebuild
    exactly (a Tucker ``t2``, DoRA, a factor that is not a matrix, a missing factor)
    stays in the rest, so it is reported unused rather than applied wrong.
    """
    modules: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, value in lora_sd.items():
        if (m := _LOKR.match(key)):
            modules.setdefault(m["name"], {})[m["part"]] = value

    adapters: Adapters = {}
    used = set()
    for name, parts in modules.items():
        complete = ("w1" in parts or {"w1_a", "w1_b"} <= parts.keys()) and (
            "w2" in parts or {"w2_a", "w2_b"} <= parts.keys()
        )
        if (
            not complete
            or not parts.keys() <= _LOKR_PARTS
            or any(t.dim() != 2 for t in parts.values())
            or f"{name}.dora_scale" in lora_sd
        ):
            continue
        dim = None
        if "w1" in parts:
            w1 = parts["w1"]
        else:
            dim = parts["w1_b"].size(0)
            w1 = parts["w1_a"].to(torch.float32) @ parts["w1_b"].to(torch.float32)
        if "w2" in parts:
            w2_up, w2_down = parts["w2"], None
        else:
            dim = parts["w2_b"].size(0)
            w2_up, w2_down = parts["w2_a"], parts["w2_b"]
        scale = _projection_scale(lora_sd, f"{name}.alpha", dim) if dim else 1.0
        adapters[name] = (Kron(0, w1, w2_up, w2_down, scale),)
        used |= {f"{name}.lokr_{part}" for part in parts} | {f"{name}.alpha"}
    return adapters, {k: v for k, v in lora_sd.items() if k not in used}


_DIFF_W, _DIFF_B = ".diff", ".diff_b"


def _parse_diff(
    lora_sd: Dict[str, torch.Tensor],
) -> Tuple[Adapters, Dict[str, torch.Tensor]]:
    """Every whole-layer addend — ``X.diff``, ``X.diff_b`` — and the rest.

    A half is still meaningful: a weight with no bias addend is how pi-H3's repack
    carries the block AdaLN projections.
    """
    parts: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, value in lora_sd.items():
        if key.endswith(_DIFF_B):
            parts.setdefault(key[: -len(_DIFF_B)], {})["bias"] = value
        elif key.endswith(_DIFF_W):
            parts.setdefault(key[: -len(_DIFF_W)], {})["weight"] = value
    adapters = {
        name: (Dense(group.get("weight"), group.get("bias")),)
        for name, group in parts.items()
    }
    used = set()
    for name, group in parts.items():
        if "weight" in group:
            used.add(name + _DIFF_W)
        if "bias" in group:
            used.add(name + _DIFF_B)
    return adapters, {k: v for k, v in lora_sd.items() if k not in used}


def _parse_replacement(
    lora_sd: Dict[str, torch.Tensor],
    names: Mapping[str, Tuple[int, Name]],
) -> Tuple[Adapters, Dict[str, torch.Tensor]]:
    """Whatever no format claimed and the model has a carrier layer for.

    A whole weight is not a format with its own spelling; it is what is left when a
    key states a layer the model carries in words no adapter format spoke. Halves of
    broken or unknown formats name no layer and stay unused, so no new format needs
    an exemption here — this reads the model, not a word list.
    """
    parts: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, value in lora_sd.items():
        if key.endswith(".weight"):
            name, factor = key[: -len(".weight")], "weight"
        elif key.endswith(".bias"):
            name, factor = key[: -len(".bias")], "bias"
        else:
            continue
        if name not in names:
            continue
        parts.setdefault(name, {})[factor] = value
    adapters = {
        name: (Replacement(group.get("weight"), group.get("bias")),)
        for name, group in parts.items()
    }
    used = {name + "." + factor for name, group in parts.items() for factor in group}
    return adapters, {k: v for k, v in lora_sd.items() if k not in used}


#: Each takes the keys of its format and hands the rest to the next; what no format
#: took is judged by the model itself, in :func:`_parse_replacement`.
_PARSERS = (_parse_lora, _parse_lokr, _parse_diff)


def _stack(
    path: str, parts: Dict[int, Tuple[Adapter, ...]], count: int
) -> Optional[Tuple[Adapter, ...]]:
    """One LoRA's block-by-block adapters laid out on the stacked layer at ``path``.

    Several projections can be trained separately but stored fused, their parts as
    row blocks. With every part present each takes its own height; a part the LoRA
    skips takes the height the others share, held by an empty adapter so its rows
    are left alone and the stack keeps its full height. Anything that cannot be laid
    out unambiguously is logged and left out.
    """
    heights = {i: max(a.row + a.rows for a in group) for i, group in parts.items()}
    widths = {a.cols for group in parts.values() for a in group}
    if len(widths) > 1 or (len(parts) < count and len(set(heights.values())) > 1):
        logger.warning("LoRA has mismatched part shapes for %s; skipping that stacking", path)
        return None

    height, width = next(iter(heights.values())), widths.pop()
    zeros = partial(torch.zeros, device=next(iter(parts.values()))[0].device)
    offset, stacked = 0, []
    for i in range(count):
        if i in parts:
            stacked += [a._replace(row=offset + a.row) for a in parts[i]]
        else:
            stacked.append(LowRank(offset, zeros(0, width), zeros(height, 0), 1.0))
        offset += heights.get(i, height)
    return tuple(stacked)


def _place(
    adapters: Adapters, names: Mapping[str, Tuple[int, Name]]
) -> Tuple[Dict[str, Tuple[str, Tuple[Adapter, ...]]], List[str]]:
    """One LoRA's adapters by the layer they land on, with the name each came by, and
    the names that reach no layer.

    Where a LoRA spells one layer twice, the spelling earlier in match order wins.
    Where it names a stacked layer both whole and by its blocks, the whole one does.
    """
    whole: Dict[str, Tuple[int, str]] = {}
    blocks: Dict[str, Dict[int, Tuple[int, str]]] = {}
    counts: Dict[str, int] = {}
    unused: List[str] = []
    for key in adapters:
        hit = names.get(key)
        if hit is None:
            unused.append(key)
            continue
        rank, name = hit
        slots = whole if name.parts == 1 else blocks.setdefault(name.path, {})
        slot = name.path if name.parts == 1 else name.part
        counts[name.path] = name.parts
        if slot in slots:
            old = slots[slot]
            kept, dropped = (old, key) if old[0] <= rank else ((rank, key), old[1])
            logger.warning("LoRA carries two spellings of %s; using %s", name.path, kept[1])
            unused.append(dropped)
            slots[slot] = kept
            continue
        slots[slot] = (rank, key)

    placed = {path: (key, adapters[key]) for path, (_, key) in whole.items()}
    for path, chosen in blocks.items():
        keys = [key for _, key in chosen.values()]
        if path in placed:
            logger.warning("LoRA carries %s whole and by its blocks; using the whole", path)
            unused += keys
            continue
        stacked = _stack(path, {i: adapters[key] for i, (_, key) in chosen.items()}, counts[path])
        if stacked is None:
            unused += keys
            continue
        placed[path] = (" + ".join(keys), stacked)
    return placed, unused


def _unwrap_compiled(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap ``torch.compile``'s ``OptimizedModule``.

    The compiled kernels reference the same parameter tensors, so mutating the
    original module's weights is visible to them, while ``state_dict`` handling
    on the wrapper is not.
    """
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def _parse(
    lora_sd: Dict[str, torch.Tensor],
    names: Optional[Mapping[str, Tuple[int, Name]]] = None,
) -> Tuple[Adapters, List[str]]:
    """Read a LoRA state dict into adapters by its own module names, and the keys none took.

    ``names`` — the layer names of the model being LoRA'd, as :func:`_place` takes them —
    lets a leftover key that states one of those layers become a :class:`Replacement`.
    Without a model to consult there is no such verdict, and leftovers stay leftovers.
    """

    def merge(found: Adapters) -> None:
        for name, group in found.items():
            if name in adapters:
                # A dense addend or whole weight is the layer's own value, so it
                # composes with any other adapter on the layer. Two competing
                # low-rank formats stay one; the format read first wins.
                if not any(isinstance(a, (Dense, Replacement))
                           for a in group + adapters[name]):
                    logger.warning("LoRA carries %s in two formats; keeping the first", name)
                    continue
                adapters[name] = adapters[name] + group
            else:
                adapters[name] = group

    adapters: Adapters = {}
    rest = lora_sd
    for parse in _PARSERS:
        found, rest = parse(rest)
        merge(found)
    if names is not None:
        found, rest = _parse_replacement(rest, names)
        merge(found)
    return adapters, list(rest)


def _combine(adapters: Sequence[Adapter], out_features: int) -> Factors:
    """The one pair summing every adapter on a target, each on its own rows.

    The rank axis is the one the product sums over, so concatenating along it is
    the exact sum of any number of LoRAs; outside an adapter's rows its ``up`` is
    zero. A lone full-height pair at scale 1 reaches the layer bit-identically.
    Adapters that are not all low-rank stay apart, as an ``AdapterSum``.
    """
    if not all(isinstance(a, LowRank) for a in adapters):
        return AdapterSum(tuple(adapters), out_features)
    if len(adapters) == 1:
        (a,) = adapters
        if a.scale == 1.0 and a.row == 0 and a.rows == out_features:
            return LoraFactors(a.down, a.up)
    downs, ups = [], []
    for a in adapters:
        up = a.up.new_zeros(out_features, a.up.size(1), dtype=torch.float32)
        up[a.row : a.row + a.rows] = a.up.to(torch.float32) * a.scale
        downs.append(a.down.to(torch.float32))
        ups.append(up)
    return LoraFactors(torch.cat(downs, dim=0), torch.cat(ups, dim=1))


def _match_adapters(
    path: str,
    out_features: int,
    placed: List[Dict[str, Tuple[str, Tuple[Adapter, ...]]]],
    multipliers: List[float],
) -> List[Adapter]:
    """Every adapter placed on ``path``, its strength folded into ``scale``.

    Consumes them, so one LoRA lands on a layer only once. A LoRA trained for a
    different height is an error.
    """
    found = []
    for layers, multiplier in zip(placed, multipliers):
        hit = layers.pop(path, None)
        if hit is None:
            continue
        name, group = hit
        height = max(a.row + a.rows for a in group)
        if height != out_features:
            raise ValueError(f"LoRA {name} has {height} rows, {path}.weight has {out_features}")
        # A dense addend or whole weight is the layer's own value, so the file's
        # strength scales the low-rank pairs of it and leaves the dense parts alone.
        found += [a if isinstance(a, (Dense, Replacement))
                  else a._replace(scale=a.scale * multiplier)
                  for a in group]
    return found


def _lora_targets(model: torch.nn.Module):
    """Yield ``(path, module)`` for every module that can carry a LoRA itself."""
    for path, module in model.named_modules():
        if hasattr(module, "apply_lora"):
            yield path, module


class _Undo(NamedTuple):
    mode: LoraMode
    factors: Optional[Factors] = None  # recomputed and subtracted: BAKED, and patches with no file behind them
    checkpoint: Optional[str] = None   # reload undo: the file this layer loaded from
    raw_key: Optional[str] = None      # ... and its weight's raw key there


#: One record per touched target, keyed by module path: what a LoRA undo takes back.
LoRAApplyResult = Dict[str, _Undo]


def apply_lora_to_model(
    model: torch.nn.Module,
    lora_sds: List[Dict[str, torch.Tensor]],
    multipliers: Optional[List[float]] = None,
    aliases: Sequence[Alias] = (),
) -> LoRAApplyResult:
    """Apply LoRAs to a model in-place, returning the state needed to undo them.

    All the LoRAs hitting one target are combined into a single ``LoraFactors``, or an
    ``AdapterSum`` when not all of them are low-rank, so a layer is handed one LoRA
    and answers with the ``LoraMode`` it used. A LoRA reaches a layer by any name in
    ``lora_names``: the layer's own path, the name the loader read it under, or one of
    the model's ``aliases``.

    A baked layer reloads its originals from the file the loader recorded for it,
    not from one the caller names: components share their key names.
    """
    base_model = _unwrap_compiled(model)
    layers = list(_lora_targets(base_model))
    names = lora_names(
        [path for path, _ in layers], aliases, getattr(base_model, "_checkpoint_names", {})
    )
    parsed = [_parse(sd, names) for sd in lora_sds]
    placements = [_place(adapters, names) for adapters, _ in parsed]
    placed = [by_layer for by_layer, _ in placements]
    multipliers = list(multipliers or [])[: len(parsed)]
    multipliers += [1.0] * (len(parsed) - len(multipliers))
    logger.info("Applying LoRA to model. multipliers: %s", multipliers)

    restore_map = getattr(base_model, "_lora_restore_map", {})
    targets: Dict[str, _Undo] = {}

    # Every layer is matched, and every adapter judged against what its module
    # carries, before any is touched, so a refused LoRA changes nothing.
    matched = [
        (path, module, adapters)
        for path, module in layers
        if (adapters := _match_adapters(path, module.out_features, placed, multipliers))
    ]
    for path, module, adapters in matched:
        kinds = getattr(module, "lora_kinds", None)
        if kinds is not None:
            for a in adapters:
                if not isinstance(a, kinds):
                    raise ValueError(
                        f"{path}: a {type(module).__name__} carries"
                        f" {' or '.join(k.__name__ for k in kinds)} adapters,"
                        f" got a {type(a).__name__}")
        if sum(isinstance(a, Replacement) for a in adapters) > 1:
            raise ValueError(f"{path}: two weight patches state the same layer")

    with inference():
        stated = []
        for path, module, adapters in matched:
            source = restore_map.get(path)
            if any(isinstance(a, Replacement) for a in adapters):
                stated.append(path)
                if source is None:
                    # No original to reload: the patch travels as the diff it states,
                    # and undo subtracts it back out.
                    adapters = [a.to_addend(module) if isinstance(a, Replacement) else a
                                for a in adapters]
            factors = _combine(adapters, module.out_features)
            mode = module.apply_lora(factors)
            reloadable = mode is LoraMode.BAKED_QUANTIZED or (
                mode is LoraMode.BAKED_PATCH and source is not None)
            if not reloadable:
                source = None
            targets[path] = _Undo(
                mode,
                None if source is not None else (
                    factors if mode in (LoraMode.BAKED, LoraMode.BAKED_PATCH) else None),
                source[0] if source else None,
                source[1] if source else None,
            )

        if stated:
            logger.info("Whole weights state the layer at: %s", ", ".join(stated))

    for i, ((_, left), (_, unnamed)) in enumerate(zip(parsed, placements)):
        unused = [*left, *unnamed]
        if unused:
            logger.warning(
                "LoRA %d has unused keys (not applied): %s",
                i, ", ".join(unused[:10]),
            )

    runtime = [p for p, u in targets.items() if u.mode is LoraMode.RUNTIME]
    baked = sum(u.mode is LoraMode.BAKED_QUANTIZED for u in targets.values())
    if baked or runtime:
        logger.info("Quantized LoRA: %d baked, %d runtime", baked, len(runtime))
        if runtime:
            logger.debug(
                "LoRA finer than the quantization step, applied at runtime: %s",
                ", ".join(runtime),
            )

    return targets


def undo_lora_on_model(
    model: torch.nn.Module,
    targets: LoRAApplyResult,
) -> None:
    """Undo a previous ``apply_lora_to_model`` (in-place).

    Baked BF16 weights get their recomputed delta subtracted; baked quantized layers,
    and patched layers whose loader recorded an original, are reloaded from their own
    checkpoint; patches with no file behind them are re-patched with the sign flipped;
    runtime branches are dropped.
    """
    if not targets:
        return

    logger.debug("Undoing LoRA on model (%d target(s))", len(targets))
    base_model = _unwrap_compiled(model)

    with inference():
        for path, undo in targets.items():
            module = base_model.get_submodule(path)
            if undo.mode is LoraMode.RUNTIME:
                module.clear_runtime_lora()
            elif undo.mode is LoraMode.BAKED_QUANTIZED:
                module.undo_lora(undo.checkpoint, undo.raw_key)
            elif undo.mode is LoraMode.BAKED_PATCH:
                if undo.checkpoint:
                    module.undo_lora(undo.checkpoint, undo.raw_key)
                else:
                    undo.factors.patch(module, negate=True)
            elif undo.factors is not None:
                param = base_model.get_parameter(f"{path}.weight")
                param.data.sub_(undo.factors.delta(param.device, param.dtype))

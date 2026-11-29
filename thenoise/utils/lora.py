"""LoRA reading, fusing, matching, combining and application to a model.

Everything up to ``apply_lora_to_model`` is pure algebra: nothing here knows what
kind of layer a LoRA lands on. A module takes one by exposing
``apply_lora(factors) -> LoraMode``; a LoRA naming anything else is reported unused.
"""
from __future__ import annotations

import enum
import logging
import re
from typing import (
    Callable,
    Collection,
    Dict,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import torch
import torch.nn as nn
import torch.nn.functional as F

from thenoise.inference import inference
from thenoise.utils.setup_logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


class LoraMode(enum.Enum):
    """How a target took a LoRA, i.e. what undo has to revert for it."""

    BAKED = "baked"                      # added to a float weight
    BAKED_QUANTIZED = "baked_quantized"  # requantized into a low-bit weight
    RUNTIME = "runtime"                  # low-rank branch, weight untouched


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


#: What a LoRA file carries, by the name of the module each adapter targets.
Adapters = Dict[str, Tuple[LowRank, ...]]


#: PEFT writes ``<target>.lora_A.<adapter>.weight``, with the adapter name
#: between the factor and the leaf.
_PEFT_FACTOR = re.compile(r"^(?P<base>.+\.lora_[AB])\.[^.]+\.weight$")

_RENAMES = (
    (".lora_down.weight", ".lora_A.weight"),   # sd-scripts
    (".lora_up.weight", ".lora_B.weight"),
    (".lora.down.weight", ".lora_A.weight"),   # ComfyUI
    (".lora.up.weight", ".lora_B.weight"),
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


def _lora_names(model_weight_key: str) -> Tuple[str, ...]:
    """Every name a trainer may give the LoRA on a model weight, in match order."""
    if not model_weight_key.endswith(".weight"):
        return ()
    dotted = model_weight_key[: -len(".weight")]
    underscored = dotted.replace(".", "_")
    return (
        f"lora_unet_{underscored}",
        underscored,
        f"diffusion_model.{dotted}",
        f"transformer.{dotted}",
        dotted,
    )


def _match_name(model_weight_key: str, names: Collection[str]) -> Optional[str]:
    """The name the LoRA targeting a model weight goes by, if any."""
    return next((name for name in _lora_names(model_weight_key) if name in names), None)


#: Fusion specs for the sub-projection stackings used here: fused module name ->
#: the sub-projections a LoRA trains it as, in the fused matrix's row order.
FUSE_QKV: Dict[str, Tuple[str, ...]] = {"qkv": ("to_q", "to_k", "to_v")}
FUSE_GATE_UP: Dict[str, Tuple[str, ...]] = {"gate_up": ("gate_layer", "proj")}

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


def _stack_prefixes(names: Iterable[str], parts: Tuple[str, ...]) -> List[str]:
    """Every prefix of a name in ``names`` that ends in one of ``parts``, separator
    included, sorted.

    A part only counts as a whole path segment, so an already-fused ``...proj.qkv``
    is not read as part ``v`` under prefix ``...proj.qk`` (which would re-fuse it into
    ``...proj.qkqkv`` and leave it unmatched). The underscore counts as a boundary
    too, because that is how sd-scripts' ``lora_unet_`` names spell the parts.
    """
    prefixes = set()
    for name in names:
        for part in parts:
            if name == part:
                prefixes.add("")
            elif any(name.endswith(f"{sep}{part}") for sep in (".", "_")):
                prefixes.add(name[: -len(part)])
    return sorted(prefixes)


def _fuse_stacked(adapters: Adapters, parts: Tuple[str, ...], fused: str) -> Adapters:
    """Move per-sub-projection adapters onto the stacked projection, each on its rows.

    Several projections can be trained separately but stored fused, their parts as
    row blocks. With every part present each takes its own height; a part the LoRA
    skips takes the height the others share, held by an empty adapter so its rows
    are left alone and the stack keeps its full height. Anything that cannot be laid
    out unambiguously is logged and left untouched. So is a prefix that already
    carries ``fused``: the LoRA shipped both spellings and stacking one onto the
    other would be a guess.
    """
    prefixes = _stack_prefixes(adapters, parts)
    if not prefixes:
        return adapters

    placed = dict(adapters)
    for prefix in prefixes:
        if f"{prefix}{fused}" in placed:
            logger.warning(
                "LoRA %s already carries a fused %s; skipping %s fusion", prefix, fused, fused
            )
            continue
        present = {p: placed[f"{prefix}{p}"] for p in parts if f"{prefix}{p}" in placed}
        heights = {p: max(a.row + a.rows for a in group) for p, group in present.items()}
        widths = {a.cols for group in present.values() for a in group}
        if len(widths) > 1 or (len(present) < len(parts) and len(set(heights.values())) > 1):
            logger.warning(
                "LoRA %s has mismatched %s shapes; skipping %s fusion",
                prefix, "/".join(parts), fused,
            )
            continue

        height, width = next(iter(heights.values())), widths.pop()
        like = next(iter(present.values()))[0].down
        offset, stacked = 0, []
        for p in parts:
            if p in present:
                stacked += [a._replace(row=offset + a.row) for a in placed.pop(f"{prefix}{p}")]
            else:
                empty = (like.new_zeros(0, width), like.new_zeros(height, 0))
                stacked.append(LowRank(offset, *empty, 1.0))
            offset += heights.get(p, height)
        placed[f"{prefix}{fused}"] = tuple(stacked)
    return placed


def _rename(adapters: Adapters, key_map: Callable[[str], str]) -> Adapters:
    """Adapter names through a model's ``key_map``, which renames LoRA keys."""
    renamed: Adapters = {}
    for name, group in adapters.items():
        name = key_map(f"{name}{_FACTOR_A}").removesuffix(_FACTOR_A)
        if name in renamed:
            logger.warning("LoRA carries two spellings of %s; keeping the last", name)
        renamed[name] = group
    return renamed


def _unwrap_compiled(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap ``torch.compile``'s ``OptimizedModule``.

    The compiled kernels reference the same parameter tensors, so mutating the
    original module's weights is visible to them, while ``state_dict`` handling
    on the wrapper is not.
    """
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def _normalize_lora_sd(
    lora_sd: Dict[str, torch.Tensor],
    key_map: Optional[Callable[[str], str]],
    fusions: Optional[Mapping[str, Sequence[str]]] = None,
) -> Tuple[Adapters, List[str]]:
    """Read an externally-named LoRA state dict into adapters by module name.

    Parse it, apply the model's ``fusions`` (in declaration order), then its
    ``key_map`` (schema renames). The keys no adapter took come back alongside.
    """
    adapters, rest = _parse_lora(lora_sd)
    for fused, parts in (fusions or {}).items():
        adapters = _fuse_stacked(adapters, tuple(parts), fused)
    if key_map is not None:
        adapters = _rename(adapters, key_map)
    return adapters, list(rest)


def _combine(adapters: Sequence[LowRank], out_features: int) -> LoraFactors:
    """The one pair summing every adapter on a target, each on its own rows.

    The rank axis is the one the product sums over, so concatenating along it is
    the exact sum of any number of LoRAs; outside an adapter's rows its ``up`` is
    zero. A lone full-height pair at scale 1 reaches the layer bit-identically.
    """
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
    model_key: str,
    out_features: int,
    lora_adapters: List[Adapters],
    multipliers: List[float],
) -> List[LowRank]:
    """Every adapter targeting ``model_key``, its strength folded into ``scale``.

    Consumes the matched names so they are not reported as unused, and so one LoRA
    can only land on one target. A LoRA trained for a different height is an error.
    """
    found = []
    for adapters, multiplier in zip(lora_adapters, multipliers):
        name = _match_name(model_key, adapters)
        if name is None:
            continue
        group = adapters.pop(name)
        height = max(a.row + a.rows for a in group)
        if height != out_features:
            raise ValueError(f"LoRA {name} has {height} rows, {model_key} has {out_features}")
        found += [a._replace(scale=a.scale * multiplier) for a in group]
    return found


def _lora_targets(model: torch.nn.Module):
    """Yield ``(path, module)`` for every module that can carry a LoRA itself."""
    for path, module in model.named_modules():
        if hasattr(module, "apply_lora"):
            yield path, module


class _Undo(NamedTuple):
    mode: LoraMode
    factors: Optional[LoraFactors] = None   # BAKED: the delta is recomputed to undo it
    checkpoint: Optional[str] = None        # BAKED_QUANTIZED: the file to reload from
    raw_key: Optional[str] = None           # BAKED_QUANTIZED: and the key to reload


#: One record per touched target, keyed by module path: what a LoRA undo takes back.
LoRAApplyResult = Dict[str, _Undo]


def apply_lora_to_model(
    model: torch.nn.Module,
    lora_sds: List[Dict[str, torch.Tensor]],
    multipliers: Optional[List[float]] = None,
    key_map: Optional[Callable[[str], str]] = None,
    fusions: Optional[Mapping[str, Sequence[str]]] = None,
) -> LoRAApplyResult:
    """Apply LoRAs to a model in-place, returning the state needed to undo them.

    All the LoRAs hitting one target are folded into a single ``LoraFactors``, so a
    layer is handed one LoRA and answers with the ``LoraMode`` it used. ``key_map``
    and ``fusions`` are the model's own naming corrections.

    A baked quantized layer reloads its originals from the file the loader recorded for
    it, not from one the caller names: components share their key names.
    """
    base_model = _unwrap_compiled(model)
    parsed = [_normalize_lora_sd(sd, key_map, fusions) for sd in lora_sds]
    lora_adapters = [adapters for adapters, _ in parsed]
    multipliers = list(multipliers or [])[: len(parsed)]
    multipliers += [1.0] * (len(parsed) - len(multipliers))
    logger.info("Applying LoRA to model. multipliers: %s", multipliers)

    restore_map = getattr(base_model, "_quantized_restore_map", {})
    targets: Dict[str, _Undo] = {}

    with inference():
        for path, module in _lora_targets(base_model):
            adapters = _match_adapters(
                f"{path}.weight", module.out_features, lora_adapters, multipliers
            )
            if not adapters:
                continue
            factors = _combine(adapters, module.out_features)
            mode = module.apply_lora(factors)
            source = restore_map.get(path) if mode is LoraMode.BAKED_QUANTIZED else None
            targets[path] = _Undo(
                mode,
                factors if mode is LoraMode.BAKED else None,
                source[0] if source else None,
                source[1] if source else None,
            )

    for i, ((_, left), adapters) in enumerate(zip(parsed, lora_adapters)):
        unused = [*left, *adapters]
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

    Baked BF16 weights get their recomputed delta subtracted, baked quantized layers are
    reloaded from their own checkpoint, runtime branches are dropped.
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
            elif undo.factors is not None:
                param = base_model.get_parameter(f"{path}.weight")
                param.data.sub_(undo.factors.delta(param.device, param.dtype))

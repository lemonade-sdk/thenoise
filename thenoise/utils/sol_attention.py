"""Block-sparse attention's kernel-side rules: what the kernel accepts, the operands it
reads, its arguments, and the gates a step passes before it is routed at all.

Two halves, split by when they are known. :func:`routing_unavailable` answers whether this
hardware and this trunk can route -- a fact of the load, so a model can say which attention
methods it answers before a step runs. :func:`route` answers whether *this step* should,
from the request, the schedule and the rows that must stay exact.

What a family *ships* is not here: the threshold, the budget, the augmentation and the part
of the schedule that routes are a recipe, and each family's lives in its own ``sparse``
module, where it can be measured. This module holds kernel facts and gates, and refuses the
combinations the kernel refuses.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import torch
from comfy_kitchen import sol_attn, sol_attn_is_available

#: The kernel's query and key block, in tokens. Sink ranges are counted in these.
BLOCK = 64
#: What the fused backends read: activations, not however a checkpoint stores weights.
DTYPES = (torch.bfloat16, torch.float16)

#: One token per query block routes individually; 256 is the kernel's ceiling. A recipe
#: chooses how much of it to ask for; an arm that regroups rows asks for none.
TOKEN_AUG_MAX = 256

#: Below this many tokens a call is not worth routing: dense is faster. Measured on
#: gfx1151 with ``bench-scripts/sparse/floor_probe.py`` (2026-12): bare budget arms cross
#: dense below 1 k tokens at every shipping head configuration; what sets this floor is
#: the grouped arm's planner, which crosses at 7.0-8.1 k — the crossed widths cluster
#: within ~1 k of each other, so it is the recipe, not the head configuration. No-sink
#: crossings: production's sink ranges nudge it slightly up. A family may pass its own
#: ``min_tokens``, and an explicit request for ``optimized`` walks past this; with the
#: grouping reused rather than replanned, the shipped recipe's floor is the bare arm's.
MIN_TOKENS = 8192


@dataclass(frozen=True)
class SolAttention:
    """One call's kernel arguments. Both sink pairs are half-open block ranges.

    ``tau`` and ``topk_ratio`` are the two selection legs -- a significance level and a budget,
    which ask different questions and are the union of what they each keep. A recipe sets them;
    neither has a default here.
    """

    tau: float
    token_aug: int = 0
    sink_blocks: Tuple[int, int] = (0, 0)
    sink_q: Tuple[int, int] = (0, 0)
    topk_ratio: float = 0.0
    #: First row of the Spark tile construction, or ``None`` for no regrouping. Rows below it keep
    #: their positions, which is what lets a sink still mean what it says: with an order, the
    #: kernel counts ``sink_blocks`` and ``sink_q`` in *reordered* blocks.
    key_order_from: Optional[int] = None


def available(device, head_dim: int) -> bool:
    """Whether this device has a compiled sol kernel this wide.

    The widths are the backend's, not a list kept here: it builds its kernel once per head
    width it ships and answers for each of them apart, so a trunk of a width nobody compiled
    is refused by the same call that answers for the hardware.
    """
    return bool(sol_attn_is_available(torch.device(device), head_dim))


@lru_cache(maxsize=8)
def routing_unavailable(device, dtype: torch.dtype,
                        head_dim: int) -> Optional[str]:
    """Why this hardware cannot route this trunk, or ``None`` when it can.

    A fact of the load rather than of a step: a model consults it once and answers
    ``attention_methods`` from it, and every step that asks again hits the cache. The answer
    is a sentence because it is what a refused request says.

    The device is refused outside :func:`available` because that is the seam a measurement
    patches: a gate inside it cannot be shown to work once it is patched.
    """
    # The kind is read without building a device object, so this answers on a CPU-only
    # build too -- and the memo key stays hashable for a caller holding a path string.
    kind = getattr(device, "type", None) or str(device).split(":")[0]
    if kind != "cuda":
        return f"{device}"
    if not available(device, head_dim):
        return f"no sol_attn kernel for a {head_dim}-wide head on {device}"
    if dtype not in DTYPES:
        return f"{dtype} activations; the fused backends take bf16 or fp16"
    return None


def route(*, tokens: int, sigma: float, method: str, sinks: Tuple[int, int],
          device, dtype: torch.dtype, head_dim: int, tau: float,
          window: Optional[Tuple[float, float]] = None,
          dense_rows: Optional[Tuple[int, int]] = None,
          min_tokens: Optional[int] = None,
          topk_ratio: float = 0.0, key_order_from: Optional[int] = None,
          token_aug: int = 0) -> Optional[SolAttention]:
    """This step's kernel arguments, or ``None`` to keep it dense.

    The per-step half of the decision: what the request asked for, where the schedule has
    got to, how long the sequence is, and which rows a family insists stay exact. Whether
    this hardware can route at all is :func:`routing_unavailable`, so asking costs a lookup.

    The selection -- ``tau``, ``topk_ratio``, ``token_aug``, and whether ``key_order_from``
    regroups the rows -- comes in from the caller, because it is the family's measured
    recipe and not a property of the kernel.

    ``min_tokens`` is read at call time rather than bound as a default, so it can be lowered
    without restating the other gates.
    """
    if method == "full":
        return None
    if routing_unavailable(device, dtype, head_dim) is not None:
        return None
    floor = MIN_TOKENS if min_tokens is None else min_tokens
    # The crossover is an economy, so an explicit request walks past it.
    if method != "optimized" and tokens < floor:
        return None
    if window is not None and not window[1] <= sigma <= window[0]:
        return None
    if key_order_from is not None:
        if key_order_from % BLOCK:
            raise ValueError(f"route: key_order_from must be a multiple of {BLOCK}, got {key_order_from}")
        if token_aug:
            raise ValueError("route: a row order and token_aug are alternatives; once blocks hold "
                             "similar keys the kernel takes the pooled tail per row")
    return SolAttention(tau, token_aug, sinks, dense_rows or (0, 0),
                        topk_ratio=topk_ratio, key_order_from=key_order_from)


@torch._dynamo.disable()
def sol_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  plan: SolAttention) -> torch.Tensor:
    """The kernel, on ``[B, T, H, D]`` operands, returning the same order.

    An island of its own because its arguments are Python block counts that dynamo would
    otherwise guard on. Letting the kernel be traced instead measured at equal speed — the
    call is
    already a ``torch.library`` custom op with a fake — so this is the simpler of two options,
    not the faster one.

    The operands arrive as a fused qkv projection's three slices, so a token's pitch is
    ``3 * H * D`` rather than ``H * D``; the kernel reads that, measured bit-identical to
    packed copies at a length that is a whole number of blocks and one that is not. Nothing
    is copied on the way in, which a dense path does not get to say about itself: see
    :func:`thenoise.utils.attention.uniform_layout`.
    """
    return sol_attn(q, k, v, tau=plan.tau, sink_blocks=list(plan.sink_blocks),
                    sink_q=list(plan.sink_q), token_aug=plan.token_aug,
                    topk_ratio=plan.topk_ratio, key_order_from=plan.key_order_from)

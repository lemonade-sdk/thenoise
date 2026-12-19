"""Block-sparse attention's kernel-side rules: what the kernel accepts, the operands it
reads, its arguments, and the gates a step passes before it is routed at all.

Two halves, split by when they are known. :func:`routing_unavailable` answers whether this
hardware and this trunk can route -- a fact of the load, so a model can say which of its
optimizations it answers before a step runs. :func:`route` answers whether *this step*
should, from the schedule and the rows that must stay exact.

What a family *ships* is not here: the threshold, the budget, the augmentation and the part
of the schedule that routes are a recipe, and each family's lives in its own ``sparse``
module, where it can be measured. This module holds kernel facts and gates, and refuses the
combinations the kernel refuses.
"""

from __future__ import annotations

import inspect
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
#: gfx1151.
MIN_TOKENS = 10240


@dataclass(frozen=True)
class SolAttention:
    """One step's routing answer: the kernel arguments, plus the identity a cached
    Spark grouping is keyed on. Both sink pairs are half-open block ranges.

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
    #: The step this plan was cut for. A flow schedule descends, so a sigma that fails to
    #: descend says a new run has begun and :class:`OrderCache` drops its grouping rather
    #: than carry one video's tiles into another. The default never descends, so a plan built
    #: without one replans every call.
    sigma: float = 0.0
    #: How many routed steps one grouping may serve. 1 replans every call, which is what the
    #: kernel's public entry point does anyway.
    order_refresh: int = 1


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

    A fact of the load rather than of a step: a model consults it once for what it
    offers, and every step that asks again hits the cache. The answer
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


def prefix_sinks(rows: int) -> Tuple[int, int]:
    """The exact-KV blocks covering the first ``rows`` — the rows a family will not
    pool (a prompt and its references, an i2v anchor frame) — and the line the
    Spark regrouping starts past (``key_order_from=sinks[1] * BLOCK``): a regroup
    moves the target's rows and must leave the prefix where its sinks say it is.
    """
    return (0, -(-rows // BLOCK))


def route(*, tokens: int, sigma: float, sinks: Tuple[int, int],
          device, dtype: torch.dtype, head_dim: int, tau: float,
          order_refresh: int,
          window: Optional[Tuple[float, float]] = None,
          dense_rows: Optional[Tuple[int, int]] = None,
          min_tokens: Optional[int] = None,
          topk_ratio: float = 0.0, key_order_from: Optional[int] = None,
          token_aug: int = 0) -> Optional[SolAttention]:
    """This step's kernel arguments, or ``None`` to keep it dense.

    The per-step half of the decision: where the schedule has got to, how long the
    sequence is, and which rows a family insists stay exact. Whether the run permits
    routing is the caller's question, not this one; whether the hardware can is
    :func:`routing_unavailable`, so asking costs a lookup.

    The selection -- ``tau``, ``topk_ratio``, ``token_aug``, and whether ``key_order_from``
    regroups the rows -- comes in from the caller, because it is the family's measured
    recipe and not a property of the kernel. So does ``order_refresh``, the same recipe's
    verdict on how long one grouping may serve (see :class:`OrderCache`).

    ``min_tokens`` is read at call time rather than bound as a default, so it can be lowered
    without restating the other gates.
    """
    if routing_unavailable(device, dtype, head_dim) is not None:
        return None
    floor = MIN_TOKENS if min_tokens is None else min_tokens
    if tokens < floor:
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
                        topk_ratio=topk_ratio, key_order_from=key_order_from,
                        sigma=sigma, order_refresh=order_refresh)


@lru_cache(maxsize=1)
def grouped_backend():
    """The compiled backend's own ``sol_attn`` -- the one that takes ``order=`` -- and its
    ``sol_key_order``, or ``None`` when reuse has no seam to land on.

    The public op plans the grouping per call and cannot be handed one, so reuse goes
    through the backend behind it, picked the way ``sol_attn_is_available`` picks: HIP under
    a ROCm build where it registers, CUDA elsewhere. Importing HIP is what loads the ROCm
    runtime, so that one is imported under a ROCm build only -- kitchen's own rule. Anything
    that fails to resolve, or a backend whose entry takes no order, answers ``None`` and the
    caller replans through the public API: reuse is an optimization, never a requirement.
    """
    try:
        from comfy_kitchen import registry
        if getattr(torch.version, "hip", None):
            if not registry.is_available("hip"):
                return None
            from comfy_kitchen.backends import hip as backend
        else:
            from comfy_kitchen.backends import cuda as backend
            if not getattr(backend, "_EXT_AVAILABLE", False):
                return None
        kernel = getattr(backend, "sol_attn", None)
        planner = getattr(backend, "sol_key_order", None)
        if kernel is None or planner is None \
                or "order" not in inspect.signature(kernel).parameters:
            return None
        return kernel, planner
    except Exception:
        return None


class OrderCache:
    """One attention module's Spark grouping, reused across steps.

    A row order is a heuristic tile, not a correctness invariant: the kernel takes any
    permutation and returns the output in the caller's row order, so a stale grouping
    changes only which tokens share a key block, never what the attention computes. That is
    what makes reuse legal. What makes it worth having: the planner costs roughly the same
    per call however long the sequence, while the routed win is quadratic -- the intercept
    alone can price a routed run above its dense one, which is how a grouped arm that beat
    its threshold arm in a kernel sweep lost to it end to end.

    A flow schedule descends, so a sigma that fails to descend says the run changed and the
    grouping is dropped rather than carried across generations. A recipe that refuses
    staleness asks for ``order_refresh=1``, which is exactly the replanning the public entry
    point does.
    """

    def __init__(self) -> None:
        self._key: Optional[Tuple] = None
        self._sigma: Optional[float] = None
        self._since = 0
        self.order: Optional[torch.Tensor] = None

    def order_for(self, key_order, q: torch.Tensor, k: torch.Tensor,
                  plan: SolAttention) -> torch.Tensor:
        """The grouping for ``plan.key_order_from``, planned when its cadence or its identity
        says it must be. ``key_order`` is the backend's planner, handed in because the caller
        resolved it as the pair of the kernel that will consume the order.
        """
        key = (q.shape, q.dtype, str(q.device))
        if (self.order is None or key != self._key or plan.order_refresh <= 1
                or self._sigma is None or not plan.sigma < self._sigma
                or self._since % plan.order_refresh == 0):
            # Spark's planner is eager linalg over matmuls, and a bf16 autocast —
            # which the image trunks run a whole denoise in — recasts its fp32
            # Gram to bf16 before eigh is asked to factor it. The order is an
            # int32 permutation: what the estimate ran in is not in what it says.
            with torch.autocast(device_type=q.device.type, enabled=False):
                self._key, self.order = key, key_order(q, k, plan.key_order_from)
            self._since = 0
        self._sigma = plan.sigma
        self._since += 1
        return self.order


@torch._dynamo.disable()
def sol_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  plan: SolAttention,
                  grouping: Optional[OrderCache] = None) -> torch.Tensor:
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

    ``grouping`` is this attention module's :class:`OrderCache`. When the plan regroups rows
    and the compiled backend takes orders, the planner runs on the cache's cadence and the
    order goes in as such; without one of the two, the public entry point plans the grouping
    itself, which is correct and pays for it every call.

    The kernel takes one dtype and has no autocast policy of its own, while an autocast
    run's ``F.rms_norm`` is on fp32: the operands are brought to v's dtype — the one the
    projection wrote — which is the reconciliation the dense path gets from autocast at
    SDPA's op boundary.
    """
    if q.dtype is not v.dtype or k.dtype is not v.dtype:
        q, k = q.to(v.dtype), k.to(v.dtype)
    if plan.key_order_from is not None and grouping is not None:
        entry = grouped_backend()
        if entry is not None:
            kernel, key_order = entry
            order = grouping.order_for(key_order, q, k, plan)
            return kernel(q, k, v, tau=plan.tau, sink_blocks=list(plan.sink_blocks),
                          sink_q=list(plan.sink_q), token_aug=plan.token_aug,
                          topk_ratio=plan.topk_ratio, order=order)
    return sol_attn(q, k, v, tau=plan.tau, sink_blocks=list(plan.sink_blocks),
                    sink_q=list(plan.sink_q), token_aug=plan.token_aug,
                    topk_ratio=plan.topk_ratio, key_order_from=plan.key_order_from)

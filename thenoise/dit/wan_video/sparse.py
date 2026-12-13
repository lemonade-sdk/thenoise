"""Sol attention on the Wan trunk: the recipe, and which rows a routed step keeps exact.

The kernel's rules and the gates every run passes are in
:mod:`thenoise.utils.sol_attention`. What is Wan's own is the shipped configuration -- the
selection, the grouping, the window -- plus a sink range and where the window comes from:
its self-attention carries no mask, and the prompt reaches the trunk
through cross-attention, which is far too short to route and is never offered a plan.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch

from thenoise.samplers import sigma_at
from thenoise.utils.attention import DEFAULT_ATTENTION
from thenoise.utils.sol_attention import BLOCK, SolAttention, route


TAU = 1.3
TOPK = 0.10
TOKEN_AUG = 0
WINDOW = (0.2, 1.0)
#: Routed steps one grouping of the rows serves: the planner is per-call cost roughly
#: constant in length while the routed win is quadratic, which is why the grouped arm wins
#: at high resolutions and loses at 832x480 when it re-plans every call. Video is where
#: cross-step groupings survived; see OrderCache in thenoise.utils.sol_attention.
ORDER_REFRESH = 2


def wan_sinks(tokens_per_frame: int) -> Tuple[int, int]:
    """Exact-KV key blocks: the first frame's tokens, attended exactly by every query.

    Routing happens in self-attention, whose sequence is the clip alone, so the rows worth a
    full price are the clip's beginning — the conditioned frame in an image-to-video run and
    the anchor the rest of the clip has to agree with in a text one. A frame out of ``frames``
    is also what makes this affordable: the range is a fraction of the work that shrinks as
    clips get longer, which is the direction a feature wants to be in.
    """
    return (0, -(-tokens_per_frame // BLOCK))


def window_sigmas(sigmas: Sequence[float],
                  window: Tuple[float, float] = WINDOW) -> Tuple[float, float]:
    """The run's sigma at each end of ``window``, high first.

    Interpolated on the whole clip's ladder, so a percent is a fraction of the descent
    however few steps were asked for and however many transformers walk it: a two-expert
    run cuts one ladder into spans, and the window protects the beginning of the ladder,
    not of each span.
    """
    return sigma_at(sigmas, 1.0 - window[0]), sigma_at(sigmas, 1.0 - window[1])


def wan_plan(*, tokens: int, tokens_per_frame: int, dtype: torch.dtype, head_dim: int,
             device, sigma: float, window: Tuple[float, float],
             method: str = DEFAULT_ATTENTION) -> SolAttention | None:
    """This step's kernel arguments, or ``None`` to keep the step dense.

    Decided by the adapter, outside the compiled blocks: reading a per-step sigma inside them
    would be a dynamo guard on a value that changes every step. ``window`` is in sigmas, high
    first, because that is what a flow schedule with a shift can answer in.
    """
    sinks = wan_sinks(tokens_per_frame)
    return route(tokens=tokens, sigma=sigma, method=method,
                 sinks=sinks, device=device, dtype=dtype,
                 head_dim=head_dim, window=window, tau=TAU, topk_ratio=TOPK,
                 token_aug=TOKEN_AUG, order_refresh=ORDER_REFRESH,
                 # Grouping starts where the sinks stop: with a row order the kernel counts
                 # sink blocks after the regrouping, so the first frame stays what
                 # sink_blocks names only above this row.
                 key_order_from=sinks[1] * BLOCK)

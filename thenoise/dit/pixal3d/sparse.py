from __future__ import annotations

from typing import Optional

import torch

from thenoise.utils.sol_attention import (HEAD_DIM, SolAttention, route,
                                          routing_unavailable)

#: Every token is a voxel, so no key block is more worth keeping than any other.
SINKS = (0, 0)

#: High sigma first: routing is off for the last fifth of a schedule that runs 1 → 0.
#: ``route`` takes a window in sigmas, which a flow model can state directly.
FLOW_WINDOW = (1.0, 0.2)


def widened(width: int) -> Optional[int]:
    """The head width the kernel reads a ``width``-wide head at, ``None`` when it is too wide.

    Padding is the same maths — a padded dot product is the unpadded one — so a trunk
    narrower than the tile is not blocked by its own width.
    """
    return HEAD_DIM if width <= HEAD_DIM else None


def routing_blocked(device, dtype: torch.dtype, width: int) -> Optional[str]:
    """Why this box cannot route this trunk, ``None`` when it can."""
    head = widened(width)
    if head is None:
        return (f"a {width}-wide head, wider than the kernel's {HEAD_DIM}; padding only takes "
                f"heads up to that width")
    return routing_unavailable(device, dtype, head)


def lattice_plan(*, tokens: int, sigma: float, method: str, device, dtype: torch.dtype,
                 width: int) -> Optional[SolAttention]:
    """This step's kernel arguments, ``None`` to keep it dense.

    Decided outside the blocks: a per-step sigma read inside a compiled block is a dynamo
    guard on a value that changes every step.
    """
    head = widened(width)
    if head is None:
        return None
    return route(tokens=tokens, sigma=sigma, method=method, sinks=SINKS, device=device,
                 dtype=dtype, head_dim=head, window=FLOW_WINDOW)

"""Sol attention on the Ideogram 4.6 trunk: the recipe, and which rows a routed
step keeps exact.

The kernel's rules and the gates every run passes are in
:mod:`thenoise.utils.sol_attention`; the budget (Eq. 12 of the paper,
``a(t) = G / omega_eta(t)``) is :func:`thenoise.utils.c2s.spatial_window`. What
is this family's own is reading one into the other, and where it refuses to.

Unlike the other families, the kept fraction is not a shipped constant: the
law answers per step, from the sigma the step actually takes rather than a
precomputed ladder — a timestep-aligned transition retimes its landing step,
an explicit ``--sigmas`` grid is whatever the caller brought, and the budget
should track the noise either way. The coarse phase and the budget compose
without talking: coarse steps never route (the family rule, told here as
``dense``), and the window floor inside ``spatial_window`` is what makes the
standalone phase — coarse off — honest at any grid.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from thenoise.utils.c2s import Spectrum, spatial_window
from thenoise.utils.optimizations import SPARSE_ATTENTION, allowed
from thenoise.utils.sol_attention import (SolAttention, prefix_sinks, route)

#: The uncertainty threshold of Eq. 10: how much posterior variance still buys
#: a window wide enough to trust. 0.7 is where the paper post-trains; 0.5 is
#: the mid.
ETA = 0.5

#: The significance leg of the selection, off: the C2S budget is the whole
#: trajectory, so a routed step keeps exactly the measured fraction and a
#: quality verdict stays attributable to the law rather than to a second dial.
TAU = 0.0

#: Above this kept fraction the step runs dense: routing's fixed costs what
#: the few skipped blocks would save.
DENSE_KEEP = 0.85

#: The shortest sequence worth routing. The shared floor was measured on
#: clip-length sequences, and 2 MP — the smallest canvas this model renders
#: well — sits under it; the routed arm already beats the trunk's dense entry
#: there (``scripts/sol_attn_bench.py``), so images keep a floor of their own.
MIN_TOKENS = 4096


def keep(sigma: float, grid: Tuple[int, int], spectrum: Spectrum) -> float:
    """The fraction of the target's tokens the law says a step at ``sigma`` needs.

    1.0 means dense. The 2x2 patch cancels between window and grid, so cells
    and tokens answer the same ratio.
    """
    win = spatial_window(sigma, grid, spectrum, ETA)
    kept = min(win, grid[0]) * min(win, grid[1])
    return min(1.0, kept / (grid[0] * grid[1]))


def sol_plan(*, dense: bool, grid: Tuple[int, int], prefix_length: int,
             sigma: float, spectrum: Spectrum, dtype: torch.dtype, head_dim: int,
             device) -> Optional[SolAttention]:
    """This step's kernel arguments, or ``None`` to keep it dense.

    Decided outside the compiled blocks, and never on a coarse step: the coarse
    latent is already this step's approximation. The conditioning prefix — text
    and references — is exact KV for every query and its own rows attend dense.

    The rows reach the kernel as the grid lays them out. Spark's regrouping
    costs a full dense attention call per replan on this hardware — timed
    apart in ``scripts/sol_attn_bench.py`` — which a video sequence amortizes
    under its quadratic win and an image does not, and neighbouring patches
    already attend alike without a planner grouping them.
    """
    if dense or SPARSE_ATTENTION not in allowed():
        return None
    fraction = keep(sigma, grid, spectrum)
    if fraction >= DENSE_KEEP:
        return None
    sinks = prefix_sinks(prefix_length)
    return route(tokens=prefix_length + grid[0] * grid[1], sigma=sigma,
                 sinks=sinks, dense_rows=sinks, device=device, dtype=dtype,
                 head_dim=head_dim, tau=TAU, topk_ratio=fraction,
                 min_tokens=MIN_TOKENS, key_order_from=None, order_refresh=1)

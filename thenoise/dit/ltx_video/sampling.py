"""LTX's released two-stage sigma recipe, resampled to the requested step count.

The distilled release publishes both grids rather than a formula: the main ladder is run
whole at the low resolution, then the video half is spatially upscaled, re-noised to the
published refine level and polished on the refine grid. The request's ``steps`` therefore
sizes the main stage, while the refine pass keeps its published span and the same share of
the recipe it has in the release — three of the eight intervals.
"""
from __future__ import annotations

from thenoise.utils.math import time_shift

#: The released distilled ladder: eight intervals, one per denoise step at the default.
MAIN_GRID = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)

#: The refine pass, from the re-noise level the release hands the upscaler to clean.
REFINE_GRID = (0.909375, 0.725, 0.421875, 0.0)


#: The full, non-distilled model's ladder ends here rather than on clean: the grid is
#: stretched to it after the shift is applied.
FULL_TERMINAL = 0.1


def full_sigmas(steps: int, shift: float) -> list[float]:
    """The full model's ladder at ``shift``: a uniform grid warped by the shift, then
    stretched so its last value lands on :data:`FULL_TERMINAL`. ``steps`` steps,
    descending, terminal ``0.0`` last.

    Upstream takes the shift from the latent's token count; a request answers that
    question itself, which makes this the same construction with the count pinned.
    """
    grid = [time_shift(1.0 - i / steps, shift) for i in range(steps)]
    tail = 1.0 - grid[-1]
    if tail > 0.0:
        scale = tail / (1.0 - FULL_TERMINAL)
        grid = [1.0 - (1.0 - one) / scale for one in grid]
    return grid + [0.0]


__all__ = ["FULL_TERMINAL", "MAIN_GRID", "REFINE_GRID", "full_sigmas"]

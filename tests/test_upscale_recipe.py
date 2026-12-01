"""``upscale.recipe.Refine`` — the ladder, and the equivalence the move rests on.

Weight-free, like the rest of the package's tests.
"""
from __future__ import annotations

import pytest

from thenoise.models.moss_image import MossImageModel
from thenoise.models.pixel_base import PixelModel
from thenoise.upscale import DEFAULT_REFINE, Refine


def test_the_default_refine_is_one_value_the_base_class_carries():
    assert PixelModel.REFINE is DEFAULT_REFINE
    assert DEFAULT_REFINE.sigma == 0.25
    assert DEFAULT_REFINE.count == 1


def test_a_release_that_names_a_weaker_cleaning_says_so():
    """MOSS cleans at a tenth of noise; the base default must not creep onto it."""
    assert MossImageModel.REFINE != DEFAULT_REFINE
    assert MossImageModel.REFINE.sigma < DEFAULT_REFINE.sigma


@pytest.mark.parametrize("sigma", [0.25, 0.1, 0.4, 1.0 / 3, 0.909375])
@pytest.mark.parametrize("steps", [1, 2, 3, 4, 7, 12])
def test_a_two_point_ladder_walks_the_grid_the_pipeline_used_to_build(sigma, steps):
    """Bit for bit, not merely close.

    The refine's noise scaling and step count are asserted in ``test_pipeline.py``;
    what is pinned here is that moving the grid into a recipe neither re-tuned the
    descent nor changed it in the last bits, so an image run's pixels are unchanged.
    """
    walked = Refine(ladder=(sigma, 0.0), steps=steps).grid()
    built = [sigma * (1 - i / steps) for i in range(steps + 1)]

    assert len(walked) == len(built)
    assert all(a == b for a, b in zip(walked, built))


def test_a_released_ladder_survives_its_own_step_count():
    """``steps = len(ladder) - 1`` returns the published grid, unscaled."""
    grid = (0.909375, 0.725, 0.421875, 0.0)
    recipe = Refine(ladder=grid)
    assert recipe.count == 3
    assert recipe.grid() == list(grid)


def test_a_recipe_is_a_value_the_decode_cache_key_can_hold():
    assert len({DEFAULT_REFINE, Refine(ladder=(0.25, 0.0))}) == 1
    assert DEFAULT_REFINE != Refine(ladder=(0.1, 0.0))


@pytest.mark.parametrize(
    "ladder",
    [(0.25,), (0.25, 0.5), (0.25, 0.0, 0.0), (1.0, 0.5)],
    ids=["one-point", "ascending", "flat-end", "no-zero-end"],
)
def test_a_ladder_that_is_not_a_descent_to_zero_is_refused(ladder):
    with pytest.raises(ValueError):
        Refine(ladder=ladder)

"""``upscale.recipe.Refine`` — the ladder, and the equivalence the move rests on.

Weight-free, like the rest of the package's tests.
"""
from __future__ import annotations

import pytest

from thenoise.models.moss_image import MossImageModel
from thenoise.upscale import DEFAULT_REFINE, Refine, UpscalerSpec


def test_the_default_refine_is_one_value_no_spec_restates():
    assert UpscalerSpec("test:mock").refine is DEFAULT_REFINE
    assert DEFAULT_REFINE.sigma == 0.25
    assert DEFAULT_REFINE.count == 1
    assert DEFAULT_REFINE.sampler == "euler"  # an image refine never followed the run


def test_a_release_that_names_a_weaker_cleaning_says_so():
    """MOSS cleans at a tenth of noise; the default must not creep onto it."""
    refine = MossImageModel.LATENT_UPSCALE.refine
    assert refine != DEFAULT_REFINE
    assert refine.sigma < DEFAULT_REFINE.sigma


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


def test_a_share_of_the_run_lands_on_the_span_the_release_publishes():
    """The recipe says the share; the arithmetic is checked against the published grids."""
    from thenoise.dit.ltx_video.sampling import MAIN_GRID, REFINE_GRID

    recipe = Refine(ladder=REFINE_GRID, share=3 / 8)
    published = (len(REFINE_GRID) - 1) / (len(MAIN_GRID) - 1)
    assert recipe.steps_for(8) == len(REFINE_GRID) - 1
    for steps in (1, 4, 8, 12, 20, 50):
        assert recipe.steps_for(steps) == max(1, round(steps * published))


def test_a_resolved_recipe_states_the_length_a_record_owes():
    recipe = Refine(ladder=(0.909375, 0.725, 0.421875, 0.0), share=3 / 8,
                    seed_offset=5, sampler="dpmpp")

    resolved = recipe.resolved(20)

    assert resolved.count == 8
    assert resolved.share is None
    assert (resolved.seed_offset, resolved.sampler) == (5, "dpmpp")
    assert resolved.resolved(99) is resolved  # a stated length is not re-derived
    assert recipe.resolved(20) != recipe  # the declaration itself is left alone


@pytest.mark.parametrize("recipe", [
    pytest.param(lambda: Refine(ladder=(0.5, 0.0), steps=2, share=0.5),
                 id="states-both"),
    pytest.param(lambda: Refine(ladder=(0.5, 0.0), share=0.0), id="no-share"),
    pytest.param(lambda: Refine(ladder=(0.5, 0.0), share=1.5), id="more-than-the-run"),
])
def test_a_length_that_could_be_answered_two_ways_is_refused(recipe):
    with pytest.raises(ValueError):
        recipe()


def test_a_share_recipe_asked_for_its_own_length_says_which_question_it_is():
    recipe = Refine(ladder=(0.5, 0.0), share=0.5)
    with pytest.raises(ValueError, match="steps_for"):
        recipe.count


def test_the_request_knobs_carry_the_rest_of_the_recipe():
    """A knob sizes the cleaning; the recipe's seed offset and solver survive the copy."""
    recipe = Refine(ladder=(0.909375, 0.5, 0.0), steps=3, seed_offset=5)

    sized = recipe.with_request(steps=2)

    assert (sized.count, sized.seed_offset) == (2, 5)
    assert recipe.with_request() is recipe


def test_a_recipe_is_a_value_the_decode_cache_key_can_hold():
    assert len({DEFAULT_REFINE, Refine(ladder=(0.25, 0.0), sampler="euler")}) == 1
    assert DEFAULT_REFINE != Refine(ladder=(0.1, 0.0))


@pytest.mark.parametrize(
    "ladder",
    [(0.25,), (0.25, 0.5), (0.25, 0.0, 0.0), (1.0, 0.5)],
    ids=["one-point", "ascending", "flat-end", "no-zero-end"],
)
def test_a_ladder_that_is_not_a_descent_to_zero_is_refused(ladder):
    with pytest.raises(ValueError):
        Refine(ladder=ladder)


# ------------------------------------------------------- the tail written out


def test_a_written_out_tail_is_walked_as_written():
    """Its first rung is where the cleaning starts, its span how long."""
    recipe = Refine(ladder=(0.909375, 0.5, 0.0), steps=3, seed_offset=5, sampler="unipc")

    written = recipe.with_request(sigmas=(0.4, 0.2, 0.0))

    assert (written.sigma, written.count) == (0.4, 2)
    assert written.grid() == [0.4, 0.2, 0.0]
    # What the grid says nothing about stays the recipe's.
    assert (written.seed_offset, written.sampler) == (5, "unipc")


def test_a_written_out_tail_answers_the_share_of_the_run_it_ends():
    shared = Refine(ladder=(0.909375, 0.5, 0.25, 0.0), share=3 / 8)

    written = shared.resolved(8).with_request(sigmas=(0.6, 0.0))

    assert (written.share, written.count) == (None, 1)


def test_a_written_out_tail_is_recorded_as_one_however_ordinary_it_looks():
    """Resampled to the same rungs, a recipe and a caller's grid are the same numbers, so
    it is the provenance the record carries.
    """
    written = Refine(ladder=(0.25, 0.0)).with_request(sigmas=(0.25, 0.125, 0.0))
    recipe = Refine(ladder=(0.25, 0.0), steps=2)

    assert written.grid() == recipe.grid()
    assert written.describe() == {"sigmas": [0.25, 0.125, 0.0]}
    assert recipe.describe() == {"steps": 2, "denoise": 0.25}


@pytest.mark.parametrize("knob", [{"steps": 2}, {"denoise": 0.1}, {"denoise": 0.0}],
                         ids=["steps", "denoise", "declined"])
def test_a_written_out_tail_and_a_knob_are_two_answers_to_one_question(knob):
    with pytest.raises(ValueError, match="two answers to how the cleaning runs"):
        Refine(ladder=(0.25, 0.0)).with_request(sigmas=(0.4, 0.0), **knob)

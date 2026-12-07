import logging
import math
from dataclasses import dataclass
from typing import Optional

import pytest

from thenoise.mesh.finish.options import DEFAULTS as FINISH_DEFAULTS, MeshFinishOptions
from thenoise.mesh.options import (ShapeOptions, VolumeOptions, figures, options_for)
from thenoise.mesh.spec import MeshSpec, mode_of
from thenoise.utils.attention import DEFAULT_ATTENTION
from thenoise.utils.options import defaults_of, option, option_meta, option_names

DEFAULTS = {
    "attention": DEFAULT_ATTENTION,
    "output_format": "glb",
    "num_latents": 4096,
    "steps": 30,
    "sigmas": None,
    "flow_shift": None,
    "guidance_scale": 5.0,
    "sampler": "euler",
    "octree_resolution": 384,
    "bounds": 1.01,
    "mc_level": 0.0,
    "scale": 0.001,
}

PREF_TO_KNOB = {option_meta(VolumeOptions, name).get("pref") or name: name
                for name in option_names(VolumeOptions)}


def edges(name):
    meta = option_meta(VolumeOptions, name)
    return meta["ge"], meta["le"]


def resolve(**overrides):
    return MeshSpec(**overrides).resolve(DEFAULTS, VolumeOptions)


def test_a_picture_makes_it_an_image_to_shape_request():
    assert mode_of(()) == "t2d"
    assert mode_of((b"png",)) == "i2d"
    assert resolve(image=b"png").mode == "i2d"
    assert resolve(image=b"png").images == (b"png",)


def test_several_pictures_are_views_of_the_one_shape_asked_for():
    assert mode_of((b"front", b"left")) == "mv2d"
    resolved = resolve(image=[b"front", b"left", b"back"])
    assert (resolved.mode, resolved.images) == ("mv2d", (b"front", b"left", b"back"))


def test_the_models_defaults_fill_what_the_request_left_out():
    resolved = resolve()
    for own, value in DEFAULTS.items():
        name = PREF_TO_KNOB.get(own, own)
        seen = (getattr(resolved.options, name) if name in option_names(VolumeOptions)
                else getattr(resolved, name))
        assert seen == value, own

    # A knob no preference answers falls back on the declaration, and nothing else.
    no_scale = {one: value for one, value in DEFAULTS.items() if one != "scale"}
    assert (MeshSpec().resolve(no_scale, VolumeOptions).options.scale
            == defaults_of(ShapeOptions)["scale"])


def test_the_request_values_win_over_the_defaults():
    resolved = resolve(latents=1024, steps=4, guidance_scale=1.0, sampler="dpm++_3m_sde",
                       octree_resolution=96, bounds=1.5, mc_level=0.02, scale=100.0, seed=7)
    assert resolved.options.latents == 1024
    assert resolved.steps == 4
    assert resolved.options.octree_resolution == 96
    assert resolved.options.bounds == 1.5
    assert resolved.options.mc_level == 0.02
    assert resolved.options.scale == 100.0, "no format carries a unit, so the run decides"
    assert resolved.seed == 7


# ------------------------------------------------------------------ the ladder

GRID = [1.0, 0.6, 0.2]


def test_a_ladder_answers_how_long_the_run_is():
    resolved = resolve(sigmas=GRID)
    assert resolved.sigmas == (*GRID, 0.0)
    assert resolved.steps == len(GRID), "one step per interval, not the model's default"


def test_a_ladder_from_a_checkpoint_steps_aside_for_a_requested_length():
    """A marker is a defaulted answer; a request asking its own question is newer."""
    marked = {**DEFAULTS, "sigmas": GRID}
    assert (MeshSpec(steps=7).resolve(marked).sigmas,
            MeshSpec(steps=7).resolve(marked).steps) == (None, 7)
    assert MeshSpec().resolve(marked).sigmas == (*GRID, 0.0)


def test_an_empty_ladder_switches_an_inherited_one_off():
    resolved = MeshSpec(sigmas=[]).resolve({**DEFAULTS, "sigmas": GRID})
    assert (resolved.sigmas, resolved.steps) == (None, DEFAULTS["steps"])


def test_a_ladder_that_is_not_one_is_refused_by_what_makes_it_one():
    with pytest.raises(ValueError, match="strictly decreasing"):
        resolve(sigmas=[0.2, 0.9])


def test_a_seed_of_minus_one_asks_for_a_fresh_one():
    seeds = {resolve(seed=-1).seed for _ in range(12)}
    assert len(seeds) > 1
    assert all(0 <= seed < 2**32 for seed in seeds)


def test_an_explicit_seed_survives():
    assert resolve(seed=0).seed == 0


def test_the_container_is_one_of_the_two_writers():
    assert resolve(output_format="obj").output_format == "obj"
    with pytest.raises(Exception, match="Input should be"):
        MeshSpec(output_format="ply")
    with pytest.raises(ValueError, match="output_format must be one of"):
        MeshSpec().resolve({**DEFAULTS, "output_format": "ply"})


def test_a_models_own_figure_out_of_its_edges_is_refused_by_name():
    """What arrives on the wire is typed by pydantic; what the model answers with comes to us
    raw, and is refused by the declaration that owns the edge."""
    for pref, name in PREF_TO_KNOB.items():
        low, high = edges(name)
        with pytest.raises(ValueError, match=f"{name} must be in"):
            MeshSpec().resolve({**DEFAULTS, pref: high * 1000 if low >= 0 else -high * 1000},
                               VolumeOptions)


def test_a_models_own_guidance_is_refused_by_what_no_solver_can_walk():
    for bad in (-1.0, math.nan):
        with pytest.raises(ValueError, match="guidance_scale"):
            MeshSpec().resolve({**DEFAULTS, "guidance_scale": bad}, VolumeOptions)


def test_a_value_that_is_not_a_number_is_refused_as_one():
    """A preference that arrived as text is a bug in the model, and the answer should name
    it rather than raise whatever the comparison happens to raise."""
    with pytest.raises(ValueError, match="bounds is not a number"):
        MeshSpec().resolve({**DEFAULTS, "bounds": "1.0"}, VolumeOptions)


def test_the_seed_is_inside_torchs_range():
    with pytest.raises(Exception, match="torch.Generator"):
        MeshSpec(seed=2**64)


def test_the_echo_leaves_the_picture_out():
    public = resolve(image=b"png").public()
    assert "image" not in public
    assert public["mode"] == "i2d"
    assert set(public) <= {"mode", "from_shape", "latents", "steps", "sigmas",
                           "flow_shift", "guidance_scale", "sampler", "seed",
                           "attention",
                           "output_format", "octree_resolution", "bounds", "mc_level",
                           "scale", "lora_specs", "finish"}
    assert public["sigmas"] is None, "the ladder is part of what the run answers to"
    # The options travel back as the run resolved them, which is how a pane tells a name that
    # arrived from one that its browser dropped on the floor.
    assert public["finish"] == FINISH_DEFAULTS


def test_a_request_names_no_loras_unless_asked():
    assert resolve().lora_specs == {}


def test_the_steps_offered_for_a_shape_are_ones_a_request_may_ask_for():
    """That the figure is the model's own is `/health`'s test to make; what the ladder must
    never do is offer a step a request would then be refused for."""
    prefs = {"num_latents": 3072, "octree_resolution": 256, "bounds": 1.0,
             "mc_level": 1 / 256, "scale": 400}
    for name in option_names(VolumeOptions):
        low, high = edges(name)
        for step in figures(VolumeOptions, prefs)[name]["steps"]:
            assert low <= step["value"] <= high, (name, step)
            assert getattr(resolve(**{name: step["value"]}).options, name) == step["value"]


def test_a_step_a_request_would_be_refused_for_goes_with_its_word():
    assert figures(VolumeOptions, {"octree_resolution": 700})[
        "octree_resolution"]["steps"] == [{"value": 175, "name": "draft"},
                                          {"value": 350, "name": "coarse"},
                                          {"value": 700, "name": "standard"}]
    assert figures(VolumeOptions, {"num_latents": 4096})["latents"]["steps"] == [
        {"value": 2048, "name": "lean"}, {"value": 4096, "name": "standard"},
        {"value": 8192, "name": "detailed"}]


def test_only_an_option_with_a_figure_and_words_to_offer_is_offered():
    """Nothing to offer and no menu are one answer; a field nobody offers is still a field."""
    assert list(figures(VolumeOptions, {"num_latents": 4096})) == ["scale", "latents"]

    @dataclass(frozen=True)
    class Flat(ShapeOptions):
        rings: Optional[int] = option(None, label="Rings", ge=1, le=8)

    assert list(figures(Flat, {"rings": 4, "scale": 1.0})) == ["scale"]
    assert options_for(MeshSpec(rings=6), Flat, {"rings": 4, "scale": 1.0}).rings == 6


def test_a_number_for_a_knob_this_model_lacks_is_said_to_be_left_out(caplog):
    """A request aimed at another model keeps working; it just says which names it dropped,
    since the CLI and the pane offer one architecture's numbers."""
    with caplog.at_level(logging.DEBUG, logger="thenoise.mesh.options"):
        resolved = resolve(pixal_voxels=64)

    assert resolved.options.octree_resolution == DEFAULTS["octree_resolution"]
    assert "pixal_voxels" in caplog.text


def test_an_option_is_declared_once_on_the_request():
    """A restated name takes its edges from whichever pydantic saw it last."""
    declared = set(option_names(VolumeOptions)) | set(option_names(MeshFinishOptions))
    for base in MeshSpec.__mro__[1:]:
        restated = declared & set(getattr(base, "__annotations__", ()))
        assert not restated, f"{base.__name__} restates {sorted(restated)}"
    for name in option_names(VolumeOptions):
        assert name in MeshSpec.model_fields, (
            f"{name} is only an extra name, so the wire never types it")


def test_the_numbers_no_shape_can_use_are_refused_by_name():
    """Named, and read from the declaration rather than a copy of its edges."""
    for name in option_names(VolumeOptions):
        low, high = edges(name)
        for bad in (high + 1, low - 1):
            with pytest.raises(ValueError, match=name):
                resolve(**{name: bad})


# ----------------------------------------------------------------- the shift

def test_a_shift_is_the_models_own_unless_the_request_asks():
    assert resolve().flow_shift is None
    assert resolve(flow_shift=2.5).flow_shift == 2.5
    declared = {**DEFAULTS, "flow_shift": 4.0}
    assert MeshSpec().resolve(declared).flow_shift == 4.0
    assert MeshSpec(flow_shift=2.5).resolve(declared).flow_shift == 2.5


def test_a_shift_beside_a_ladder_is_refused_as_two_answers():
    """One question about the ladder, however the request phrases it."""
    with pytest.raises(ValueError, match="two answers to what ladder to walk"):
        resolve(sigmas=GRID, flow_shift=2.0)
    # A model that answers with a shift still takes a grid: its own number describes
    # the ladder the grid replaces.
    assert MeshSpec(sigmas=GRID).resolve({**DEFAULTS, "flow_shift": 4.0}).sigmas == (
        *GRID, 0.0)


def test_the_shift_is_echoed_with_the_ladder_it_did_not_use():
    public = MeshSpec(sigmas=GRID).resolve({**DEFAULTS, "flow_shift": 4.0}).public()
    assert (public["sigmas"], public["flow_shift"], public["steps"]) == (
        [*GRID, 0.0], 4.0, len(GRID))

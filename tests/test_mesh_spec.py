"""How a shape request resolves: which numbers the loaded model answers with, and what
the run echoes back."""

import dataclasses
import math

import pytest

from thenoise.mesh.finish.options import (DEFAULTS as FINISH_DEFAULTS,
                                MeshFinishOptions)
from thenoise.mesh.options import ShapeOptions
from thenoise.mesh.spec import OUTPUT_FORMATS, MeshSpec, ResolvedMesh, mode_of
from thenoise.mesh.write import write_mesh
from thenoise.models.hunyuan3d21 import Hunyuan3D21ShapeModel
from thenoise.utils.optimizations import DEFAULT_OPTIMIZATIONS

DEFAULTS = Hunyuan3D21ShapeModel.DEFAULT_PREFS
GRID = [1.0, 0.6, 0.2]


def shape(**markers):
    """The shipped shape adapter with no weight behind it: resolution reads declarations."""
    model = object.__new__(Hunyuan3D21ShapeModel)
    model.dit = object()
    model.checkpoint_prefs = markers
    return model


def resolve(**asked):
    return shape().resolve_mesh(MeshSpec(**{"image": b"png", **asked}))


def from_marker(markers, **asked):
    return shape(**markers).resolve_mesh(MeshSpec(**{"image": b"png", **asked}))


def test_the_mode_is_how_many_pictures_a_request_carries():
    """One field, three answers, and the pictures arrive in the order they were sent."""
    assert mode_of(()) == "t2d"
    assert mode_of((b"png",)) == "i2d"
    asked = MeshSpec(image=[b"front", b"left", b"back"])
    assert (asked.mode, asked.images) == ("mv2d", (b"front", b"left", b"back"))
    assert resolve(image=b"png").mode == "i2d"


def test_the_models_own_numbers_answer_what_the_request_left_out():
    resolved = resolve()
    assert (resolved.steps, resolved.guidance_scale, resolved.sampler) == (
        DEFAULTS["steps"], DEFAULTS["guidance_scale"], DEFAULTS["sampler"])
    assert resolved.optimizations == DEFAULT_OPTIMIZATIONS
    assert resolved.output_format == DEFAULTS["output_format"]
    assert resolved.fields == {one: DEFAULTS[one] for one in Hunyuan3D21ShapeModel.MESH_FIELDS}


def test_the_request_values_win_over_the_model():
    resolved = resolve(steps=4, guidance_scale=1.0, sampler="unipc", latents=1024,
                       octree_resolution=96, bounds=1.5, mc_level=0.02, seed=7, scale=2.0)
    assert (resolved.steps, resolved.guidance_scale, resolved.sampler) == (
        4, 1.0, "unipc")
    assert (resolved.fields["latents"], resolved.fields["octree_resolution"],
            resolved.fields["bounds"], resolved.fields["mc_level"],
            resolved.fields["scale"]) == (1024, 96, 1.5, 0.02, 2.0)
    assert resolved.seed == 7

# ------------------------------------------------------------------ the ladder

def test_a_ladder_answers_how_long_the_run_is():
    resolved = resolve(sigmas=GRID)
    assert resolved.sigmas == (*GRID, 0.0)
    assert resolved.steps == len(GRID), "one step per interval, not the model's default"


def test_a_ladder_from_a_checkpoint_steps_aside_for_a_requested_length():
    """A marker is a defaulted answer; a request asking its own question is newer."""
    marked = from_marker({"sigmas": GRID}, steps=7)
    assert (marked.sigmas, marked.steps) == (None, 7)
    assert from_marker({"sigmas": GRID}).sigmas == (*GRID, 0.0)


def test_an_empty_ladder_switches_an_inherited_one_off():
    resolved = shape(**{"sigmas": GRID}).resolve_mesh(MeshSpec(image=b"png", sigmas=[]))
    assert (resolved.sigmas, resolved.steps) == (None, DEFAULTS["steps"])


def test_a_seed_of_minus_one_asks_for_a_fresh_one():
    seeds = {resolve(seed=-1).seed for _ in range(12)}
    assert len(seeds) > 1
    assert all(0 <= seed < 2**32 for seed in seeds)


def test_an_explicit_seed_survives():
    assert resolve(seed=0).seed == 0


# ---------------------------------------------------------------- the container

@pytest.mark.parametrize("fmt", OUTPUT_FORMATS)
def test_every_promised_container_is_written(tmp_path, fmt):
    """The request model and the writers are two lists: a format on one and not the other is
    a refusal after the shape was cut, or a file with the wrong bytes in it."""
    from test_mesh_write import triangle

    out = tmp_path / f"shape.{fmt}"
    write_mesh(triangle(), out, fmt)
    assert out.stat().st_size > 0


# ------------------------------------------------------------------ the numbers

@pytest.mark.parametrize("key, value", [
    ("output_format", "ply"), ("guidance_scale", math.nan), ("steps", 0),
    ("octree_resolution", 2), ("bounds", 0.0),
])
def test_a_number_from_a_marker_is_checked_as_hard_as_one_from_the_wire(key, value):
    """A checkpoint marker or a recipe answers with a number nobody typed, and it arrives
    past the request model: the edges are still the declaration's."""
    with pytest.raises(ValueError, match=key):
        from_marker({key: value})


# ----------------------------------------------------------------- the shift

def test_a_shift_is_the_models_own_unless_the_request_asks():
    assert resolve().flow_shift is None
    assert resolve(flow_shift=2.5).flow_shift == 2.5
    assert from_marker({"flow_shift": 4.0}).flow_shift == 4.0
    assert from_marker({"flow_shift": 4.0}, flow_shift=2.5).flow_shift == 2.5


def test_a_shift_beside_a_ladder_is_refused_as_two_answers():
    """One question about the ladder, however the request phrases it."""
    with pytest.raises(ValueError, match="two answers to what ladder to walk"):
        resolve(sigmas=GRID, flow_shift=2.0)
    # A model that answers with a shift still takes a grid: its own number describes
    # the ladder the grid replaces.
    assert from_marker({"flow_shift": 4.0}, sigmas=GRID).sigmas == (*GRID, 0.0)


def test_the_shift_is_echoed_with_the_ladder_it_did_not_use():
    public = from_marker({"flow_shift": 4.0}, sigmas=GRID).public()
    assert (public["sigmas"], public["flow_shift"], public["steps"]) == (
        [*GRID, 0.0], 4.0, len(GRID))


# ------------------------------------------------------------------- the echo

def test_the_echo_leaves_the_picture_out():
    public = resolve(image=b"png").public()
    assert "image" not in public
    assert public["mode"] == "i2d"
    assert set(public) <= {"mode", "steps", "sigmas", "flow_shift", "guidance_scale",
                           "sampler", "seed", "optimizations", "output_format",
                           "lora_specs",
                           "finish", "scale", "latents", "octree_resolution", "bounds",
                           "mc_level"}
    assert public["sigmas"] is None, "the ladder is part of what the run answers to"
    # The fields travel back as the run resolved them, which is how a pane tells a number
    # that arrived for a model which does not accept it that nobody answered for it.
    assert public["finish"] == FINISH_DEFAULTS


def test_a_request_names_no_loras_unless_asked():
    assert resolve().lora_specs == {}


def test_a_lora_is_echoed_under_the_role_that_can_wear_it():
    assert resolve(lora_specs=["x.safetensors"]).lora_specs == {"dit": ["x.safetensors"]}


def test_no_shape_field_is_named_like_a_run_record_key():
    """`public()` lays the resolved fields down between its own names, so a field the medium
    named `steps` or `seed` would answer for the solver in every run record and job echo."""
    record = ResolvedMesh(images=(b"png",), steps=3, sigmas=None, flow_shift=None,
                          guidance_scale=5.0, sampler="euler", optimizations=(), seed=7,
                          output_format="glb", fields={}, lora_specs={},
                          finish=MeshFinishOptions()).public()
    declared = [one.name for one in dataclasses.fields(ShapeOptions)]
    assert not set(declared) & set(record), sorted(set(declared) & set(record))

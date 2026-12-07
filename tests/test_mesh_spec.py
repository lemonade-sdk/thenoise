import math

import pytest

from thenoise.mesh.finish.options import DEFAULTS as FINISH_DEFAULTS, MeshFinishOptions
from thenoise.mesh.options import DEFAULT_MESH_SCALE, VolumeOptions, figures
from thenoise.mesh.spec import OUTPUT_FORMATS, MeshSpec, mode_of
from thenoise.models.hunyuan3d21 import Hunyuan3D21ShapeModel
from thenoise.utils.attention import DEFAULT_ATTENTION
from thenoise.utils.options import option_meta, option_names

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
    "scale": DEFAULT_MESH_SCALE,
}

PREF_TO_KNOB = {option_meta(VolumeOptions, name).get("pref") or name: name
                for name in option_names(VolumeOptions)}


def edges(knob):
    meta = option_meta(VolumeOptions, knob)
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
        seen = resolved.knobs[name] if name in resolved.knobs else getattr(resolved, name)
        assert seen == value, own


def test_the_request_values_win_over_the_defaults():
    resolved = resolve(latents=1024, steps=4, guidance_scale=1.0, sampler="dpm++_3m_sde",
                       octree_resolution=96, bounds=1.5, mc_level=0.02, seed=7)
    assert resolved.knobs["latents"] == 1024
    assert resolved.steps == 4
    assert resolved.knobs["octree_resolution"] == 96
    assert resolved.knobs["bounds"] == 1.5
    assert resolved.knobs["mc_level"] == 0.02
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


def test_the_latent_field_is_the_token_count_not_the_image_size():
    assert resolve(latents=8192).knobs["latents"] == 8192
    with pytest.raises(Exception, match="greater than"):
        MeshSpec(latents=0)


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


def test_the_volume_must_be_fine_enough_to_have_a_surface_in():
    with pytest.raises(ValueError, match="octree_resolution"):
        MeshSpec().resolve({**DEFAULTS, "octree_resolution": 4})


def test_the_numbers_have_to_be_numbers_the_solvers_can_use():
    for field, value in [("guidance_scale", -1.0), ("guidance_scale", math.nan),
                         ("bounds", 0.0), ("mc_level", math.inf)]:
        with pytest.raises(ValueError, match=field):
            MeshSpec(**{field: value}).resolve(DEFAULTS)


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
    # The knobs travel back as the run resolved them, which is how a pane tells a knob that
    # arrived from one that its browser dropped on the floor.
    assert public["finish"] == FINISH_DEFAULTS


def test_a_request_names_no_loras_unless_asked():
    assert resolve().lora_specs == {}


def test_every_promised_container_resolves_and_is_written():
    from thenoise.mesh.write import write_mesh
    from test_mesh_write import triangle

    for fmt in OUTPUT_FORMATS:
        assert resolve(output_format=fmt).output_format == fmt
    with pytest.raises(ValueError, match="no mesh writer for"):
        write_mesh(triangle(), "/tmp/nope.ply", "ply")


@pytest.mark.parametrize("prefs", [
    Hunyuan3D21ShapeModel.DEFAULT_PREFS,
    {"num_latents": 3072, "octree_resolution": 256, "bounds": 1.0, "mc_level": 1 / 256,
     "scale": 400},
])
def test_the_server_answers_with_its_numbers_and_their_edges(prefs):
    offered = figures(VolumeOptions, prefs)
    for knob in option_names(VolumeOptions):
        own = prefs.get(option_meta(VolumeOptions, knob).get("pref") or knob)
        if own is None:
            assert knob not in offered, knob
            continue
        low, high = edges(knob)
        assert offered[knob] == {"figure": own, "low": low, "high": high}, knob


def test_a_knob_the_model_has_no_figure_for_is_not_offered():
    assert list(figures(VolumeOptions, {"num_latents": 4096})) == ["latents"]
    assert figures(VolumeOptions, {}) == {}


def test_the_figures_a_pane_scales_by_are_ones_a_request_can_ask_for():
    for knob, own in figures(VolumeOptions,
                             Hunyuan3D21ShapeModel.DEFAULT_PREFS).items():
        assert resolve(**{knob: own["figure"]}).knobs[knob] == own["figure"], knob


def test_a_knob_is_declared_once_on_the_request():
    """A name restated by the hand-written body takes its edges from whichever pydantic
    saw it last."""
    declared = set(option_names(VolumeOptions)) | set(option_names(MeshFinishOptions))
    for base in MeshSpec.__mro__[1:]:
        restated = declared & set(getattr(base, "__annotations__", ()))
        assert not restated, f"{base.__name__} restates {sorted(restated)}"
    for knob in option_names(VolumeOptions):
        assert knob in MeshSpec.model_fields, (
            f"{knob} is only an extra name, so the wire never types it")


def test_the_numbers_no_shape_can_use_are_refused_by_name():
    """Named, and read from the declaration rather than a copy of its edges."""
    for knob in option_names(VolumeOptions):
        low, high = edges(knob)
        for bad in (high + 1, low - 1):
            with pytest.raises(ValueError, match=knob):
                resolve(**{knob: bad})


def test_a_refusal_names_the_edge_it_was_checked_against():
    for knob in option_names(VolumeOptions):
        low, high = edges(knob)
        with pytest.raises(ValueError) as refused:
            resolve(**{knob: high * 1000 if low >= 0 else -high * 1000})
        said = str(refused.value)
        assert any(one in said for one in (f"{high:g}", f"{low:g}")), (knob, said)


def test_an_unscaled_shape_spans_the_volume_it_was_sampled_from():
    assert resolve().knobs["scale"] == DEFAULT_MESH_SCALE


def test_units_are_nobody_s_business_until_someone_asks():
    assert resolve(scale=100.0).knobs["scale"] == 100.0
    assert MeshSpec().resolve({**DEFAULTS, "scale": 0.001},
                              VolumeOptions).knobs["scale"] == 0.001


def test_a_scale_that_is_not_a_positive_number_refuses_the_request():
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError):
            MeshSpec(scale=bad)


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


def test_a_shift_a_shape_cannot_walk_is_refused_by_what_makes_it_one():
    with pytest.raises(Exception, match="greater than"):
        MeshSpec(flow_shift=0)
    with pytest.raises(Exception, match="finite"):
        MeshSpec(flow_shift=float("nan"))


def test_the_shift_is_echoed_with_the_ladder_it_did_not_use():
    public = MeshSpec(sigmas=GRID).resolve({**DEFAULTS, "flow_shift": 4.0}).public()
    assert (public["sigmas"], public["flow_shift"], public["steps"]) == (
        [*GRID, 0.0], 4.0, len(GRID))

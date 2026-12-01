import math

import pytest

from thenoise.mesh.finish.options import DEFAULTS as FINISH_DEFAULTS
from thenoise.mesh.knobs import DEFAULT_MESH_SCALE, SHARED, edges, pane_menu
from thenoise.mesh.spec import OUTPUT_FORMATS, MeshSpec, mode_of
from thenoise.models.hunyuan3d21 import Hunyuan3D21ShapeModel
from thenoise.models.pixal3d import Pixal3DModel
from thenoise.utils.attention import DEFAULT_ATTENTION

#: Resolved against a real model's own declaration, since that is what a run is checked
#: against. Both mesh models are named here for the same reason: which of them varies what
#: is their business, not the medium's.
KNOBS = Hunyuan3D21ShapeModel.MESH_KNOBS

DEFAULTS = Hunyuan3D21ShapeModel.DEFAULT_PREFS | {"attention": DEFAULT_ATTENTION}


def resolve(**overrides):
    return MeshSpec(**overrides).resolve(DEFAULTS, KNOBS)


def test_single_image_is_i2d():
    assert resolve(image=b"png").mode == "i2d"
    assert resolve(image=b"png").images == (b"png",)


def test_several_images_are_mv2d():
    resolved = resolve(image=[b"front", b"left", b"back"])
    assert resolved.mode == "mv2d"
    assert resolved.images == (b"front", b"left", b"back")


def test_defaults_are_filled_from_the_model():
    resolved = resolve()
    assert (resolved.steps, resolved.guidance_scale, resolved.sampler) == (30, 5.0, "euler")
    assert resolved.output_format == "glb"
    assert resolved.attention == DEFAULT_ATTENTION


def test_request_overrides_win():
    resolved = resolve(steps=4, guidance_scale=1.0, sampler="dpm++_3m_sde", seed=7,
                       octree_resolution=96, bounds=1.5, mc_level=0.02, latents=1024)
    assert resolved.knobs["octree_resolution"] == 96
    assert resolved.knobs["bounds"] == 1.5
    assert resolved.steps == 4 and resolved.guidance_scale == 1.0
    assert resolved.sampler == "dpm++_3m_sde"
    assert resolved.seed == 7


def test_request_still_refuses_nonsense():
    with pytest.raises(Exception):
        MeshSpec(steps=0)
    with pytest.raises(Exception):
        MeshSpec(guidance_scale=-1)
    # A knob's own bounds are the model's business, so they are checked at resolve time.
    with pytest.raises(ValueError, match="between"):
        resolve(latents=0)


def test_negative_seed_is_random_but_lora_specs_are_not():
    seeds = {resolve(seed=-1).seed for _ in range(12)}
    assert len(seeds) > 1
    assert all(one >= 0 for one in seeds)
    assert resolve(seed=0).seed == 0


@pytest.mark.parametrize("bad", ["", "   ", "ply"])
def test_output_format_must_be_a_mesh_format(bad):
    with pytest.raises(ValueError, match="output_format"):
        MeshSpec().resolve({**DEFAULTS, "output_format": bad}, KNOBS)


def test_output_format_is_constrained_at_request_time():
    for value in OUTPUT_FORMATS:
        assert resolve(output_format=value).output_format == value


def test_public_exposes_the_resolved_request():
    public = resolve(image=b"png").public()
    assert public["mode"] == "i2d"
    assert public["steps"] == 30
    assert public["seed"] >= 0
    assert set(public) <= {"mode", "steps", "guidance_scale", "sampler", "attention",
                           "seed", "output_format", "lora_specs", "finish",
                           *KNOBS}


def test_public_carries_the_finish_as_a_object():
    assert resolve(image=b"png").public()["finish"] == FINISH_DEFAULTS


def test_defaults_carry_no_finish_knob_and_resolve_leaves_it_alone():
    # The finish is the mesh medium's, so a model's defaults table has nothing to say about
    # it; only a request moves it.
    resolved = resolve(triangles=5000)
    assert resolved.finish.triangles == 5000
    for name, value in FINISH_DEFAULTS.items():
        if name != "triangles":
            assert getattr(resolved.finish, name) == value


def test_model_defaults_fill_the_finish():
    resolved = MeshSpec().resolve({**DEFAULTS, "triangles": 20_000}, KNOBS)
    assert resolved.finish.triangles == 20_000


def test_lora_specs_default_empty_and_are_echoed():
    assert resolve().lora_specs == {}
    assert resolve(lora_specs={"transformer": ["style.safetensors"]}).lora_specs == {
        "transformer": ["style.safetensors"]
    }


# The pane's rung menu.


def test_ladder_is_scaled_by_the_models_own_figure():
    # Hunyuan's own numbers, read from its declaration rather than repeated here: 384 voxels,
    # 4096 latents, a ±1.01 box and a level offset of nothing.
    prefs = Hunyuan3D21ShapeModel.DEFAULT_PREFS
    menus = pane_menu(KNOBS, prefs)["menus"]
    ladder = {one["name"]: one["value"] for one in menus["octree_resolution"]}
    assert ladder == {"draft": 96, "coarse": 192, "standard": 384, "ultra": 768}
    assert menus["latents"][-1]["value"] == 8192
    assert menus["bounds"][-1]["value"] == 1.515


def test_a_ladder_step_that_would_be_refused_is_left_out():
    # Its widest box would run to 30.3, a request far past its own ceiling.
    menus = pane_menu(KNOBS, {**DEFAULTS, "bounds": 25.0})["menus"]
    offered = [one["value"] for one in menus["bounds"]]
    assert 30.0 not in offered
    assert all(edges(KNOBS, "bounds")[0] <= one <= edges(KNOBS, "bounds")[1]
               for one in offered)


def test_the_surface_block_names_the_models_own_fields():
    surface = pane_menu(KNOBS, Hunyuan3D21ShapeModel.DEFAULT_PREFS)["blocks"]["surface"]
    assert [one["name"] for one in surface] == ["octree_resolution", "bounds", "mc_level"]
    assert surface[0]["label"] == KNOBS["octree_resolution"].label
    assert surface[0]["default"] == Hunyuan3D21ShapeModel.DEFAULT_PREFS["octree_resolution"]


def test_a_model_without_the_surface_fields_gets_no_block():
    # Pixal3D fixes its grids: a pane must not offer the voxel count of an octree it never
    # samples, nor a box or an offset read off another model's codec.
    assert pane_menu(Pixal3DModel.MESH_KNOBS, Pixal3DModel.DEFAULT_PREFS)["blocks"] == {}


def test_the_scale_offered_is_the_ones_the_model_runs_at():
    # A rung is a ratio of the model's own figure, so a model that ships a fifth of the mesh
    # is offered a fifth of the rungs, not 1.0 because that is what the other model uses.
    menus = pane_menu(KNOBS, {**DEFAULTS, "scale": 0.2})["menus"]
    assert [one["value"] for one in menus["scale"]] == [0.1, 0.2, 0.4, 0.8]


def test_a_knob_the_model_has_no_figure_for_is_offered_nowhere():
    assert pane_menu(KNOBS, {"num_latents": 4096})["menus"] == {
        "latents": pane_menu(KNOBS, DEFAULTS)["menus"]["latents"]}
    assert pane_menu(SHARED, {}) == {"menus": {}, "blocks": {}}


def test_every_ladder_step_is_legal_and_reaches_the_run():
    for name, steps in pane_menu(KNOBS, DEFAULTS)["menus"].items():
        for step in steps:
            assert resolve(**{name: step["value"]}).knobs[name] == step["value"], step


def test_every_ladder_step_is_a_number_the_run_accepts():
    for name in pane_menu(KNOBS, DEFAULTS)["menus"]:
        low, high, _ = edges(KNOBS, name)
        for bad in (low - 1e-6, high + 1e-6):
            if bad != low - 1e-6 and bad != high + 1e-6:
                continue
            with pytest.raises(ValueError, match=f"{name} must be between"):
                resolve(**{name: bad})


def test_a_value_past_the_edges_names_the_reason():
    for name in KNOBS:
        low, high, why = edges(KNOBS, name)
        with pytest.raises(ValueError, match=f"{name} must be between"):
            resolve(**{name: high * 1000 if low >= 0 else -high * 1000})


# The export scale, which is the knob every shape model has.


def test_unscaled_mesh_keeps_the_volume_it_was_sampled_from():
    assert resolve().knobs["scale"] == DEFAULT_MESH_SCALE


def test_scale_rescales_the_written_file():
    assert resolve(scale=100.0).knobs["scale"] == 100.0
    assert MeshSpec().resolve({**DEFAULTS, "scale": 0.001},
                              KNOBS).knobs["scale"] == 0.001


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf")])
def test_scale_must_be_positive_and_finite(bad):
    with pytest.raises(ValueError, match="scale must be between"):
        resolve(scale=bad)


def test_a_knob_this_model_does_not_vary_is_ignored():
    # Pixal3D fixes the volume it samples into, so a client that still holds another model's
    # surface gets the shape it asked for with that part left alone, rather than a failure.
    resolved = MeshSpec(image=b"png", octree_resolution=512).resolve(
        Pixal3DModel.DEFAULT_PREFS, Pixal3DModel.MESH_KNOBS)
    assert "octree_resolution" not in resolved.knobs
    assert "octree_resolution" not in resolved.public()


def test_a_name_no_model_declares_is_ignored_too():
    assert resolve(nope=1).knobs == resolve().knobs


def test_the_medium_declares_only_the_scale():
    assert set(SHARED) == {"scale"}


# The one case the request-side check cannot make: a run must not condition on a picture
# the loaded model's conditioner would silently crop.

def test_resolved_run_is_the_finite_thing_the_pipeline_sees():
    FIXED = {"attention": "auto", "output_format": "glb", "steps": 1,
             "guidance_scale": 0.0, "sampler": "euler", "octree_resolution": 64,
             "bounds": 1.0, "mc_level": 0.0, "num_latents": 128}
    resolved = MeshSpec(image=b"png").resolve(FIXED, KNOBS)
    assert (resolved.knobs["octree_resolution"], resolved.knobs["bounds"],
            resolved.knobs["mc_level"], resolved.knobs["latents"]) == (64, 1.0, 0.0, 128)
    assert resolved.steps == 1 and resolved.images == (b"png",)
    assert resolved.seed >= 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_a_guidance_that_is_not_a_number_is_refused_where_it_arrives(bad):
    with pytest.raises(Exception):
        MeshSpec(guidance_scale=bad)          # the request's own field check
    with pytest.raises(ValueError, match="guidance_scale"):
        MeshSpec().resolve({**DEFAULTS, "guidance_scale": bad}, KNOBS)   # a model's default


def test_resolve_refuses_a_steps_of_zero_from_a_models_defaults():
    with pytest.raises(ValueError, match="steps"):
        MeshSpec().resolve({**DEFAULTS, "steps": 0}, KNOBS)


def test_mode_of_answers_the_three_modes_from_a_count():
    assert mode_of(()) == "t2d"
    assert mode_of((b"one",)) == "i2d"
    assert mode_of((b"one", b"two")) == "mv2d"


def test_a_rung_ladder_never_repeats_a_value():
    for name, steps in pane_menu(KNOBS, DEFAULTS)["menus"].items():
        values = [one["value"] for one in steps]
        assert len(set(values)) == len(values), name
        assert all(math.isfinite(value) for value in values), name

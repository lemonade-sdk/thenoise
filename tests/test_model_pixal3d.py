from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from thenoise.dit.pixal3d.guidance import STAGE_GUIDANCE
from thenoise.dit.pixal3d.keys import Pixal3DStageParams
from thenoise.dit.pixal3d.slat import SHAPE_MEAN
from thenoise.dit.pixal3d.cascade import (CASCADE_STEPS, PASS_LADDER, REFINED_GRID,
                                          SHAPE_GRID as SHAPE_LATENT, STAGE_STEPS,
                                          STRUCTURE_GRID, UPSAMPLE_ROUNDS,
                                          VOXELS_PER_LATENT, lattice_pass,
                                          scaled_steps, shape_pass, structure_pass)
from thenoise.dit.pixal3d.keys import STAGE_PREFIXES
from thenoise.mesh.knobs import DEFAULT_MESH_SCALE, pane_menu
from thenoise.mesh.spec import MeshSpec
import thenoise.models.pixal3d as pixal3d_module
from thenoise.models.base import Conditioning
from thenoise.utils.sol_attention import SolAttention
from thenoise.models.pixal3d import (
    MODEL_SHIFT,
    PASSES,
    REFERENCE_SIDE,
    STRUCTURE_SHIFT,
    TIMESTEP_SCALE,
    Pixal3DModel,
    View,
    _Running,
    framed,
    grid_positions,
    normal_ladder,
    pixels_of,
    simple_ladder,
    tokens_of,
)
from thenoise.vae.trellis2 import SlatDecoder, StructureDecoder


#: The workflow's ``normal`` ladders, read off the reference, for the two guided passes.
REFERENCE_LADDERS = {
    STRUCTURE_SHIFT: (12, [1.0, 0.9805, 0.9577, 0.9307, 0.8982, 0.8583, 0.8082, 0.7434,
                           0.6563, 0.5331, 0.3454, 0.0244]),
    MODEL_SHIFT: (20, [1.0, 0.9819, 0.9624, 0.9414, 0.9186, 0.8940, 0.8672, 0.8378, 0.8057,
                       0.7702, 0.7310, 0.6872, 0.6382, 0.5829, 0.5201, 0.4479, 0.3643,
                       0.2663, 0.1498, 0.0089]),
}


#: The refine pass runs on a ``simple`` ladder, which spaces the model's sigma table instead
#: of its timesteps: the same twelve steps land elsewhere on the curve.
REFERENCE_SIMPLE = [1.0, 0.9707, 0.9378, 0.9, 0.8573, 0.8081, 0.75, 0.6821, 0.6007, 0.5,
                    0.3756, 0.2158]


def test_the_ladder_spaces_timesteps_rather_than_sigmas():
    for shift, (steps, sigmas) in REFERENCE_LADDERS.items():
        ladder = normal_ladder(steps, shift)

        assert len(ladder) == steps + 1
        assert ladder[-1] == 0.0
        assert ladder[:-1] == pytest.approx(sigmas, abs=1e-4)


def test_the_refine_pass_samples_the_sigma_table_rather_than_the_timesteps():
    assert simple_ladder(len(REFERENCE_SIMPLE), MODEL_SHIFT) == pytest.approx(
        REFERENCE_SIMPLE + [0.0], abs=1e-4)


def test_every_pass_is_scheduled_on_the_ladder_it_is_named_for():
    model = cascade_model()

    refine = [float(one.t) for one in model._schedule(len(REFERENCE_SIMPLE), MODEL_SHIFT,
                                                      PASS_LADDER["shape"])]

    assert refine == pytest.approx(REFERENCE_SIMPLE, abs=1e-4)


def test_only_the_structure_pass_leaves_the_ladder_the_file_describes():
    """The workflow wraps the structure sampler alone in a shift."""
    assert Pixal3DModel.shift(structure_pass(torch.zeros(1, 8, 2, 2, 2), 4)) == STRUCTURE_SHIFT
    for stage in ("shape512", "shape", "texture"):
        one = lattice_pass(stage, torch.tensor([[0, 1, 2, 3]], dtype=torch.int32), 8, 4, 32)
        assert Pixal3DModel.shift(one) == MODEL_SHIFT


def object_picture(footprint=((6, 4), (14, 20))):
    """A red quad on a transparent field, off-centre so a crop that ignores the mask shows it."""
    picture = Image.new("RGBA", (32, 24), (0, 0, 0, 0))
    (left, top), (right, bottom) = footprint
    for x in range(left, right):
        for y in range(top, bottom):
            picture.putpixel((x, y), (200, 20, 20, 255))
    return picture


def test_the_cascade_passes_are_stages_the_file_carries():
    assert list(PASSES) == [one for one in STAGE_PREFIXES if one in PASSES]
    assert set(STAGE_STEPS) == set(STAGE_PREFIXES)


def test_what_the_pipeline_is_told_matches_the_workflows_total():
    assert Pixal3DModel.DEFAULT_PREFS["steps"] == CASCADE_STEPS
    assert Pixal3DModel.MEDIUM == "mesh"
    assert Pixal3DModel.CAPABILITIES["mesh"] == {"i2d": True, "t2d": False}


def test_only_the_lattice_the_refine_pass_reaches_is_a_knob():
    pane = pane_menu(Pixal3DModel.MESH_KNOBS, Pixal3DModel.DEFAULT_PREFS)

    assert set(pane["menus"]) == {"scale", "detail"}
    # The rung words are the mesh lattices themselves, and the one way out is called off.
    assert [one["name"] for one in pane["menus"]["detail"]] == ["off", "512", "1024", "1536"]
    assert [one["value"] for one in pane["menus"]["detail"]] == [0, 512, 1024, 1536]
    assert pane["blocks"] == {"surface": [{"name": "detail", "label": "Surface detail",
                                           "default": 0}]}


def test_the_refine_pass_ships_off():
    """A minute and a half for a lattice most pictures do not need: the request asks."""
    assert Pixal3DModel.DEFAULT_PREFS["detail"] == 0


def test_a_detail_lattice_reaches_the_refine_pass_as_latent_rows():
    model = cascade_model()

    craft = run_cascade(model, spec=request(detail=512))

    assert craft.shape.resolution == 512 // VOXELS_PER_LATENT


def test_a_plain_request_never_refines():
    model = cascade_model()

    craft = run_cascade(model)

    assert "shape" not in [one[0] for one in model.calls]
    assert craft.shape.resolution == craft.texture.resolution == SHAPE_LATENT


def test_a_run_can_decline_the_refine_pass():
    model = cascade_model()

    craft = run_cascade(model, spec=request(detail=0))

    assert model.conditioner.stages_seen == ["structure", "shape512", "texture"]
    assert craft.shape.resolution == craft.texture.resolution == SHAPE_LATENT


def test_declining_a_pass_gives_its_steps_to_the_ones_that_run():
    """The request's total is the whole cascade's, so a shorter cascade spends it all."""
    model = cascade_model()

    run_cascade(model, steps=CASCADE_STEPS, spec=request(detail=0))

    texture = [one for one in model.calls if one[0] == "texture"]
    assert len(texture) == 15                     # 56 over three passes, not four
    assert len(texture) > scaled_steps(CASCADE_STEPS, PASSES)["texture"]


def test_a_lattice_that_is_not_a_whole_number_of_latents_is_refused_at_resolve():
    with pytest.raises(ValueError, match="detail comes in multiples of 16"):
        request(detail=600)


def test_a_request_for_a_shape_knob_the_cascade_fixes_is_ignored():
    resolved = MeshSpec(image=b"png", octree_resolution=384).resolve(
        Pixal3DModel.DEFAULT_PREFS, Pixal3DModel.MESH_KNOBS)

    assert "octree_resolution" not in resolved.knobs
    assert "octree_resolution" not in resolved.public()


def test_a_plain_request_carries_the_two_knobs_the_model_varies():
    resolved = MeshSpec(image=b"png").resolve(Pixal3DModel.DEFAULT_PREFS,
                                              Pixal3DModel.MESH_KNOBS)

    assert set(resolved.knobs) == {"scale", "detail"}
    assert resolved.knobs["scale"] == DEFAULT_MESH_SCALE
    assert resolved.knobs["detail"] == Pixal3DModel.DEFAULT_PREFS["detail"]


def test_the_cascade_claims_the_structure_volume_it_denoises():
    assert object.__new__(Pixal3DModel).mesh_work({}) == STRUCTURE_GRID ** 3


def test_the_extra_files_a_pixal3d_release_ships_have_roles():
    assert Pixal3DModel.REQUIRED_COMPONENTS == ("vae",)
    assert set(Pixal3DModel.COMPONENT_ROLES) == {"texture_vae", "image_encoder"}


def test_the_object_is_cut_out_and_centred_in_its_own_frame():
    framed_picture = framed(object_picture(), side=64, pad=1.0)

    assert framed_picture.size == (64, 64) and framed_picture.mode == "RGB"
    centre = framed_picture.getpixel((32, 32))
    assert centre[0] > 150 and centre[1] < 60
    assert framed_picture.getpixel((1, 1)) == (0, 0, 0)


def test_the_margin_grows_the_crop_without_moving_the_object():
    tight = framed(object_picture(), side=64, pad=1.0)
    loose = framed(object_picture(), side=64, pad=1.5)

    assert tight.getpixel((32, 32)) == loose.getpixel((32, 32))
    assert loose.getpixel((18, 32))[0] < tight.getpixel((18, 32))[0]


def test_the_side_the_frame_is_cut_at_is_the_side_the_tower_reads():
    assert framed(object_picture()).size == (REFERENCE_SIDE, REFERENCE_SIDE)


def test_the_picture_reaches_the_tower_as_unit_floats():
    picture = pixels_of(framed(object_picture()), "cpu", torch.float32)

    assert picture.shape == (1, 3, REFERENCE_SIDE, REFERENCE_SIDE)
    assert float(picture.min()) >= 0.0 and float(picture.max()) <= 1.0


def test_a_volume_flattens_in_the_order_its_rope_was_fitted():
    rows, coords = tokens_of(structure_pass(torch.zeros(2, 8, 4, 4, 4), 3),
                             torch.arange(2 * 8 * 4 * 4 * 4, dtype=torch.float32
                                          ).reshape(2, 8, 4, 4, 4))

    assert rows.shape == (2, 64, 8)
    assert torch.equal(coords, grid_positions(4, coords.device))
    assert rows[0, 0, 0] == 0.0
    assert rows[0, 1, 0] == 1.0


def test_the_last_position_of_the_volume_is_the_last_row():
    volume = torch.arange(2 * 3 * 2 * 2 * 2, dtype=torch.float32).reshape(2, 3, 2, 2, 2)

    rows, coords = tokens_of(structure_pass(volume, 2), volume)

    assert rows.shape == (2, 8, 3)
    assert coords[-1].tolist() == [1, 1, 1]


def test_a_lattice_pass_reads_its_own_rows_and_positions():
    one = lattice_pass("shape512", torch.tensor([[0, 1, 2, 3], [0, 0, 0, 0]],
                                                dtype=torch.int32), 32, 4, 32)
    rows, coords = tokens_of(one, one.latents)

    assert rows.shape == (1, 2, 32)
    assert coords.tolist() == [[1, 2, 3], [0, 0, 0]]


def test_only_the_structure_pass_is_sampled_on_a_shifted_ladder():
    assert Pixal3DModel.shift(structure_pass(torch.zeros(1, 8, 16, 16, 16), 3)) == STRUCTURE_SHIFT


def test_the_shape_pass_starts_on_the_cells_the_structure_volume_marks():
    torch.manual_seed(0)
    decoder = StructureDecoder(latent_channels=4, channels=(16, 8), out_channels=1,
                               num_res_blocks=1, num_res_blocks_middle=1).eval()
    volume = torch.randn(1, 4, 3, 3, 3)
    marked = decoder(volume[:, :4]).float() > 0

    one = shape_pass(volume, decoder, 9, 4, grid=3)

    assert one.stage == "shape512"
    assert 0 < len(one.slat) <= 3 ** 3
    assert one.slat.coords[:, 1:].max() < 3
    assert one.latents.shape == (len(one.slat), 9)


def test_the_timestep_the_stage_wants_is_sigma_scaled():
    assert TIMESTEP_SCALE == 1000.0


def test_a_pass_outside_the_cascade_is_refused():
    model = object.__new__(Pixal3DModel)
    model.running = None

    with pytest.raises(ValueError, match="only inside a pass"):
        model.denoise_step(torch.zeros(1, 4, 8), torch.tensor(0.5), None, 1.0, 0)


# ---------------------------------------------------------------- the cascade, with made-up parts

STAGE_MINI = Pixal3DStageParams(hidden_size=12, depth=1, heads=2, head_dim=6, mlp_dim=24,
                                in_channels=4, out_channels=4, cond_channels=12,
                                proj_channels=10, timestep_features=8, shared_modulation=True)

#: The structure volume the fake decoder reads, and the grid its answer marks.
VOLUME = 4
MARKED = 32
SLAT = len(SHAPE_MEAN)
REFINED_LATTICE = REFINED_GRID * VOXELS_PER_LATENT


class Stage(torch.nn.Module):
    """A stage that answers in the shapes the real one would, without the network."""

    def __init__(self, params: Pixal3DStageParams, calls: list, name: str = ""):
        super().__init__()
        self.params = params
        self.calls = calls
        self.name = name
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.plans: list = []

    def __call__(self, feats, coords, timestep, context, projection, concat=None,
                 plan=None):
        self.plans.append(plan)
        self.calls.append((self.name, feats.shape[-1], -1 if concat is None else concat.shape[-1],
                           None if concat is None else feats.ndim == concat.ndim,
                           tuple(context.shape), tuple(projection.shape)))
        return torch.zeros((*feats.shape[:-1], self.params.out_channels),
                           dtype=feats.dtype) + 0.5


class StructureVolumes:
    """The structure decoder, reduced to marking a few cells of the mesh grid."""

    latent_channels = STAGE_MINI.out_channels

    def __call__(self, volume):
        occupied = torch.zeros(1, 1, *(MARKED,) * 3)
        occupied[0, 0, 1, 2, 3] = 1.0
        occupied[0, 0, 4, 5, 6] = 1.0
        return occupied


class Conditioner:
    """The routing without the tower, at the widths the stages were built to."""

    def __init__(self, params: Pixal3DStageParams):
        self.params = params
        self.stages_seen = []

    def condition(self, seen, stage, world, camera, image, batch=None, views=1):
        self.stages_seen.append(stage)
        return (torch.full((1, 5, self.params.cond_channels), 0.25),
                torch.full((1, world.shape[0], self.params.proj_channels), 0.5))


def shape_decoder(levels: int = UPSAMPLE_ROUNDS) -> SlatDecoder:
    """Deep enough to refine a lattice ``levels`` times, narrow enough to run in a test."""
    return SlatDecoder(latent_channels=SLAT, channels=(8,) * levels, mlp_hidden=(8,) * levels,
                       level_blocks=(1,) * levels, up_channels=(8,) * levels, out_channels=6,
                       pred_subdiv=True)


def cascade_model():
    model = object.__new__(Pixal3DModel)
    model.device = "cpu"
    model.dtype = torch.float32
    model.checkpoint_prefs = {}
    model.running = None
    model.conditioner = Conditioner(STAGE_MINI)
    calls: list = []
    model.calls = calls
    lattice = Pixal3DStageParams(**{**STAGE_MINI.__dict__, "in_channels": SLAT,
                                    "out_channels": SLAT})
    texture = Pixal3DStageParams(**{**STAGE_MINI.__dict__, "in_channels": 2 * SLAT})
    model.stages = {
        "structure": Stage(STAGE_MINI, calls, "structure"),
        "shape512": Stage(lattice, calls, "shape512"),
        "shape": Stage(lattice, calls, "shape"),
        "texture": Stage(texture, calls, "texture"),
    }
    model.structure = StructureVolumes()
    model.shape_vae = shape_decoder()
    return model


def request(**knobs):
    """A resolved run, so the cascade reads its knobs the way a real one does."""
    return MeshSpec(image=b"png", **knobs).resolve(Pixal3DModel.DEFAULT_PREFS,
                                                   Pixal3DModel.MESH_KNOBS)


def run_cascade(model, steps=5, spec=None):
    return model.denoise_cascade(
        torch.randn(1, STAGE_MINI.out_channels, *(VOLUME,) * 3),
        Conditioning(cond=View(seen=None, image=torch.zeros(1, 3, 8, 8)), null=None),
        SimpleNamespace(steps=steps, seed=1), spec or request(),
        SimpleNamespace(check=lambda: None), lambda *args: None)


def test_the_cascade_asks_each_stage_in_its_own_turn():
    model = cascade_model()

    run_cascade(model, spec=request(detail=REFINED_LATTICE))

    assert model.conditioner.stages_seen == list(PASSES)
    steps = scaled_steps(5, PASSES)
    counts = {name: sum(1 for one in model.calls if one[0] == name) for name in PASSES}
    # A guided step reads its stage twice, since the negative pass is not batched with it.
    assert counts["structure"] == 2 * steps["structure"]  # its quiet point is past the end
    assert counts["shape"] == 2 * steps["shape"]
    assert counts["texture"] == steps["texture"]  # it does not guide at all
    assert steps["shape512"] < counts["shape512"] <= 2 * steps["shape512"]


def test_the_cascade_ends_with_a_shape_latent_and_a_texture_latent_on_one_lattice():
    craft = run_cascade(cascade_model(),
                        spec=request(detail=REFINED_LATTICE))

    assert craft.shape.resolution == craft.texture.resolution == REFINED_GRID
    assert torch.equal(craft.shape.coords, craft.texture.coords)
    assert craft.shape.feats.shape[-1] == SLAT
    assert craft.texture.feats.shape[-1] == STAGE_MINI.out_channels


def test_the_shape_pass_starts_on_the_cells_the_structure_volume_marks():
    model = cascade_model()

    one = model._started("shape512", torch.zeros(1, 4, *(MARKED,) * 3), 2,
                         Pixal3DModel.DEFAULT_PREFS["detail"])

    assert one.resolution == SHAPE_LATENT
    assert one.slat.coords[:, 1:].tolist() == [[1, 2, 3], [4, 5, 6]]


def test_the_refine_pass_deepens_the_lattice_the_texture_then_runs_on():
    model = cascade_model()

    craft = run_cascade(model, spec=request(detail=REFINED_LATTICE))

    refine = [one for one in model.calls if one[0] == "shape"][0]
    assert refine[1] == SLAT
    assert refine[2] == -1                      # the refine stage reads no second latent
    assert len(craft.shape) > 2
    assert craft.shape.resolution == REFINED_GRID


def test_the_texture_pass_reads_the_shape_latent_alongside_its_noise():
    model = cascade_model()

    run_cascade(model)

    texture = [one for one in model.calls if one[0] == "texture"][0]
    assert texture[1] == STAGE_MINI.out_channels
    assert texture[2] == SLAT
    # Concatenated on channels, so the shape latent has to carry a batch entry like the noise.
    assert texture[3] is True


def test_a_conditioner_of_the_wrong_width_is_refused_before_the_first_step():
    model = cascade_model()
    model.conditioner = SimpleNamespace(
        condition=lambda seen, stage, world, camera, image, batch=None, views=1: (
            torch.zeros(1, 5, 4), torch.zeros(1, world.shape[0], 10)))

    with pytest.raises(ValueError, match="wants 12 conditioning channels"):
        run_cascade(model)


def test_a_pass_outside_the_cascade_is_refused():
    model = object.__new__(Pixal3DModel)
    model.running = None

    with pytest.raises(ValueError, match="only inside a pass"):
        model.denoise_step(torch.zeros(1, 4, 8), torch.tensor(0.5), None, 1.0, 0)


def test_the_negative_drops_the_prefix_and_the_projected_picture():
    one = structure_pass(torch.zeros(1, 4, 2, 2, 2), 2)
    reads = _Running(pass_=one, context=torch.full((1, 3, 4), 2.0),
                     projection=torch.full((1, 5, 6), 3.0),
                     guidance=STAGE_GUIDANCE["structure"],
                     concat=torch.ones(1, 4))

    blank = reads.blank()

    assert torch.equal(blank.context, torch.zeros_like(reads.context))
    assert torch.equal(blank.projection, torch.zeros_like(reads.projection))
    assert blank.concat is reads.concat
    assert blank.pass_ is one


# ------------------------------------------------------------------ routed self-attention
def test_a_decided_plan_reaches_every_stage_that_runs(monkeypatch):
    model = cascade_model()
    decided = SolAttention(tau=1.3)
    monkeypatch.setattr(pixal3d_module, "lattice_plan", lambda **_: decided)
    run_cascade(model, spec=request(detail=512))
    for name, stage in model.stages.items():
        assert stage.plans and stage.plans[-1] is decided, name


def test_a_dense_run_hands_the_stages_no_plan():
    model = cascade_model()
    run_cascade(model, spec=request(detail=512))
    for name, stage in model.stages.items():
        assert stage.plans and set(stage.plans) == {None}, name


def test_a_plan_is_asked_for_with_this_step_place_in_the_schedule(monkeypatch):
    model = cascade_model()
    asked: list = []
    monkeypatch.setattr(pixal3d_module, "lattice_plan",
                        lambda **kwargs: asked.append(kwargs) or None)
    run_cascade(model)
    assert asked, "no step asked"
    assert {one["method"] for one in asked} == {"auto"}
    assert all(0.0 < one["sigma"] <= 1.0 for one in asked)
    # a step reads twice, guided and unguided, at the same place in the schedule
    assert len({(one["tokens"], one["sigma"]) for one in asked}) * 2 == len(asked)
    assert len({one["tokens"] for one in asked}) > 1


def test_the_lossy_path_is_offered_exactly_where_routing_runs():
    model = cascade_model()
    blocked = model.attention_routing_blocked()
    assert ("optimized" in model.attention_methods()) == (blocked is None)
    if blocked is not None:
        with pytest.raises(ValueError, match="optimized attention"):
            model.resolve_attention("optimized")

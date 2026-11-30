import math

import pytest
import torch

from thenoise.dit.pixal3d import STAGE_VIEW, Pixal3DConditioner
from thenoise.dit.pixal3d.conditioner import SIDES, resized, resized_side
from thenoise.dit.pixal3d.naf import NAF
from thenoise.dit.pixal3d.project import (
    FOV_DEGREES,
    Camera,
    camera,
    condition_on,
    dense_world,
    focal_pixels,
    front_view,
    project_to_pixels,
    sample,
    voxel_world,
)
from thenoise.dit.pixal3d.vision import (
    IMAGE_MEAN,
    PatchRope,
    VisionParams,
    VisionTower,
    preprocess,
    rotate_patches,
    vision_params,
)
from thenoise.utils.safetensors import Header

SIDE = 16


def tiny_params() -> VisionParams:
    return VisionParams(hidden_size=16, layers=1, heads=2, intermediate=32, registers=1, patch=4)


def tiny_tower() -> VisionTower:
    torch.manual_seed(0)
    return VisionTower(tiny_params()).eval()


def tiny_head() -> NAF:
    torch.manual_seed(1)
    return NAF(dim=16, heads_attention=2, heads_rope=4, kernel=3, layers=1).eval()


def header(shapes: dict) -> Header:
    return Header("synthetic.safetensors", shapes, {name: "F32" for name in shapes},
                  {name: {} for name in shapes}, {})


def test_a_camera_at_one_unit_frames_the_unit_box_exactly():
    lens = front_view(1.0)

    assert math.isclose(float(lens.field_of_view[0]), 2.0 * math.atan(0.5), rel_tol=1e-6)
    assert focal_pixels(lens.field_of_view, 1024) == pytest.approx(1024.0, rel=1e-5)


def test_the_shipped_field_of_view_sits_where_the_workflow_puts_it():
    lens = camera(FOV_DEGREES)

    assert float(lens.transform[0, 1, 3]) == pytest.approx(-1.0939, abs=1e-4)
    assert float(lens.transform[0, 0, 3]) == 0.0


def test_the_grid_centre_lands_on_the_picture_centre():
    lens = camera()

    pixels, depth, inside = project_to_pixels(torch.zeros(1, 1, 3), lens, 512)

    assert pixels[0, 0].tolist() == pytest.approx([256.0, 256.0])
    assert float(depth[0, 0]) > 0.0 and bool(inside[0, 0])


def test_a_point_to_the_right_of_axis_projects_right_and_above_centre():
    lens = camera()

    pixels, depth, _ = project_to_pixels(torch.tensor([[[0.2, 0.2, 0.2]]]), lens, 512)

    assert float(pixels[0, 0, 0]) > 256.0
    assert float(pixels[0, 0, 1]) < 256.0
    assert float(depth[0, 0]) == pytest.approx(1.0939 + 0.2, abs=1e-3)


def test_a_voxel_grid_turns_y_up_into_the_camera_frame():
    coords = torch.tensor([[0, 0, 4, 0]], dtype=torch.int32)

    world, batch = voxel_world(coords, 5, torch.tensor([2.0]))

    assert world.tolist() == [[-0.25, 0.25, 0.25]]
    assert batch.tolist() == [0]


def test_a_single_voxel_grid_asks_nothing_of_its_resolution():
    world, _ = voxel_world(torch.tensor([[0, 9, 9, 9]], dtype=torch.int32), 1,
                           torch.tensor([1.0]))

    assert world.tolist() == [[0.0, 0.0, 0.0]]


def test_an_empty_grid_is_refused_rather_than_divided_by():
    with pytest.raises(ValueError, match="holds no voxel"):
        voxel_world(torch.zeros(1, 4, dtype=torch.int32), 0, torch.tensor([1.0]))


def test_a_dense_grid_and_the_same_sparse_cells_agree():
    dense = dense_world(3, torch.tensor([1.0]), 1, "cpu")
    coords = torch.stack([torch.zeros(27, dtype=torch.int32),
                          *[c.flatten() for c in torch.meshgrid(
                              torch.arange(3), torch.arange(3), torch.arange(3),
                              indexing="ij")]], dim=1)
    sparse, batch = voxel_world(coords, 3, torch.tensor([1.0]))
    map_ = torch.zeros(1, 2, 4, 4)
    map_[0, 0, 1, 2] = 3.0
    lens = camera()

    from_dense = condition_on(_maps(map_), dense, lens)
    from_sparse = condition_on(_maps(map_), sparse, lens, batch=batch)

    assert torch.allclose(from_dense.squeeze(0), from_sparse, atol=1e-5)


def _maps(features: torch.Tensor, upsampled=None):
    from thenoise.dit.pixal3d.project import StageMaps
    return StageMaps(patches=features, upsampled=upsampled, image_resolution=4)


def test_a_position_outside_the_frame_reads_the_edge_rather_than_zero():
    features = torch.full((1, 2, 4, 4), 5.0)

    read = sample(features, torch.tensor([[[[-400.0, -900.0]], [[1000.0, 1400.0]]]]), 4)

    assert read.shape == (1, 2, 2)
    assert torch.allclose(read, torch.full((1, 2, 2), 5.0))


def test_a_pixel_is_counted_in_the_frame_it_was_projected_into():
    side, frame = 16, 64
    ramp = torch.linspace(-1.0, 1.0, side).expand(1, 1, side, side).contiguous()

    read = sample(ramp, torch.tensor([[[[frame * 0.5, 0.0],
                                        [frame * 0.9375, 0.0]]]]), frame)[0]

    assert abs(float(read[0, 0])) < 0.1               # the centre of the frame
    assert float(read[1, 0]) == pytest.approx(0.875, abs=0.08)


def test_a_forty_percent_in_reads_forty_percent_in():
    """A map a sixteenth the size of the frame must not fling the object to its border."""
    frame = 512
    side = frame // 16
    ramp = torch.linspace(-1.0, 1.0, side).expand(1, 1, side, side).contiguous()
    shot = front_view(2.0)
    across = [-0.4, -0.2, 0.0, 0.2, 0.4]
    world = torch.tensor([[[x, 0.0, 0.0] for x in across]])

    read = sample(ramp, project_to_pixels(world, shot, frame)[0], frame)[0, :, 0]

    assert torch.allclose(read, torch.tensor(across) / 0.5, atol=0.08)


def test_the_upsampled_half_doubles_the_channels_of_the_projection():
    patches = torch.ones(1, 3, 4, 4)
    upsampled = torch.full((1, 3, 4, 4), 7.0)
    world, batch = voxel_world(torch.tensor([[0, 1, 2, 3]], dtype=torch.int32), 4,
                               torch.tensor([1.0]))

    bare = condition_on(_maps(patches), world, camera(), batch=batch)
    both = condition_on(_maps(patches, upsampled), world, camera(), batch=batch)

    assert bare.shape == (1, 3)
    assert both.shape == (1, 6)
    assert both[..., 3:].tolist() == [[7.0, 7.0, 7.0]]


def test_several_views_average_into_the_projection():
    one = torch.ones(1, 1, 4, 4)
    other = torch.full((1, 1, 4, 4), 3.0)
    world, batch = voxel_world(torch.tensor([[0, 2, 2, 2]], dtype=torch.int32), 4,
                               torch.tensor([1.0]))
    lens = Camera(transform=torch.eye(4).repeat(2, 1, 1),
                  field_of_view=torch.full((2,), float(camera().field_of_view[0])))
    lens.transform[0, 1, 3] = -1.0
    lens.transform[1, 1, 3] = -2.0

    averaged = condition_on(_maps(torch.cat([one, other])), world, lens, batch=batch, views=2)

    assert float(averaged[0, 0]) == pytest.approx(2.0)


def test_every_stage_is_read_at_one_side_and_only_some_upsample():
    assert set(STAGE_VIEW) == {"structure", "shape512", "shape", "texture"}
    assert STAGE_VIEW["structure"][1] is None
    assert all(side in SIDES for side, _target in STAGE_VIEW.values())


def test_the_preprocess_cancels_the_mean():
    pixels = torch.tensor(IMAGE_MEAN).view(1, 3, 1, 1).repeat(1, 1, 2, 2)

    normalised = preprocess(pixels)

    assert torch.allclose(normalised, torch.zeros(1, 3, 2, 2), atol=1e-6)


def test_the_tower_answers_prefix_tokens_and_a_patch_grid():
    tower = tiny_tower()

    prefix, patches = tower(torch.rand(2, 3, SIDE, SIDE), affine=False)

    assert prefix.shape == (2, 1 + tiny_params().registers, 16)
    assert patches.shape == (2, 16, SIDE // 4, SIDE // 4)
    assert torch.isfinite(patches).all()


def test_a_tower_can_be_read_without_its_learned_gain():
    tower = tiny_tower()
    with torch.no_grad():
        tower.norm.weight.fill_(2.0)
        tower.norm.bias.fill_(0.5)
    pixels = torch.rand(1, 3, SIDE, SIDE)
    with torch.no_grad():
        affine, _ = tower(pixels, affine=True)
        plain, _ = tower(pixels, affine=False)

    assert affine.shape == plain.shape
    assert not torch.allclose(affine, plain)
    level = plain.std(dim=-1, unbiased=False)
    assert torch.allclose(level, torch.ones_like(level), atol=1e-4)


def test_the_conditioner_reads_the_tower_as_the_stages_were_trained_on_it():
    """A gain the stages never saw would speak for the whole picture at its own volume."""
    conditioner = Pixal3DConditioner(tower=tiny_tower(), head=None)
    image = torch.rand(1, 3, SIDE, SIDE)

    seen = conditioner.see(image, sides=(SIDE,))
    with torch.no_grad():
        conditioner.tower.norm.weight.mul_(3.0)
        conditioner.tower.norm.bias.add_(0.5)
        louder = conditioner.see(image, sides=(SIDE,))

    assert torch.equal(seen.patches[SIDE], louder.patches[SIDE])
    assert torch.equal(seen.globals[SIDE], louder.globals[SIDE])
    flat = seen.patches[SIDE].transpose(1, -1).reshape(-1, seen.patches[SIDE].shape[1])
    assert torch.allclose(flat.std(dim=-1, unbiased=False), torch.ones_like(flat[:, 0]),
                          atol=1e-4)


def test_only_the_patch_tokens_are_rotated():
    prefix, patches = 2, 4
    query = torch.ones(1, 3, prefix + patches, 8)
    cos = torch.zeros(1, patches, 8)
    sin = torch.full((1, patches, 8), 0.5)

    turned, _ = rotate_patches(query, query.clone(), prefix, cos, sin)

    assert torch.equal(turned[:, :, :prefix], query[:, :, :prefix])
    assert turned[:, :, prefix:].tolist() != query[:, :, prefix:].tolist()


def test_the_rotations_are_computed_for_the_grid_asked_for():
    rope = PatchRope(head_dim=8, patch=4, theta=100.0)

    small = rope(16, 16, torch.zeros(1))
    large = rope(32, 32, torch.zeros(1))

    assert small[0].shape == (16, 8) and large[0].shape == (64, 8)
    assert not torch.allclose(small[0].flatten()[:8], large[0].flatten()[:8])


def test_the_geometry_a_file_describes_is_the_geometry_of_a_tower():
    shapes = {"embeddings.cls_token": (1, 1, 1024), "embeddings.register_tokens": (1, 4, 1024),
              "embeddings.patch_embeddings.weight": (1024, 3, 16, 16),
              "layer.0.mlp.up_proj.weight": (4096, 1024),
              "layer.23.norm1.weight": (1024,)}

    params = vision_params(header(shapes))

    assert (params.hidden_size, params.layers, params.heads) == (1024, 24, 16)
    assert (params.intermediate, params.registers, params.patch) == (4096, 4, 16)
    assert params.channels == 3


def test_a_width_nobody_has_a_head_count_for_is_refused():
    shapes = {"embeddings.cls_token": (1, 1, 777),
              "layer.0.mlp.up_proj.weight": (100, 777)}

    with pytest.raises(ValueError, match="head count is known"):
        vision_params(header(shapes))


def test_the_conditioner_routes_each_stage_to_its_own_side(tmp_path, monkeypatch):
    monkeypatch.setitem(STAGE_VIEW, "shape512", (16, 16))
    monkeypatch.setitem(STAGE_VIEW, "structure", (16, None))
    conditioner = Pixal3DConditioner(tower=tiny_tower(), head=tiny_head())
    image = torch.rand(1, 3, SIDE, SIDE)
    coords = torch.tensor([[0, 1, 2, 3], [0, 2, 1, 0], [0, 3, 3, 3]], dtype=torch.int32)
    world, batch = voxel_world(coords, 4, torch.tensor([1.0]))

    with torch.no_grad():
        seen = conditioner.see(image, sides=(16,))
        context, projection = conditioner.condition(seen, "shape512", world, camera(), image,
                                                    batch=batch)
        bare_context, bare_projection = conditioner.condition(
            seen, "structure", dense_world(2, torch.tensor([1.0]), 1, "cpu"), camera(), image)

    assert context.shape[-1] == tiny_params().hidden_size
    assert projection.shape == (3, 32)          # sparse: a row per voxel, both halves
    assert bare_projection.shape == (1, 8, 16)  # dense: a sheet per image, the grid alone
    assert bare_context.shape == context.shape


def test_a_stage_that_wants_the_upsampled_half_says_so_without_a_head():
    monkeypatched = dict(STAGE_VIEW)
    assert monkeypatched["shape"][1] is not None
    conditioner = Pixal3DConditioner(tower=tiny_tower(), head=None)
    from thenoise.dit.pixal3d.conditioner import Seen
    seen = Seen(globals={1024: torch.zeros(1, 2, 16)}, patches={1024: torch.zeros(1, 16, 8, 8)})

    with pytest.raises(ValueError, match="NAF-upsampled half"):
        conditioner.maps(seen, "shape", torch.rand(1, 3, 64, 64))


def test_the_picture_is_never_upsampled_for_the_head_before_it_asks():
    assert resized_side(torch.rand(1, 3, 12, 12), 512) == 512
    assert resized_side(torch.rand(1, 3, 2048, 2048), 512) == 2048
    same = torch.rand(1, 3, 64, 64)
    assert resized(same, 64, 64) is same


def test_positions_project_whatever_device_the_camera_came_from():
    pixels, depth, inside = project_to_pixels(torch.rand(1, 5, 3), camera(), 32)

    assert pixels.device == depth.device == inside.device == torch.device("cpu")


def test_a_stage_attends_to_the_prefix_of_the_side_it_reads(monkeypatch):
    monkeypatch.setitem(STAGE_VIEW, "shape512", (16, None))
    conditioner = Pixal3DConditioner(tower=tiny_tower())
    image = torch.rand(1, 3, 16, 16)

    with torch.no_grad():
        seen = conditioner.see(image, sides=(16,))
        context, projection = conditioner.condition(seen, "shape512", torch.zeros(1, 3),
                                                    camera(), image,
                                                    batch=torch.zeros(1, dtype=torch.long))

    assert context is seen.globals[16]
    assert context.shape[-1] == tiny_params().hidden_size
    assert projection.shape[-1] == tiny_params().hidden_size


def test_the_other_side_of_the_prefix_is_a_different_answer(monkeypatch):
    monkeypatch.setitem(STAGE_VIEW, "shape512", (16, None))
    conditioner = Pixal3DConditioner(tower=tiny_tower())
    image = torch.rand(1, 3, 16, 16)

    with torch.no_grad():
        seen = conditioner.see(image, sides=(8, 16))
        narrow, _ = conditioner.condition(seen, "shape512", torch.zeros(1, 3), camera(), image,
                                          batch=torch.zeros(1, dtype=torch.long))

    assert narrow is seen.globals[16]
    assert seen.globals[8].shape == seen.globals[16].shape
    assert not torch.equal(seen.globals[8], seen.globals[16])

import pytest
import torch

from thenoise.vae.sparse import SparseTensor
from thenoise.utils.safetensors import Header
from thenoise.utils.norm import ChannelLayerNorm
from thenoise.vae.trellis2 import (NORM_EPS, SlatDecoder, StructureDecoder,
                                   StructureResBlock3d, StructureUpBlock3d, _decoder_state,
                                   _geometry, _structure_geometry, dual_grid_fields,
                                   structure_occupancy)

LATENT = 32
#: width, MLP hidden, NeXt blocks, landing width of the refinement, per level: as shipped.
LEVELS = ((1024, 4096, 4, 512), (512, 2048, 16, 256), (256, 1024, 8, 128), (128, 512, 4, 64))


def file_keys(out_channels: int, pred_subdiv: bool, prefix: str = "shape_dec.") -> dict:
    """The names and shapes a decoder's subtree carries, in the file's own conv layout."""
    keys = {f"{prefix}from_latent.weight": (LEVELS[0][0], LATENT),
            f"{prefix}from_latent.bias": (LEVELS[0][0],),
            f"{prefix}output_layer.weight": (out_channels, LEVELS[-1][3]),
            f"{prefix}output_layer.bias": (out_channels,)}
    for level, (width, hidden, count, up) in enumerate(LEVELS):
        for index in range(count):
            keys.update({
                f"{prefix}blocks.{level}.{index}.norm.weight": (width,),
                f"{prefix}blocks.{level}.{index}.norm.bias": (width,),
                f"{prefix}blocks.{level}.{index}.conv.weight": (width, 3, 3, 3, width),
                f"{prefix}blocks.{level}.{index}.conv.bias": (width,),
                f"{prefix}blocks.{level}.{index}.mlp.0.weight": (hidden, width),
                f"{prefix}blocks.{level}.{index}.mlp.0.bias": (hidden,),
                f"{prefix}blocks.{level}.{index}.mlp.2.weight": (width, hidden),
                f"{prefix}blocks.{level}.{index}.mlp.2.bias": (width,),
            })
        last = f"{prefix}blocks.{level}.{count}"
        keys.update({
            f"{last}.norm1.weight": (width,), f"{last}.norm1.bias": (width,),
            f"{last}.conv1.weight": (up * 8, 3, 3, 3, width),
            f"{last}.conv1.bias": (up * 8,),
            f"{last}.conv2.weight": (up, 3, 3, 3, up),
            f"{last}.conv2.bias": (up,),
        })
        if pred_subdiv:
            keys[f"{last}.to_subdiv.weight"] = (8, width)
            keys[f"{last}.to_subdiv.bias"] = (8,)
    return keys


def synthetic_header(keys: dict) -> Header:
    return Header("synthetic.safetensors", dict(keys),
                  {name: "BF16" for name in keys}, {}, {})


def test_the_decoder_is_the_shape_its_file_describes():
    from thenoise.vae.trellis2 import _decoder_state

    keys = file_keys(7, True)
    geometry = _geometry(synthetic_header(keys), "shape_dec.")
    with torch.device("meta"):
        model = SlatDecoder(**geometry)
        taken = _decoder_state("shape_dec.")(
            {name: torch.empty(shape) for name, shape in keys.items()}, model)
    want = {name: tuple(value.shape) for name, value in model.state_dict().items()}

    assert set(taken) == set(want)
    for name, value in taken.items():
        assert tuple(value.shape) == want[name], name


def test_a_texture_file_has_no_heads_to_predict_with():
    geometry = _geometry(synthetic_header(file_keys(6, False, "txt_dec.")), "txt_dec.")
    assert geometry["pred_subdiv"] is False
    assert geometry["out_channels"] == 6
    assert geometry["latent_channels"] == LATENT
    assert geometry["channels"] == [1024, 512, 256, 128]
    assert geometry["level_blocks"] == [4, 16, 8, 4]
    assert geometry["up_channels"] == [512, 256, 128, 64]


def small_decoder(pred_subdiv: bool) -> SlatDecoder:
    return SlatDecoder(latent_channels=4, channels=(64, 32), mlp_hidden=(128, 64),
                       level_blocks=(1, 1), up_channels=(32, 8), out_channels=6,
                       pred_subdiv=pred_subdiv)


def latent(rows: int = 24, grid: int = 4) -> SparseTensor:
    torch.manual_seed(0)
    cells = torch.cartesian_prod(torch.arange(grid), torch.arange(grid),
                                 torch.arange(grid)).int()
    coords = torch.cat([torch.zeros(len(cells), 1), cells], dim=1).to(torch.int32)
    if rows < len(cells):
        coords = coords[torch.randperm(len(cells))[:rows]]
    return SparseTensor(torch.randn(len(coords), 4), coords, (1, grid, grid, grid))


def test_a_decoder_refines_once_per_level_and_reads_out_per_voxel():
    out, subs = small_decoder(True).eval()(latent())
    assert out.feats.shape[1] == 6
    assert out.shape == (1, 16, 16, 16)
    assert len(subs) == 2
    assert all(sub.shape[1] == 8 for sub in subs)
    assert torch.isfinite(out.feats).all()


def test_a_guided_decoder_lands_on_the_lattice_the_shape_decoder_chose():
    x = latent()
    shape, subs = small_decoder(True).eval()(x)
    guided, again = small_decoder(False).eval()(x, guide_subs=subs)
    assert torch.equal(guided.coords, shape.coords)
    assert again == []


def test_a_decoder_without_heads_refuses_to_pick_its_own_lattice():
    with pytest.raises(ValueError, match="no subdivision heads"):
        small_decoder(False).eval()(latent())


def test_a_subdivision_of_negative_logits_bears_nothing():
    x = latent().replace(torch.randn(24, 64))
    dead = torch.full((24, 8), -1.0)
    born, _ = small_decoder(False).blocks[0][-1](x, subdiv=dead)
    assert len(born) == 0


def test_a_read_out_of_seven_is_a_dual_grid():
    feats = torch.randn(12, 7)
    vertices, intersected, split = dual_grid_fields(feats, voxel_margin=0.5)
    assert vertices.shape == (12, 3) and intersected.dtype == torch.bool
    assert vertices.min() > -0.5 and vertices.max() < 1.5
    assert (split >= 0).all()


STRUCTURE_LATENT = 8
STRUCTURE = (16, 8, 4)


def res_block_keys(where: str, width: int) -> dict:
    return {f"{where}.norm1.weight": (width,), f"{where}.norm1.bias": (width,),
            f"{where}.norm2.weight": (width,), f"{where}.norm2.bias": (width,),
            f"{where}.conv1.weight": (width, width, 3, 3, 3),
            f"{where}.conv1.bias": (width,),
            f"{where}.conv2.weight": (width, width, 3, 3, 3),
            f"{where}.conv2.bias": (width,)}


def structure_keys(channels=STRUCTURE, res_blocks=2, middle=2, prefix="struct_dec.") -> dict:
    """The names and shapes a structure subtree carries, convs in dense ``[out, in, k, k, k]``."""
    keys = {f"{prefix}input_layer.weight": (channels[0], STRUCTURE_LATENT, 3, 3, 3),
            f"{prefix}input_layer.bias": (channels[0],),
            f"{prefix}out_layer.0.weight": (channels[-1],),
            f"{prefix}out_layer.0.bias": (channels[-1],),
            f"{prefix}out_layer.2.weight": (1, channels[-1], 3, 3, 3),
            f"{prefix}out_layer.2.bias": (1,)}
    for index in range(middle):
        keys.update(res_block_keys(f"{prefix}middle_block.{index}", channels[0]))
    index = 0
    for level, width in enumerate(channels):
        for _ in range(res_blocks):
            keys.update(res_block_keys(f"{prefix}blocks.{index}", width))
            index += 1
        if level + 1 < len(channels):
            keys[f"{prefix}blocks.{index}.conv.weight"] = (channels[level + 1] * 8, width,
                                                           3, 3, 3)
            keys[f"{prefix}blocks.{index}.conv.bias"] = (channels[level + 1] * 8,)
            index += 1
    return keys


def test_the_structure_decoder_is_the_shape_its_file_describes():
    keys = structure_keys()
    geometry = _structure_geometry(synthetic_header(keys))
    assert geometry == {"latent_channels": STRUCTURE_LATENT, "channels": list(STRUCTURE),
                        "out_channels": 1, "num_res_blocks": 2, "num_res_blocks_middle": 2}
    with torch.device("meta"):
        model = StructureDecoder(**geometry)
    want = {name: tuple(part.shape) for name, part in model.state_dict().items()}
    taken = _decoder_state("struct_dec.")(
        {name: torch.empty(shape) for name, shape in keys.items()}, model)
    assert set(taken) == set(want)
    for name, value in taken.items():
        assert tuple(value.shape) == want[name], name


def small_structure() -> StructureDecoder:
    return StructureDecoder(latent_channels=4, channels=(16, 8, 4), out_channels=1,
                            num_res_blocks=1, num_res_blocks_middle=1).eval()


def test_a_structure_decoder_refines_by_two_between_each_width():
    torch.manual_seed(0)
    made = small_structure()(torch.randn(2, 4, 3, 3, 3))
    assert made.shape == (2, 1, 12, 12, 12)
    assert torch.isfinite(made).all()


def test_a_structure_latent_of_the_wrong_width_is_refused():
    with pytest.raises(ValueError, match="carries 4 channels"):
        small_structure()(torch.randn(1, 6, 2, 2, 2))


class _Answering:
    """Decoder-shaped: hands back a logit field and records what it was fed."""

    latent_channels = 8

    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits
        self.fed: torch.Tensor | None = None

    def __call__(self, latent: torch.Tensor) -> torch.Tensor:
        self.fed = latent
        return self.logits


def test_only_the_leading_channels_of_a_structure_latent_are_decoded():
    latent = torch.arange(32, dtype=torch.float32).reshape(1, 32, 1, 1, 1)
    answering = _Answering(torch.zeros(1, 1, 1, 1, 1))

    structure_occupancy(latent, answering)

    assert answering.fed.shape == (1, 8, 1, 1, 1)
    assert answering.fed[0, 7, 0, 0, 0] == 7.0


def test_occupancy_is_inside_at_zero_and_outside_below_it():
    logits = torch.tensor([[[[[-1.0, -0.5, 0.0, 2.0]]]]])

    occupancy = structure_occupancy(torch.zeros(1, 8, 1, 1, 1), _Answering(logits))

    assert occupancy[0, 0, 0, 0].tolist() == [False, False, False, True]


def test_a_coarser_occupancy_keeps_a_cell_whose_voxels_include_a_peak():
    logits = torch.zeros(1, 1, 4, 4, 4)
    logits[0, 0, 1, 2, 3] = 4.0

    occupancy = structure_occupancy(torch.zeros(1, 8, 1, 1, 1), _Answering(logits), resolution=2)

    assert occupancy.shape == (1, 1, 2, 2, 2)
    assert bool(occupancy[0, 0, 0, 1, 1])
    assert int(occupancy.sum()) == 1


def test_an_edge_that_does_not_divide_the_wanted_occupancy_is_refused():
    with pytest.raises(ValueError, match="cannot be pooled"):
        structure_occupancy(torch.zeros(1, 8, 1, 1, 1), _Answering(torch.zeros(1, 1, 6, 6, 6)),
                            resolution=4)


def test_a_structure_block_with_dead_convs_passes_its_input_through():
    block = StructureResBlock3d(6).eval()
    with torch.no_grad():
        block.conv1.weight.zero_()
        block.conv1.bias.zero_()
        block.conv2.weight.zero_()
        block.conv2.bias.zero_()
    x = torch.randn(1, 6, 3, 3, 3)
    assert torch.allclose(block(x), x, atol=1e-5)


def test_an_up_block_hands_eight_channels_to_each_new_cell():
    from thenoise.vae.sparse import channel_to_cells

    up = StructureUpBlock3d(6, 4).eval()
    x = torch.randn(1, 6, 2, 2, 2)
    assert up.conv.weight.shape[0] == 4 * 8
    assert torch.equal(up(x), channel_to_cells(up.conv(x), 2))


def test_the_channel_norm_normalises_every_voxel_apart():
    norm = ChannelLayerNorm(6).eval()
    with torch.no_grad():
        norm.weight.fill_(1.0)
        norm.bias.zero_()
    made = norm(torch.randn(2, 6, 3, 4, 5) * 5 + 2)
    assert torch.allclose(made.mean(dim=1), torch.zeros(2, 3, 4, 5), atol=1e-5)
    assert torch.allclose(made.var(dim=1, unbiased=False), torch.ones(2, 3, 4, 5), atol=1e-4)
    grouped = torch.nn.functional.group_norm(torch.randn(2, 6, 3, 4, 5), 1)
    assert not torch.allclose(made.mean(dim=1), grouped.mean(dim=1), atol=1e-3)


def test_the_structure_norms_run_on_the_libraries_epsilon():
    model = small_structure()
    assert model.blocks[0].norm1.eps == 1e-5 and model.out_layer[0].eps == 1e-5
    assert NORM_EPS != model.blocks[0].norm1.eps

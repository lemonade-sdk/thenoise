import pytest
import torch
from conftest import cuda_only

from thenoise.dit.pixal3d.decode import decode_shape
from thenoise.dit.pixal3d.slat import SPACES, Slat, cells
from thenoise.vae.trellis2 import SlatDecoder

CHANNELS = 32
VOXELS = 6


def tiny_decoder() -> SlatDecoder:
    """A decoder with one level and enough channels to split into eight children."""
    torch.manual_seed(0)
    return SlatDecoder(latent_channels=CHANNELS, channels=[8], mlp_hidden=[8],
                       level_blocks=[1], up_channels=[8], out_channels=7,
                       pred_subdiv=True).eval()


def a_slat(batches: int = 1, resolution: int = 4) -> Slat:
    torch.manual_seed(1)
    per = VOXELS // batches
    coords = torch.zeros(VOXELS, 4, dtype=torch.int32)
    coords[:, 0] = torch.arange(VOXELS) // per
    coords[:, 1:] = torch.arange(VOXELS).view(-1, 1) % resolution
    return Slat(feats=torch.randn(VOXELS, CHANNELS), coords=coords, resolution=resolution)


def test_a_record_round_trips_through_the_sparse_form():
    slat = a_slat(batches=2)

    record = slat.record()
    again = Slat.from_record(record)

    assert record["samples"].shape == (2, CHANNELS, 3, 1)   # padded to the widest batch
    assert record["coord_resolution"] == slat.resolution
    assert record["model_frame"] == "y_up"
    assert record["coord_counts"].tolist() == [3, 3]
    assert record["samples"].device == slat.feats.device
    assert torch.equal(again.feats, slat.feats)
    assert torch.equal(again.coords, slat.coords)


@cuda_only
def test_a_record_is_padded_where_its_latent_lives():
    # An index left on the default device is only an error once the voxels are on a GPU.
    built = a_slat(batches=2)
    slat = Slat(built.feats.cuda(), built.coords.cuda(), built.resolution)

    record = slat.record()

    assert {value.device.type for value in record.values()
            if torch.is_tensor(value)} == {"cuda"}
    back = Slat.from_record({key: (value.cpu() if torch.is_tensor(value) else value)
                             for key, value in record.items()})
    assert torch.equal(back.feats, slat.feats.cpu())


def test_a_record_reads_the_layout_a_stage_hands_on():
    record = {"samples": torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3, 1, 1),
              "coords": torch.tensor([[0, 0, 1, 2], [1, 3, 2, 1]], dtype=torch.int32),
              "coord_resolution": 4}

    slat = Slat.from_record(record)

    assert slat.feats.shape == (2, 3)
    assert slat.feats[:, 0].tolist() == [0.0, 3.0]
    assert slat.lattice_shape == (2, 4, 4, 4)


def test_padding_in_a_record_is_never_read_as_a_voxel():
    samples = torch.full((2, CHANNELS, 4, 1), float("nan"))
    samples[0, :, 0, 0] = 1.0
    samples[1, :, :2, 0] = 2.0
    record = {"samples": samples, "coords": torch.tensor([[0, 0, 0, 0], [1, 1, 0, 0],
                                                          [1, 2, 0, 0]], dtype=torch.int32),
              "coord_resolution": 4}

    slat = Slat.from_record(record)

    assert slat.feats.shape == (3, CHANNELS)
    assert torch.isfinite(slat.feats).all()
    assert slat.feats[:, 0].tolist() == [1.0, 2.0, 2.0]


def test_constants_are_refused_for_a_latent_of_another_width():
    slat = Slat(feats=torch.zeros(2, 3), coords=torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]],
                                                             dtype=torch.int32), resolution=4)
    with pytest.raises(ValueError, match="per channel of 32"):
        slat.rescaled("shape")


def test_a_record_of_another_shape_is_refused():
    with pytest.raises(ValueError, match=r"\[B, C, M, 1\]"):
        Slat.from_record({"samples": torch.zeros(1, 3, 4), "coords": torch.zeros(4, 4),
                          "coord_resolution": 8})


def test_a_coordinate_outside_the_grid_is_refused():
    with pytest.raises(ValueError, match="outside a grid"):
        Slat(feats=torch.zeros(1, CHANNELS),
             coords=torch.tensor([[0, 4, 0, 0]], dtype=torch.int32), resolution=4)


@pytest.mark.parametrize("kind", sorted(SPACES))
def test_the_two_spaces_round_trip(kind: str):
    slat = a_slat()

    decoded = slat.rescaled(kind)
    back = decoded.rescaled(kind, into_model_space=True)

    assert not torch.equal(decoded.feats, slat.feats)
    assert torch.allclose(back.feats, slat.feats, atol=1e-5)
    assert back.coords is slat.coords


def test_each_kind_of_slat_normalises_by_its_own_constants():
    slat = a_slat()
    assert not torch.allclose(slat.rescaled("shape").feats, slat.rescaled("texture").feats)


def test_constants_only_exist_for_the_kinds_that_have_them():
    with pytest.raises(ValueError, match="no SLAT constants for 'colour'"):
        a_slat().rescaled("colour")


def test_cells_are_numbered_by_batch_then_grid_order():
    occupancy = torch.zeros(2, 1, 3, 3, 3)
    occupancy[0, 0, 2, 0, 1] = 1.0
    occupancy[1, 0, 0, 0, 0] = 1.0

    assert cells(occupancy).tolist() == [[0, 2, 0, 1], [1, 0, 0, 0]]
    assert cells(occupancy).dtype == torch.int32


def test_cells_accept_a_grid_with_no_channel_axis():
    occupancy = torch.zeros(1, 2, 2, 2)
    occupancy[0, 1, 1, 1] = 3.0

    assert cells(occupancy).tolist() == [[0, 1, 1, 1]]


def test_cells_refuse_a_lattice_that_is_not_a_grid():
    with pytest.raises(ValueError, match="2 dimensions"):
        cells(torch.zeros(4, 4))


def test_decode_shape_rescales_before_the_decoder_sees_it():
    slat, seen = a_slat(), []
    decoder = tiny_decoder()
    decoder.register_forward_hook(lambda _m, args, _out: seen.append(args[0]))

    decode_shape(slat, decoder)

    assert len(seen) == 1
    mean, std = SPACES["shape"]
    expected = slat.feats * torch.tensor(std) + torch.tensor(mean)
    assert torch.allclose(seen[0].feats, expected.to(seen[0].feats.dtype), atol=1e-4)


def test_decode_shape_keeps_the_voxels_and_the_heads_that_chose_them():
    slat = a_slat()

    made = decode_shape(slat, tiny_decoder())

    assert len(made.meshes) == 1
    assert made.resolution == slat.resolution * 2
    assert len(made.subs) == 1
    assert made.subs[0].shape == (len(slat), 8)
    assert len(made.lattice) == made.meshes[0].vertices.shape[0]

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



@cuda_only



def test_constants_are_refused_for_a_latent_of_another_width():
    slat = Slat(feats=torch.zeros(2, 3), coords=torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]],
                                                             dtype=torch.int32), resolution=4)
    with pytest.raises(ValueError, match="per channel of 32"):
        slat.rescaled("shape")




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

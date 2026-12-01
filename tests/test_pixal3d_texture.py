import pytest
import torch

from thenoise.dit.pixal3d.decode import base_colour, decode_shape, decode_texture, paint
from thenoise.dit.pixal3d.slat import Slat
from thenoise.vae.trellis2 import SlatDecoder

CHANNELS = 32
VOXELS = 6


def shape_decoder() -> SlatDecoder:
    torch.manual_seed(0)
    return SlatDecoder(latent_channels=CHANNELS, channels=[8], mlp_hidden=[8],
                       level_blocks=[1], up_channels=[8], out_channels=7,
                       pred_subdiv=True).eval()


def texture_decoder() -> SlatDecoder:
    """The texture read-out predicts no lattice: it decodes on the one it is handed."""
    torch.manual_seed(1)
    return SlatDecoder(latent_channels=CHANNELS, channels=[8], mlp_hidden=[8],
                       level_blocks=[1], up_channels=[8], out_channels=6,
                       pred_subdiv=False).eval()


def a_slat(batches: int = 1, resolution: int = 4) -> Slat:
    torch.manual_seed(2)
    per = VOXELS // batches
    coords = torch.zeros(VOXELS, 4, dtype=torch.int32)
    coords[:, 0] = torch.arange(VOXELS) // per
    coords[:, 1:] = torch.arange(VOXELS).view(-1, 1) % resolution
    return Slat(feats=torch.randn(VOXELS, CHANNELS), coords=coords, resolution=resolution)


def test_a_guided_texture_decode_lands_on_the_shape_lattice():
    slat = a_slat()
    shape = decode_shape(slat, shape_decoder())

    features = decode_texture(slat, texture_decoder(), shape.subs)

    assert features.shape == (len(shape.lattice), 6)


def test_a_texture_decode_without_a_lattice_to_follow_says_so():
    slat = a_slat()
    for absent in ([], None):
        with pytest.raises(ValueError, match="predicts no lattice"):
            decode_texture(slat, texture_decoder(), absent)


def test_the_colour_is_the_decode_own_and_only_clamped():
    features = torch.tensor([[0.1, 0.6, 1.4, -0.2, 1.0, 0.5]])

    colours = base_colour(features)

    assert colours.shape == (1, 3)
    assert torch.allclose(colours, torch.tensor([[0.1, 0.6, 1.0]]))


def test_a_picture_comes_out_with_its_whole_range_of_colour():
    features = torch.rand(256, 6)

    kept = base_colour(features)

    assert torch.equal(kept, features[:, :3])
    assert kept.max() - kept.min() > 0.5


def test_paint_hands_every_vertex_the_colour_of_the_voxel_it_is():
    slat = a_slat(batches=2)
    shape = decode_shape(slat, shape_decoder())
    features = decode_texture(slat, texture_decoder(), shape.subs)

    painted = paint(shape, features)

    assert len(painted) == 2
    assert any(mesh.colors is not None for mesh in painted)
    for mesh in painted:
        if mesh.is_empty:
            assert mesh.colors is None       # nothing was cut, so nothing has a colour
            continue
        assert mesh.colors.shape == (mesh.vertices.shape[0], 3)
        assert float(mesh.colors.min()) >= 0.0 and float(mesh.colors.max()) <= 1.0
    assert sum(len(mesh.faces) for mesh in painted) == sum(len(m.faces) for m in shape.meshes)
    assert all(left.colors is None for left in shape.meshes)


def test_a_material_decode_that_stood_elsewhere_is_refused():
    """A colour is read by row, so a material decode standing on another lattice would put a
    random colour on every vertex in the piece."""
    slat = a_slat()
    shape = decode_shape(slat, shape_decoder())
    features = decode_texture(slat, texture_decoder(), shape.subs)

    with pytest.raises(ValueError, match="the colour of a vertex would be"):
        paint(shape, features[:-1])


def test_a_vertex_gets_the_colour_of_its_own_voxel():
    slat = a_slat()
    shape = decode_shape(slat, shape_decoder())
    features = decode_texture(slat, texture_decoder(), shape.subs)

    painted = paint(shape, features)[0]
    first = torch.where(shape.lattice.coords[:, 0] == 0)[0][3]

    assert torch.allclose(painted.colors[3],
                          base_colour(features)[first], atol=1e-6)

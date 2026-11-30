import pytest
import torch
from test_vae_trellis2 import small_structure

from thenoise.dit.pixal3d.cascade import (
    CASCADE_STEPS,
    REFINED_GRID,
    SHAPE_GRID,
    STAGE_STEPS,
    STRUCTURE_GRID,
    UPSAMPLE_ROUNDS,
    VOXELS_PER_LATENT,
    Pass,
    lattice_pass,
    positions,
    quantise,
    refine_pass,
    scaled_steps,
    shape_pass,
    structure_pass,
)
from thenoise.dit.pixal3d.slat import Slat, cells
from thenoise.vae.trellis2 import (SUBDIVISION, SlatDecoder, structure_occupancy,
                                   upsample_lattice)


def small_shape_decoder(pred_subdiv: bool = True) -> SlatDecoder:
    """A decoder of the shape stage's own latent width, at the size a test can run."""
    return SlatDecoder(latent_channels=32, channels=(64, 32), mlp_hidden=(128, 64),
                       level_blocks=(1, 1), up_channels=(32, 8), out_channels=6,
                       pred_subdiv=pred_subdiv)

COORDS = torch.tensor([[0, 0, 0, 0], [0, 31, 31, 31], [1, 5, 6, 7]], dtype=torch.int32)


def test_the_shipped_split_of_steps_is_its_own_scale():
    assert scaled_steps(CASCADE_STEPS) == STAGE_STEPS


@pytest.mark.parametrize("total", [112, 40, 8])
def test_another_total_still_gives_every_pass_a_step(total):
    split = scaled_steps(total)

    assert sum(split.values()) == total
    assert set(split) == set(STAGE_STEPS)
    assert min(split.values()) >= 1


def test_a_total_with_too_few_steps_for_the_cascade_is_refused():
    with pytest.raises(ValueError, match="at least one"):
        scaled_steps(len(STAGE_STEPS) - 1)


def test_a_mesh_grid_edge_is_a_latent_edge_refined_out():
    assert VOXELS_PER_LATENT == 16
    assert SHAPE_GRID * VOXELS_PER_LATENT == 512
    assert REFINED_GRID * VOXELS_PER_LATENT == 1536


def test_cell_centres_of_a_fine_grid_land_where_the_coarse_grid_counts_them():
    corners = torch.tensor([[0, 0, 0, 0], [0, 511, 511, 511]], dtype=torch.int32)

    assert quantise(corners, 512, REFINED_GRID).tolist() == [[0, 0, 0, 0],
                                                             [0, 95, 95, 95]]


def test_voxels_that_share_a_coarse_cell_are_one_voxel():
    fine = torch.tensor([[0, 0, 0, 0], [0, 2, 2, 2]], dtype=torch.int32)

    assert quantise(fine, 512, REFINED_GRID).tolist() == [[0, 0, 0, 0]]


def test_a_lattice_with_no_cell_centres_is_refused():
    with pytest.raises(ValueError, match="cell centres"):
        quantise(COORDS, 512, 1)


def test_the_structure_pass_holds_a_volume_and_no_lattice():
    started = structure_pass(torch.zeros(2, 8, 16, 16, 16), 12)

    assert started.stage == "structure"
    assert started.dense and started.resolution == STRUCTURE_GRID
    with pytest.raises(ValueError, match="dense volume"):
        started.slat_now()


def test_a_shape_pass_starts_from_what_the_structure_volume_occupies():
    torch.manual_seed(0)
    latent = torch.randn(1, 4, 3, 3, 3)
    decoder = small_structure()

    started = shape_pass(latent, decoder, 4, 20, grid=6)

    assert started.stage == "shape512" and started.resolution == 6
    assert started.latents.shape == (len(cells(structure_occupancy(latent, decoder, 6))), 4)
    assert torch.equal(started.slat.coords, cells(structure_occupancy(latent, decoder, 6)))


class _NothingInside:
    """A structure codec that finds nothing anywhere inside the volume."""

    latent_channels = 4

    def __call__(self, latent: torch.Tensor) -> torch.Tensor:
        return -torch.ones(latent.shape[0], 1, 6, 6, 6)


def test_a_structure_volume_with_nothing_inside_refuses_to_start_a_shape_pass():
    with pytest.raises(ValueError, match="no lattice"):
        shape_pass(torch.zeros(1, 4, 3, 3, 3), _NothingInside(), 4, 20, grid=6)


def test_a_lattice_is_built_on_rows_of_batch_and_axes():
    with pytest.raises(ValueError, match="batch, x, y, z"):
        lattice_pass("shape512", torch.zeros(4, 3, dtype=torch.int32), 4, 2, 6)


def test_a_finer_lattice_is_the_one_the_decoder_chooses():
    torch.manual_seed(0)
    grid, rounds = 2, 1
    coords = torch.cartesian_prod(*([torch.arange(grid)] * 3)).int()
    coords = torch.cat([torch.zeros(len(coords), 1), coords], dim=1).to(torch.int32)
    slat = Slat(torch.randn(len(coords), 32), coords, grid)

    decoder = small_shape_decoder()

    refined = refine_pass(slat, decoder, 4, grid=8, times=rounds)
    by_hand = quantise(upsample_lattice(slat.rescaled("shape").lattice(), decoder, rounds),
                       grid * SUBDIVISION ** rounds, 8)

    assert refined.stage == "shape" and refined.resolution == 8
    assert torch.equal(refined.slat.coords, by_hand)
    assert len(refined.slat) > len(slat)
    assert refined.latents.dtype == torch.float32


def test_a_lattice_past_the_decoders_own_refinements_is_refused():
    torch.manual_seed(0)
    coords = torch.tensor([[0, 0, 0, 0]], dtype=torch.int32)
    slat = Slat(torch.randn(1, 32), coords, 1)

    with pytest.raises(ValueError, match="past this decoder"):
        refine_pass(slat, small_shape_decoder(), 4, grid=8, times=UPSAMPLE_ROUNDS)


def test_a_decoder_that_reads_another_lattice_is_not_asked_to_choose_one():
    torch.manual_seed(0)
    coords = torch.tensor([[0, 0, 0, 0]], dtype=torch.int32)
    slat = Slat(torch.randn(1, 32), coords, 1)

    with pytest.raises(ValueError, match="predicts no subdivisions"):
        refine_pass(slat, small_shape_decoder(pred_subdiv=False), 4, grid=8, times=1)


def test_positions_are_a_sheet_for_a_volume_and_rows_for_a_lattice():
    dense = structure_pass(torch.zeros(2, 8, 16, 16, 16), 12)
    sparse = lattice_pass("shape512", COORDS, 4, 20, 32)

    world, batch = positions(dense, torch.tensor([1.0, 1.0]))
    rows, owners = positions(sparse, torch.tensor([1.0]))

    assert world.shape == (2, 16 ** 3, 3) and batch is None
    assert rows.shape == (3, 3) and owners.tolist() == [0, 0, 1]


def test_the_solver_carries_the_rows_and_the_pass_keeps_the_lattice():
    started = lattice_pass("shape512", COORDS, 4, 20, 32)
    solved = started.with_latents(torch.ones(len(COORDS), 4))

    assert solved.stage == started.stage and solved.steps == started.steps
    assert torch.equal(solved.slat.coords, started.slat.coords)
    assert solved.slat_now().feats.mean() == 1.0
    assert isinstance(solved, Pass)

"""The passes Pixal3D runs, and what each one hands to the next."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch

from thenoise.utils.loader import parameter_dtype
from thenoise.vae.trellis2 import (SUBDIVISION, SlatDecoder, StructureDecoder,
                                   structure_occupancy, upsample_lattice)

from .project import dense_world, voxel_world
from .slat import Slat, cells

UPSAMPLE_ROUNDS = 4
VOXELS_PER_LATENT = SUBDIVISION ** UPSAMPLE_ROUNDS

STRUCTURE_GRID = 16
SHAPE_GRID = 32

REFINED_GRID = 96

STAGE_STEPS: Dict[str, int] = {"structure": 12, "shape512": 20, "shape": 12, "texture": 12}

CASCADE_STEPS = sum(STAGE_STEPS.values())

PASS_LADDER: Dict[str, str] = {"structure": "normal", "shape512": "normal",
                               "shape": "simple", "texture": "normal"}


@dataclass(frozen=True)
class Pass:
    """One sampler run: the stage answering for it, the latents it holds, the steps it gets."""

    stage: str
    steps: int
    latents: torch.Tensor
    slat: Optional[Slat] = None

    @property
    def resolution(self) -> int:
        return STRUCTURE_GRID if self.slat is None else self.slat.resolution

    @property
    def dense(self) -> bool:
        return self.slat is None

    def unfold(self, latents: torch.Tensor) -> torch.Tensor:
        """``latents`` as the rows a stage reads."""
        if self.slat is not None:
            return latents.unsqueeze(0) if latents.ndim == 2 else latents
        return latents.flatten(2).transpose(1, 2).contiguous()

    def fold(self, latents: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        """A per-row answer back in the layout ``latents`` came in, one batch entry at a time."""
        if self.slat is not None:
            return velocity.squeeze(0) if velocity.ndim == 3 else velocity
        return velocity.transpose(1, 2).reshape(latents.shape)

    def with_latents(self, latents: torch.Tensor) -> "Pass":
        """The same pass carrying what the solver left behind."""
        return Pass(stage=self.stage, steps=self.steps, latents=latents, slat=self.slat)

    def slat_now(self) -> Slat:
        if self.slat is None:
            raise ValueError(f"the {self.stage} pass answers a dense volume, not a lattice")
        return self.slat.with_feats(self.latents)


def scaled_steps(total: int, stages: Optional[Sequence[str]] = None) -> Dict[str, int]:
    """The shipped split of ``total`` over the ``stages`` being run, so a short cascade still
    spends the whole request on what it has."""
    run = tuple(STAGE_STEPS) if stages is None else tuple(stages)
    share = sum(STAGE_STEPS[stage] for stage in run)
    if total < len(run):
        raise ValueError(f"{total} steps cannot give every pass at least one")
    scaled = {stage: max(1, round(total * STAGE_STEPS[stage] / share)) for stage in run}
    while sum(scaled.values()) != total:
        heaviest = max(scaled, key=lambda stage: scaled[stage])
        scaled[heaviest] += 1 if sum(scaled.values()) < total else -1
    return scaled


def structure_pass(noise: torch.Tensor, steps: int) -> Pass:
    """The dense volume the cascade starts from."""
    if noise.ndim != 5:
        raise ValueError(f"the structure stage answers a volume per batch entry, got "
                         f"{tuple(noise.shape)}")
    return Pass(stage="structure", steps=steps, latents=noise)


def shape_pass(structure: torch.Tensor, decoder: StructureDecoder, channels: int, steps: int,
               grid: int = SHAPE_GRID, dtype: torch.dtype = torch.float32) -> Pass:
    """The lattice the structure volume occupies, as wide as the shape stage wants to be."""
    occupancy = structure_occupancy(structure, decoder, grid)
    lattice = cells(occupancy)
    if not len(lattice):
        raise ValueError("the structure volume leaves every cell outside, so the shape pass "
                         "has no lattice to sample; the structure answer is not one")
    return lattice_pass("shape512", lattice, channels, steps, grid, dtype)


def lattice_pass(stage: str, coords: torch.Tensor, channels: int, steps: int, grid: int,
                 dtype: torch.dtype = torch.float32,
                 feats: Optional[torch.Tensor] = None) -> Pass:
    """A fresh lattice of noise, or one carrying what the pass before it left."""
    if coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError(f"a lattice is built on (batch, x, y, z) rows, got "
                         f"{tuple(coords.shape)}")
    blank = (torch.randn((len(coords), channels), device=coords.device, dtype=dtype)
             if feats is None else feats)
    return Pass(stage=stage, steps=steps, latents=blank,
                slat=Slat(blank, coords.to(torch.int32), grid))


def refine_pass(slat: Slat, decoder: SlatDecoder, steps: int, grid: int = REFINED_GRID,
                dtype: torch.dtype = torch.float32, times: int = UPSAMPLE_ROUNDS) -> Pass:
    """The lattice the shape decoder's subdivision heads reach, quantised to a coarser grid."""
    with torch.no_grad():
        coords = upsample_lattice(slat.rescaled("shape").lattice(parameter_dtype(decoder)),
                                  decoder, times)
    return lattice_pass("shape", quantise(coords, slat.resolution * SUBDIVISION ** times, grid),
                        slat.channels, steps, grid, dtype)


def quantise(coords: torch.Tensor, voxels: int, grid: int) -> torch.Tensor:
    """Voxel coordinates onto a coarser lattice by cell centre, keeping each cell once."""
    if grid < 2:
        raise ValueError(f"a lattice of {grid} has no cell centres")
    spatial = ((coords[:, 1:].to(torch.float32) + 0.5) * (grid - 1) / voxels).round()
    return torch.cat([coords[:, :1], spatial.to(coords.dtype)], dim=1).unique(dim=0)


def positions(pass_: Pass, mesh_scale: torch.Tensor
              ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Where the pass's tokens are in the camera's frame, and whose object they belong to."""
    batch = pass_.latents.shape[0] if pass_.dense else None
    if pass_.dense:
        return dense_world(pass_.resolution, mesh_scale, batch, pass_.latents.device), None
    return voxel_world(pass_.slat.coords, pass_.resolution, mesh_scale)


__all__ = ["CASCADE_STEPS", "PASS_LADDER", "REFINED_GRID", "SHAPE_GRID", "STAGE_STEPS",
           "STRUCTURE_GRID", "UPSAMPLE_ROUNDS", "VOXELS_PER_LATENT", "Pass", "lattice_pass",
           "positions", "quantise", "refine_pass", "scaled_steps", "shape_pass",
           "structure_pass"]

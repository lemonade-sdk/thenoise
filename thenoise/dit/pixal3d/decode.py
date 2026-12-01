"""Reading Pixal3D's latents into meshes."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch

from thenoise.mesh.dual_grid import dual_grid_mesh
from thenoise.mesh.extract import Mesh
from thenoise.vae.sparse import SparseTensor
from thenoise.utils.loader import parameter_dtype
from thenoise.vae.trellis2 import SlatDecoder, dual_grid_fields

from .slat import Slat

logger = logging.getLogger(__name__)

BASE_COLOUR = slice(0, 3)


@dataclass
class ShapeDecode:
    """The mesh, the voxels it was cut from, and the heads that chose those voxels."""

    meshes: List[Mesh]
    lattice: SparseTensor
    subs: List[torch.Tensor]

    @property
    def resolution(self) -> int:
        """The mesh grid edge, which is sixteen times the SLAT's own."""
        return self.lattice.shape[1]


def decode_shape(slat: Slat, decoder: SlatDecoder,
                 guide_subs: Optional[Sequence[torch.Tensor]] = None) -> ShapeDecode:
    """A shape SLAT into one mesh per batch entry."""
    lattice = slat.rescaled("shape").lattice(parameter_dtype(decoder))
    with torch.no_grad():
        out, subs = decoder(lattice, guide_subs)
    vertices, crossed, split = dual_grid_fields(out.feats.float())
    meshes = dual_grid_mesh(out, vertices, crossed, split)
    logger.info("shape decode: %d voxels at %d became %d voxels at %d and %s faces", len(slat),
                slat.resolution, len(out), out.shape[1],
                f"{sum(len(m.faces) for m in meshes):,}")
    return ShapeDecode(meshes=meshes, lattice=out, subs=list(subs))


def decode_texture(slat: Slat, decoder: SlatDecoder,
                   guide_subs: Sequence[torch.Tensor]) -> torch.Tensor:
    """A texture SLAT into PBR features, one row per voxel of the lattice it was guided onto."""
    if guide_subs is None or not len(guide_subs):
        raise ValueError("the texture decoder predicts no lattice of its own; it needs the "
                         "subdivision logits the shape stage produced")
    lattice = slat.rescaled("texture").lattice(parameter_dtype(decoder))
    with torch.no_grad():
        out, _ = decoder(lattice, guide_subs)
    return out.feats


def base_colour(features: torch.Tensor) -> torch.Tensor:
    """The colour of a texture read-out, which the decoder already puts in 0…1: activating it
    again folds every picture to grey."""
    return features.float()[..., BASE_COLOUR].clamp(0.0, 1.0)


def paint(decode: ShapeDecode, features: torch.Tensor) -> List[Mesh]:
    """The meshes with a colour per vertex: a vertex is a voxel, so its row is its colour -
    which asks both decoders to have followed the same subdivisions, as they do.
    """
    if features.shape[0] != len(decode.lattice):
        raise ValueError(f"the material decoder answered on {features.shape[0]} voxels and the "
                         f"shape decoder on {len(decode.lattice)}; the colour of a vertex would "
                         f"be that of no vertex in particular")
    colours = base_colour(features)
    coords = decode.lattice.coords
    painted: List[Mesh] = []
    for position, entry in enumerate(coords[:, 0].unique()):
        mesh = decode.meshes[position]
        if mesh.is_empty:
            painted.append(mesh)          # nothing was cut, so nothing has a colour
            continue
        rows = torch.where(coords[:, 0] == entry)[0]
        painted.append(mesh.with_colors(colours[rows]))
    return painted

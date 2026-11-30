"""Reading Pixal3D's latents into meshes."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch

from thenoise.mesh.dual_grid import dual_grid_mesh
from thenoise.mesh.extract import Mesh
from thenoise.sparse import SparseTensor
from thenoise.vae.trellis2 import SlatDecoder, dual_grid_fields

from .slat import Slat

logger = logging.getLogger(__name__)

SHAPE_OUT_CHANNELS = 7
PBR_OUT_CHANNELS = 6
BASE_COLOUR = slice(0, 3)


@dataclass
class ShapeDecode:
    """The mesh, the voxels it was cut from, and the heads that chose those voxels.
    """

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


def parameter_dtype(module: torch.nn.Module, fallback: torch.dtype = torch.float32
                    ) -> torch.dtype:
    """What the decoder was loaded in, so its lattice matches without asking."""
    for parameter in module.parameters(recurse=True):
        return parameter.dtype
    return fallback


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


def pbr_from_logits(features: torch.Tensor) -> torch.Tensor:
    """A texture read-out is logits, so every channel has to be pushed back into a range."""
    return torch.sigmoid(features.float())


def paint(decode: ShapeDecode, features: torch.Tensor) -> List[Mesh]:
    """The meshes with a colour per vertex: a vertex is a voxel, so its row is its colour."""
    colours = pbr_from_logits(features)[:, BASE_COLOUR]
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

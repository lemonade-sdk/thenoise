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

#: what the shape read-out answers per voxel: dual vertex, three crossings, one split weight
SHAPE_OUT_CHANNELS = 7


@dataclass
class ShapeDecode:
    """The mesh, the voxels it was cut from, and the heads that chose those voxels.

    The lattice matters because a vertex *is* one of its voxels, so a feature read out later on
    the same voxels lands on the right vertex without any search. The subdivision logits matter
    because the texture stage decodes on the lattice the shape stage chose rather than picking
    its own.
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

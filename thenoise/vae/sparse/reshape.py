from __future__ import annotations

from typing import Optional, Tuple

import torch

from .tensor import SparseTensor


def child_offsets(factor: int, device: torch.device) -> torch.Tensor:
    """``[factor**3, 3]`` child offsets, ``x`` fastest, as their sparse subdivision numbers
    them: axis ``i`` by ``subidx // factor**i % factor``."""
    return torch.tensor([(i, j, k) for k in range(factor) for j in range(factor)
                         for i in range(factor)], device=device, dtype=torch.int32)


def channel_to_cells(dense: torch.Tensor, factor: int) -> torch.Tensor:
    """Channels into finer cells, ``z`` fastest: the reference's dense upsample permutes
    ``(0, 1, 5, 2, 6, 3, 7, 4)``, a trained-in x/z mirror of :func:`child_offsets`."""
    batch, channels, width, height, depth = dense.shape
    if channels % factor ** 3:
        raise ValueError(f"{channels} channels do not split into {factor ** 3} cells")
    return dense.reshape(batch, channels // factor ** 3, factor, factor, factor, width,
                         height, depth).permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(
        batch, channels // factor ** 3, width * factor, height * factor, depth * factor)


def subdivide(x: SparseTensor, factor: int, subdivision: Optional[torch.Tensor] = None
              ) -> Tuple[SparseTensor, torch.Tensor]:
    """Every voxel becomes ``factor**3`` of them, its channels split between them. Which
    children are born comes from ``subdivision``: one row per voxel, one cell per child.

    The second answer is the parent split row each new cell came from, an index into
    ``x.feats.reshape(M, factor**3, -1)``, which is what a residual gathers along.
    """
    voxels, channels = x.feats.shape
    if channels % factor ** 3:
        raise ValueError(f"{channels} channels do not split into {factor ** 3} cells")
    per_cell = channels // factor ** 3
    offsets = child_offsets(factor, x.device)

    if subdivision is None:
        child, parent = torch.meshgrid(torch.arange(factor ** 3, device=x.device),
                                       torch.arange(voxels, device=x.device),
                                       indexing="ij")
        child, parent = child.reshape(-1), parent.reshape(-1)
    else:
        both = subdivision.reshape(voxels, factor ** 3).nonzero(as_tuple=False)
        parent, child = both[:, 0], both[:, 1]

    coords = x.coords[parent]
    coords[:, 1:] = coords[:, 1:] * factor + offsets[child]
    grid = (x.shape[0], x.shape[1] * factor, x.shape[2] * factor, x.shape[3] * factor)
    source = parent * factor ** 3 + child
    feats = x.feats.reshape(voxels * factor ** 3, per_cell)[source]
    return SparseTensor(feats, coords, grid), source


__all__ = ["channel_to_cells", "child_offsets", "subdivide"]

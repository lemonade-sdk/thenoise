"""The SLAT: the sparse latent that passes between Pixal3D's stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence, Tuple

import torch

from thenoise.sparse import SparseTensor

SHAPE_MEAN = (0.781296, 0.018091, -0.495192, -0.558457, 1.060530, 0.093252, 1.518149, -0.933218,
              -0.732996, 2.604095, -0.118341, -2.143904, 0.495076, -2.179512, -2.130751,
              -0.996944, 0.261421, -2.217463, 1.260067, -0.150213, 3.790713, 1.481266,
              -1.046058, -1.523667, -0.059621, 2.220780, 1.621212, 0.877230, 0.567247,
              -3.175944, -3.186688, 1.578665)
SHAPE_STD = (5.972266, 4.706852, 5.445010, 5.209927, 5.320220, 4.547237, 5.020802, 5.444004,
             5.226681, 5.683095, 4.831436, 5.286469, 5.652043, 5.367606, 5.525084, 4.730578,
             4.805265, 5.124013, 5.530808, 5.619001, 5.103930, 5.417670, 5.269677, 5.547194,
             5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207, 5.347008, 5.405691)
TEXTURE_MEAN = (3.501659, 2.212398, 2.226094, 0.251093, -0.026248, -0.687364, 0.439898,
                -0.928075, 0.029398, -0.339596, -0.869527, 1.038479, -0.972385, 0.126042,
                -1.129303, 0.455149, -1.209521, 2.069067, 0.544735, 2.569128, -0.323407,
                2.293000, -1.925608, -1.217717, 1.213905, 0.971588, -0.023631, 0.106750,
                2.021786, 0.250524, -0.662387, -0.768862)
TEXTURE_STD = (2.665652, 2.743913, 2.765121, 2.595319, 3.037293, 2.291316, 2.144656, 2.911822,
               2.969419, 2.501689, 2.154811, 3.163343, 2.621215, 2.381943, 3.186697, 3.021588,
               2.295916, 3.234985, 3.233086, 2.260140, 2.874801, 2.810596, 3.292720, 2.674999,
               2.680878, 2.372054, 2.451546, 2.353556, 2.995195, 2.379849, 2.786195, 2.775190)


SPACES: Mapping[str, Tuple[Tuple[float, ...], Tuple[float, ...]]] = {
    "shape": (SHAPE_MEAN, SHAPE_STD),
    "texture": (TEXTURE_MEAN, TEXTURE_STD),
}

UP_FRAME = "y_up"


@dataclass(frozen=True)
class Slat:
    """Features per voxel, the voxel coordinates, and the grid edge those coordinates index."""

    feats: torch.Tensor
    coords: torch.Tensor
    resolution: int
    frame: str = UP_FRAME

    def __post_init__(self) -> None:
        if self.feats.ndim != 2:
            raise ValueError(f"a SLAT carries [M, C] features, got {tuple(self.feats.shape)}")
        if self.coords.ndim != 2 or self.coords.shape[1] != 4:
            raise ValueError(f"a SLAT carries [M, 4] coordinates, got {tuple(self.coords.shape)}")
        if self.coords.shape[0] != self.feats.shape[0]:
            raise ValueError(f"{self.coords.shape[0]} coordinates on {self.feats.shape[0]} "
                             f"voxels of features")
        if self.resolution < 1:
            raise ValueError(f"a grid edge of {self.resolution} holds no voxel")
        outside = self.coords[:, 1:] >= self.resolution
        if bool(outside.any()):
            raise ValueError(f"{int(outside.sum())} coordinates fall outside a grid of "
                             f"{self.resolution}")

    def __len__(self) -> int:
        return self.feats.shape[0]

    @property
    def channels(self) -> int:
        return self.feats.shape[1]

    @property
    def batches(self) -> int:
        return int(self.coords[:, 0].max()) + 1

    @property
    def lattice_shape(self) -> Tuple[int, int, int, int]:
        return (self.batches, self.resolution, self.resolution, self.resolution)

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "Slat":
        """The `{samples, coords, coord_resolution}` a stage hands on or a file holds.

        `samples` is padded to the widest batch, so the coordinates say how many of each
        batch's columns are real.
        """
        samples = record["samples"]
        if samples.ndim != 4 or samples.shape[-1] != 1:
            raise ValueError(f"a SLAT record stacks voxels as [B, C, M, 1], got "
                             f"{tuple(samples.shape)}")
        coords = torch.as_tensor(record["coords"]).to(torch.int32)
        counts = torch.bincount(coords[:, 0].long(), minlength=int(samples.shape[0]))
        taken = [samples[b, :, :int(count), 0].transpose(0, 1)
                 for b, count in enumerate(counts) if count > 0]
        return cls(feats=torch.cat(taken).contiguous(), coords=coords.contiguous(),
                   resolution=int(record["coord_resolution"]),
                   frame=str(record.get("model_frame", UP_FRAME)))

    def record(self) -> dict:
        """The same latent padded back out to `{samples, coords, coord_resolution}`."""
        batch = self.coords[:, 0].long()
        counts = torch.bincount(batch, minlength=self.batches)
        width = int(counts.max())
        samples = torch.full((self.batches, self.channels, width, 1), float("nan"),
                             dtype=self.feats.dtype)
        order = torch.argsort(batch, stable=True)
        rank = torch.empty(len(self), dtype=torch.long)
        rank[order] = (torch.arange(len(self))
                       - torch.cumsum(counts, 0).add(-counts).repeat_interleave(counts))
        samples[batch, :, rank, 0] = self.feats
        return {"samples": samples, "coords": self.coords,
                "coord_counts": counts.to(torch.int32), "coord_resolution": self.resolution,
                "type": "trellis2", "model_frame": self.frame}

    def with_feats(self, feats: torch.Tensor) -> "Slat":
        """The same voxels carrying something else."""
        return Slat(feats, self.coords, self.resolution, self.frame)

    def rescaled(self, kind: str, *, into_model_space: bool = False) -> "Slat":
        """Between the decoders' space and the DiT's; `kind` picks the constants."""
        try:
            mean, std = SPACES[kind]
        except KeyError as error:
            raise ValueError(f"no SLAT constants for {kind!r}; there are "
                             f"{', '.join(sorted(SPACES))}") from error
        if self.channels != len(std):
            raise ValueError(f"{kind} constants are per channel of {len(std)}, this latent "
                             f"carries {self.channels}")
        device, dtype = self.feats.device, self.feats.dtype
        shift = torch.tensor(mean, device=device, dtype=dtype)
        scale = torch.tensor(std, device=device, dtype=dtype)
        feats = ((self.feats - shift) / scale if into_model_space
                 else self.feats * scale + shift)
        return self.with_feats(feats)

    def lattice(self, dtype: Optional[torch.dtype] = None) -> SparseTensor:
        """The voxel set the sparse network walks."""
        return SparseTensor(self.feats if dtype is None else self.feats.to(dtype),
                            self.coords, self.lattice_shape)


def cells(occupancy: torch.Tensor) -> torch.Tensor:
    """`(batch, x, y, z)` of every cell the occupancy marks, in the order the grid unwinds."""
    if occupancy.ndim not in (4, 5):
        raise ValueError(f"occupancy is a grid per batch entry, got {occupancy.ndim} dimensions")
    grid = occupancy
    if occupancy.ndim == 5:
        if occupancy.shape[1] != 1:
            raise ValueError(f"occupancy answers one channel per grid, got {occupancy.shape[1]}")
        grid = occupancy[:, 0]
    return (grid > 0).nonzero().to(torch.int32)


__all__ = ["SHAPE_MEAN", "SHAPE_STD", "SPACES", "Slat", "TEXTURE_MEAN", "TEXTURE_STD", "UP_FRAME",
           "cells"]

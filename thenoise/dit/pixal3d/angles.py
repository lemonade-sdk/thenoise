from __future__ import annotations

import math

import torch


def grid_angles(height: int, width: int, inv_freq: torch.Tensor,
                like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cos and sin over a lattice's cell centres, each ``[height * width, 4 * inv_freq]``.

    The lattice runs -1 to 1 across cell centres, each axis carrying its own angles, tiled
    over the two halves a split-half rotation reads. Kept in fp32 and cast back to ``like``,
    since a bf16 angle is a visible error once a lattice is a hundred-odd cells wide.
    """
    across = torch.arange(0.5, height, device=like.device, dtype=torch.float32) / height
    down = torch.arange(0.5, width, device=like.device, dtype=torch.float32) / width
    coords = torch.stack(torch.meshgrid(across, down, indexing="ij"), dim=-1).flatten(0, 1)
    coords = coords * 2.0 - 1.0
    angles = (2 * math.pi * coords[:, :, None]
              * inv_freq.to(like.device)[None, None, :]).flatten(1, 2).tile(2)
    return torch.cos(angles).to(like.dtype), torch.sin(angles).to(like.dtype)


__all__ = ["grid_angles"]

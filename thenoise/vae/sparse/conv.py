from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .tensor import SparseTensor

GATHER_BYTES = 1 << 26


class SubmanifoldConv3d(nn.Module):
    """Over the support only: a tap on an empty cell reads zero, so the volume never fills out."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 dilation: int = 1, bias: bool = True,
                 device=None, dtype=None) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = ((kernel_size,) * 3 if isinstance(kernel_size, int)
                            else tuple(int(v) for v in kernel_size))
        self.dilation = dilation
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, *self.kernel_size,
                                               device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(out_channels, device=device, dtype=dtype)) \
            if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_channels * self.weight.shape[2] ** 3)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: SparseTensor) -> SparseTensor:
        return x.replace(submanifold_conv(
            x.feats, x.maps.neighbor(self.kernel_size, self.dilation), self.weight, self.bias))


def submanifold_conv(feats: torch.Tensor, neighbor: torch.Tensor,
                     weight: torch.Tensor, bias: Optional[torch.Tensor] = None
                     ) -> torch.Tensor:
    """One GEMM over every tap; ``-1`` in the map reads the spare zero row. One GEMM rather than
    one per tap so the accumulator rounds once instead of twenty-seven times.
    """
    in_channels = feats.shape[1]
    if weight.shape[1] != in_channels:
        raise ValueError(f"weight takes {weight.shape[1]} channels, lattice carries {in_channels}")
    # Rows are (tap, channel) with the tap order the map was built in: x slowest, z fastest.
    kernel = weight.permute(2, 3, 4, 1, 0).reshape(-1, weight.shape[0])
    if kernel.shape[0] != neighbor.shape[1] * in_channels:
        raise ValueError(f"weight has {weight.shape[2] ** 3} taps, map has {neighbor.shape[1]}")
    zero_row = feats.shape[0]
    padded = torch.cat([feats, feats.new_zeros((1, in_channels))])
    out = feats.new_empty((zero_row, weight.shape[0]))
    rows = max(1, GATHER_BYTES // (kernel.shape[0] * feats.element_size()))
    for start in range(0, zero_row, rows):
        stop = min(start + rows, zero_row)
        hit = neighbor[start:stop]
        index = torch.where(hit >= 0, hit, zero_row).long()
        out[start:stop] = padded[index].reshape(stop - start, -1) @ kernel
    if bias is not None:
        out += bias
    return out


__all__ = ["SubmanifoldConv3d", "submanifold_conv"]

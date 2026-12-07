from __future__ import annotations

import torch
import torch.nn as nn


class ChannelLayerNorm(nn.LayerNorm):
    """LayerNorm over the channel axis of a ``[B, C, ...]`` tensor, per position — which is
    what ``GroupNorm(1, C)`` is not, that one averaging a whole volume into one number.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        across = super().forward(x.transpose(1, -1).contiguous())
        return across.transpose(1, -1).contiguous()


__all__ = ["ChannelLayerNorm"]

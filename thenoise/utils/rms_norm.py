"""Shared RMS normalization used by the DiT models."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import AdapterSum, Dense, Factors, LoraMode


class RMSNorm(nn.Module):
    """RMS normalization with a learnable scale ``weight``, ones-initialized."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def reset_parameters(self) -> None:
        torch.nn.init.ones_(self.weight)

    @property
    def out_features(self) -> int:
        return self.dim

    def apply_lora(self, factors: Factors) -> LoraMode:
        """Take a dense addend for the norm's weight, and nothing else.

        A norm has no low-rank side: a factor pair aimed here means the LoRA wanted
        a different layer.
        """
        if not isinstance(factors, AdapterSum) or not factors.adapters or not all(
            isinstance(a, Dense) and a.weight is not None for a in factors.adapters
        ):
            raise ValueError("an RMSNorm takes dense weight addends only")
        factors.patch(self)
        return LoraMode.BAKED_PATCH

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), eps=self.eps, weight=self.weight)


__all__ = ["RMSNorm"]

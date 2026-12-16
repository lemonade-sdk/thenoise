"""Shared RMS normalization used by the DiT models."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import AdapterSum, Dense, LoraMode, Replacement
from .safetensors import restore_plain_layer


class RMSNorm(nn.Module):
    """RMS normalization with a learnable scale ``weight``, ones-initialized."""

    #: A norm has no low-rank side: only adapters that state its weight apply.
    lora_kinds = (Dense, Replacement)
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

    def apply_lora(self, factors: AdapterSum) -> LoraMode:
        """Carry a dense addend or stated weight on the norm's scale.

        Both state the scale, so both are copied in and undone by reload.
        """
        factors.patch(self)
        return LoraMode.RELOADED

    def undo_lora(self, checkpoint, raw_key) -> None:
        """Undo a baked adapter by reloading this norm's originals from the checkpoint."""
        if not checkpoint or not raw_key:
            raise RuntimeError(
                "cannot undo a baked patch: no checkpoint was recorded behind this"
                " layer, so it has no originals to reload")
        restore_plain_layer(self, checkpoint, raw_key)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), eps=self.eps, weight=self.weight)


__all__ = ["RMSNorm"]

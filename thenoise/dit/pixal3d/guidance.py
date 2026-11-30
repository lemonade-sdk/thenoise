"""How loudly the picture is allowed to speak, and for how long."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from thenoise.utils.math import time_shift

SPREAD_EPS = 1e-8


@dataclass(frozen=True)
class Guidance:
    """CFG above ``quiet``'s sigma, conditional below; ``rescale`` a ``RescaleCFG`` weight."""

    cfg: float
    rescale: Optional[float] = None
    quiet: float = 0.0

    def threshold(self, shift: float) -> float:
        """Where the workflow's ``quiet`` percent of a run falls on a ladder shifted by ``shift``."""
        if self.quiet <= 0.0:
            return 0.0
        return time_shift(1.0 - self.quiet, shift)

    def scale(self, sigma: float, shift: float) -> float:
        """The guidance in force at ``sigma``: conditional once it falls to the threshold."""
        return 1.0 if float(sigma) <= self.threshold(shift) else self.cfg

    def combine(self, latents: torch.Tensor, guided: torch.Tensor,
                unguided: Optional[torch.Tensor], sigma: torch.Tensor,
                scale: float) -> torch.Tensor:
        """Two velocities into one, under the ``scale`` that step answers to."""
        if scale == 1.0 or unguided is None:
            return guided
        # A run's last step lands on sigma 0 but is never denoised, so this divides safely.
        step = sigma.reshape(-1, *([1] * (latents.ndim - 1))).to(latents.dtype)
        x0 = latents - step * guided
        plain = x0 + (scale - 1.0) * (x0 - (latents - step * unguided))
        if self.rescale is None:
            return (latents - plain) / step
        return (latents - _rescaled(x0, plain, self.rescale)) / step


def _rescaled(conditional: torch.Tensor, guided: torch.Tensor,
              multiplier: float) -> torch.Tensor:
    """The guided answer, its spread brought back to the conditional one per sample."""
    dims: Tuple[int, ...] = tuple(range(1, guided.ndim))
    spread = (conditional.std(dim=dims, keepdim=True)
              / guided.std(dim=dims, keepdim=True).clamp(min=SPREAD_EPS))
    return multiplier * (guided * spread) + (1.0 - multiplier) * guided



#: What the shipped workflow drives each stage with, in cascade order.
STAGE_GUIDANCE: Dict[str, Guidance] = {
    "structure": Guidance(cfg=7.5, rescale=0.7, quiet=0.667),
    "shape512": Guidance(cfg=7.5, rescale=0.5, quiet=0.769),
    "shape": Guidance(cfg=7.5, rescale=0.5, quiet=0.769),
    "texture": Guidance(cfg=1.0),
}


__all__ = ["SPREAD_EPS", "STAGE_GUIDANCE", "Guidance"]

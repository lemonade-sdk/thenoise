"""How loudly the picture is allowed to speak, and for how long."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

SPREAD_EPS = 1e-8


@dataclass(frozen=True)
class Guidance:
    """CFG ``cfg`` until ``quiet`` of the run has passed, then plain conditional; the guided
    answer's spread is scaled back by ``rescale``."""

    cfg: float
    rescale: float = 1.0
    quiet: float = 0.0

    def scale(self, progress: float) -> float:
        """The guidance in force at ``progress``, which runs 0 at noise and 1 at the object."""
        return 1.0 if progress >= self.quiet else self.cfg

    def combine(self, latents: torch.Tensor, guided: torch.Tensor,
                unguided: Optional[torch.Tensor], sigma: torch.Tensor,
                progress: float) -> torch.Tensor:
        """Two velocities into one, on the ``progress``-th part of the run."""
        scale = self.scale(progress)
        if scale == 1.0 or unguided is None:
            return guided
        # A run's last step lands on sigma 0 but is never denoised, so this divides safely.
        step = sigma.reshape(-1, *([1] * (latents.ndim - 1))).to(latents.dtype)
        x0 = latents - step * guided
        plain = x0 + (scale - 1.0) * (x0 - (latents - step * unguided))
        if self.rescale == 1.0:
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


def quiet_at(step: int, steps: int) -> float:
    """How far through the run step ``step`` of ``steps`` is."""
    return step / max(steps, 1)


__all__ = ["SPREAD_EPS", "STAGE_GUIDANCE", "Guidance", "quiet_at"]

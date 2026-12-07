"""Fibo 2.0 sampling helpers.

One static flow shift over a uniform timestep grid: ``linspace(1, 0, steps + 1)``
through :data:`SHIFT`. Every step is an Euler step of the flow ODE, so the DiT's raw
output is the velocity the shared sampler integrates.
"""
from __future__ import annotations

import math
from typing import Union

import torch

#: The shift the Edit Turbo ships, stated as the release states it: a **μ**, because Fibo 2
#: is sampled in the exponential form — ComfyUI types it ``ModelType.FLUX``. Read in the
#: linear form the same 1.15 is a far weaker ladder.
MU = 1.15

#: :data:`MU` in this repo's linear parameterisation, which is what the wire carries.
SHIFT = math.exp(MU)


def shift(sigma: Union[float, torch.Tensor], flow_shift: float = SHIFT
          ) -> Union[float, torch.Tensor]:
    """The model's own sigma for a uniform-grid ``sigma``."""
    return flow_shift * sigma / (1 + (flow_shift - 1) * sigma)


def get_sigmas(steps: int, device: torch.device,
               flow_shift: float = SHIFT) -> torch.Tensor:
    """``steps + 1`` timesteps from 1 -> 0, uniformly spaced then shifted."""
    return shift(torch.linspace(1.0, 0.0, steps + 1, device=device), flow_shift)


__all__ = ["MU", "SHIFT", "get_sigmas", "shift"]

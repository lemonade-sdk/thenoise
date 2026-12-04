"""Qwen-Image flow-matching schedule (dynamic shift).

Ported from kohya-ss/musubi-tuner's ``qwen_image/qwen_image_utils.py``. Only the
sigma schedule is needed here; the adapter's ``schedule()`` builds the project
``Step`` list from it.
"""
from __future__ import annotations

import math
from typing import List

import torch

from thenoise.utils.math import calculate_shift, generalized_time_shift


def get_sigmas(steps: int, image_seq_len: int, mu: float) -> torch.Tensor:
    """Return the flow timesteps (sigmas in ``[0, 1]``) for ``steps`` denoise steps."""
    sigmas = torch.linspace(1.0, 1.0 / steps, steps)
    sigmas = generalized_time_shift(sigmas, mu, 1.0)
    # Stretch to terminate at the configured shift_terminal (0.02). With one step the
    # last sigma is already 1.0, so the stretch would divide by zero.
    one_minus_z = 1 - sigmas
    if one_minus_z[-1] > 0:
        scale_factor = one_minus_z[-1] / (1 - 0.02)
        sigmas = 1 - one_minus_z / scale_factor
    return sigmas


def compute_mu(image_seq_len: int) -> float:
    return calculate_shift(image_seq_len)


def get_schedule(steps: int, image_seq_len: int,
                 flow_shift: float | None = None) -> List[torch.Tensor]:
    """Return ``steps+1`` flow timesteps in ``[0, 1]`` (the last is the terminal 0).

    ``flow_shift`` pins the shift the token count would otherwise derive; the wire field
    is linear, so it enters as its logarithm.
    """
    mu = compute_mu(image_seq_len) if flow_shift is None else math.log(flow_shift)
    sigmas = get_sigmas(steps, image_seq_len, mu)
    return [sigmas[i] for i in range(steps)] + [torch.zeros((), dtype=sigmas.dtype)]


__all__ = ["get_schedule", "compute_mu", "get_sigmas"]

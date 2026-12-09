"""Ideogram 4.6's ladder: a logit-normal over the step index, moved by resolution.

Upstream (``ideogram4/scheduler.py``) integrates in the x0 weight ``a`` — pure noise at
``a = 0``, clean at ``a = 1``, one Euler step ``z += v * da`` — while every scheduler here
walks the flow timestep ``t = 1 - a`` and integrates ``x -= delta * v``. Inverted, their
ladder is

    t_k = sigmoid(mu_res - std * ndtri(k / steps)),  k = 0 .. steps

with ``mu_res = mu + alpha * log(pixels / KNOWN_SIDE**2)``.
"""

from __future__ import annotations

import math

import torch

#: The released preset — ``V4_6_TURBO_12`` — is twelve steps of these settings.
MU = 1.25
STD = 2.25
ALPHA = 0.25

#: ``MU`` is stated for a canvas of this side squared.
KNOWN_SIDE = 512

#: Upstream's clamp on its x0 weight, in logSNR. A weight of ``sigmoid(logsnr / 2)`` is
#: the flow timestep's own end of the ladder.
LOGSNR_MIN = -15.0
LOGSNR_MAX = 18.0


def _flow_end(logsnr: float) -> float:
    """The flow timestep upstream's x0 weight reaches at this logSNR."""
    return 1.0 / (1.0 + math.exp(-0.5 * logsnr))


def get_schedule(
    steps: int,
    width: int,
    height: int,
    *,
    mu: float = MU,
    std: float = STD,
    alpha: float = ALPHA,
) -> list[float]:
    """``steps + 1`` flow timesteps, from the noisiest rung the checkpoint knows to clean.

    ``mu`` is read as the release reads its own: the value stated at :data:`KNOWN_SIDE`,
    plus this canvas's resolution term. A caller honouring a requested shift passes its
    logarithm, since shifting the ladder linearly is additive here.
    """
    centre = mu + alpha * math.log((width * height) / (KNOWN_SIDE * KNOWN_SIDE))
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    # ndtri at the two ends is ±inf, and sigmoid maps those to 1 and 0.
    rungs = torch.sigmoid(centre - std * torch.special.ndtri(u))
    rungs = rungs.clamp(_flow_end(LOGSNR_MIN), _flow_end(LOGSNR_MAX)).tolist()
    # The first rung stays where the clamp put it: that is the logSNR bound the checkpoint
    # has training density inside.
    rungs[-1] = 0.0
    return rungs


__all__ = [
    "ALPHA",
    "KNOWN_SIDE",
    "LOGSNR_MAX",
    "LOGSNR_MIN",
    "MU",
    "STD",
    "get_schedule",
]

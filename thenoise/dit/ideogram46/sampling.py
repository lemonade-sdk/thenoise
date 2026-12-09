"""Ideogram 4.6's ladder: a logit-normal over the step index, moved by resolution.

Upstream (``ideogram4/scheduler.py``) integrates in the x0 weight ``a`` — pure noise at
``a = 0``, clean at ``a = 1``, one Euler step ``z += v * da`` — while every scheduler here
walks the flow timestep ``t = 1 - a`` downwards and the shared solver integrates
``x -= delta * v``. Inverted, their ladder is

    t_k = sigmoid(mu_res - std * ndtri(k / steps)),  k = 0 .. steps

with ``mu_res`` the released ``mu`` moved by ``alpha * log(pixels / KNOWN_SIDE**2)``, as
upstream's resolution-aware schedule does. Every rung is theirs, except the last: see
:func:`get_schedule`.
"""

from __future__ import annotations

import math

import torch

#: The released preset — ``V4_6_TURBO_12`` — is twelve steps of these settings.
MU = 1.25
STD = 2.25
ALPHA = 0.25

#: ``MU`` is stated for a canvas of this side squared; the resolution term scales pixels
#: against it.
KNOWN_SIDE = 512

#: Upstream clamps its x0 weight inside these logSNR bounds. A weight of ``sigmoid(logsnr
#: / 2)`` is the flow timestep's own end of the ladder, so the pair says how far short of
#: 1 a run starts and how far above 0 it stops.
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

    ``mu`` is read the way the release reads its own: as the value stated at
    :data:`KNOWN_SIDE`, to which this canvas's pixels then contribute the resolution
    term. Since a linear shift of the whole ladder is an additive change of ``mu``, a
    caller honouring a requested shift passes it in as its logarithm.
    """
    centre = mu + alpha * math.log((width * height) / (KNOWN_SIDE * KNOWN_SIDE))
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    # ndtri at the two ends is ±inf, and sigmoid maps those to 1 and 0.
    rungs = torch.sigmoid(centre - std * torch.special.ndtri(u))
    rungs = rungs.clamp(_flow_end(LOGSNR_MIN), _flow_end(LOGSNR_MAX)).tolist()
    # The first rung stays where the clamp put it (0.999877 at the released preset): it
    # is the logSNR bound the checkpoint has training density inside, ComfyUI's
    # ``Ideogram4Scheduler`` keeps it exactly, and the state a run starts from is
    # unit-variance noise either way. The last rung is not kept — ComfyUI's own scheduler
    # overwrites it for the same reason ("clamp leaves ~6e-4; force full denoise"), the
    # alternative being a sample with that much noise still in it when the decoder is
    # handed it. The step that would have ended there takes it home instead.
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

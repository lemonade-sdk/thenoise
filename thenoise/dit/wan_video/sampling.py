"""Wan 2.2's flow schedule: sigmas shifted by whatever the run asked for."""
from __future__ import annotations

from thenoise.utils.math import time_shift


def get_sigmas(steps: int, *, shift: float) -> list[float]:
    return [time_shift(1 - i / steps, shift) for i in range(steps)] + [0.0]


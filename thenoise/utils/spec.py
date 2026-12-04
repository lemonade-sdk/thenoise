"""What every medium's request spec repeats.

A spec is what arrives off the wire before the model has been asked anything: field
shapes the same in each medium, the seed rule, the sigma ladder, and the merge with the
model's defaults that is the whole of ``request → checkpoint marker → model default``.
"""
from __future__ import annotations

import logging
import math
import secrets
from typing import Annotated, Any, Callable, Mapping, Sequence

from pydantic import AfterValidator, BaseModel, Field

logger = logging.getLogger(__name__)

Positive = Annotated[int, Field(gt=0)]
PositiveFinite = Annotated[float, Field(gt=0, allow_inf_nan=False)]
#: A picture as it was sent, before anything has tried to read it.
Picture = Annotated[bytes, Field(min_length=1)]


def _seed_in_generator_range(value: int | None) -> int | None:
    # torch's generator takes a signed 64-bit value; a wider one is refused rather
    # than wrapped into a different run than the caller asked for.
    if value is not None and not -(2**63) <= value < 2**64:
        raise ValueError("seed is outside torch.Generator's supported range")
    return value


#: A seed, checked on the way in. ``None`` and -1 both ask for a random one, which is
#: drawn at resolve time rather than here so a rejected request draws nothing.
Seed = Annotated[int | None, AfterValidator(_seed_in_generator_range)]


def resolve_seed(value: int | None) -> int:
    """The seed a run draws on: an unset one, or -1, asks for a random one."""
    return secrets.randbits(32) if value is None or value == -1 else value


def prefer(spec: BaseModel, defaults: Mapping[str, Any]) -> Callable[..., Any]:
    """``pref(key)`` answers a request field, or the model's default when it was unset.

    A spec field is ``None`` exactly where the request said nothing, and an unset
    default is a bug rather than a ``None`` to pass on, so this looks the key up.
    ``default_key`` reads a default under another name than the field's.
    """

    def pref(key: str, default_key: str | None = None) -> Any:
        value = getattr(spec, key)
        return defaults[default_key or key] if value is None else value

    return pref


def normalize_sigmas(values: Sequence[float] | None) -> tuple[float, ...] | None:
    """Validate a sigma grid, returning the full grid (terminal 0 included).

    ``None`` and ``[]`` both mean "no grid": the model's own schedule runs. The trailing
    0.0 is implied, so ``len(grid) - 1`` is the step count. Strictly decreasing keeps the
    ER-SDE solver's ``logit(sigma)`` and ``1/(1-sigma)`` finite.
    """
    if values is None:
        return None
    try:
        grid = [float(s) for s in values]
    except (TypeError, ValueError):
        raise ValueError("sigmas must be a list of numbers") from None
    if not grid:
        return None
    for s in grid:
        if not math.isfinite(s) or not 0.0 <= s <= 1.0:
            raise ValueError(f"sigmas must be finite values in [0.0, 1.0], got {s!r}")
    if any(a <= b for a, b in zip(grid, grid[1:])):
        raise ValueError(f"sigmas must be strictly decreasing, got {grid}")
    if grid[-1] != 0.0:
        grid.append(0.0)
    if len(grid) < 2:
        raise ValueError("sigmas must contain at least one value above 0.0")
    return tuple(grid)


def check_flow_shift(value: Any) -> Any:
    """A requested shift is a positive finite number or absent: the shift maps divide by it."""
    if value is not None and (not isinstance(value, (int, float))
                              or not math.isfinite(value) or value <= 0):
        raise ValueError("flow_shift must be finite and positive")
    return value


def resolve_ladder(spec: BaseModel, pref: Callable[..., Any],
                   rivals: Sequence[str] = ()) -> tuple[tuple[float, ...] | None, int]:
    """The grid a run walks, and the step count that follows it.

    A grid settles "how long" rather than sitting beside ``steps``: the count is
    ``len(grid) - 1`` and everything downstream — progress totals, cache keys, the record —
    reads that one number.

    Which source brought the grid decides what gives way. A marker's grid steps aside when
    the request asks its own question about the ladder, because being asked beats being
    defaulted. The request's own grid wins over ``steps``, loudly, since the request is what
    contradicts itself, and beside a ``rival`` — ``flow_shift`` on a clip — it is refused:
    two answers to one question read differently to each reader. A model's own shift is not
    a second answer, only the ladder the grid replaces.
    """
    grid = normalize_sigmas(pref("sigmas"))
    steps = pref("steps")
    if grid is None:
        return None, steps

    count = len(grid) - 1
    rival = next((one for one in rivals if getattr(spec, one) is not None), None)
    if spec.sigmas is not None:
        if rival is not None:
            raise ValueError(
                f"sigmas and {rival} are two answers to what ladder to walk: "
                "send one of them")
        if spec.steps is not None and spec.steps != count:
            logger.warning("sigmas=%s overrides steps=%s: running %d steps",
                           grid, spec.steps, count)
        return grid, count
    if rival is not None or (spec.steps is not None and spec.steps != count):
        logger.info("%s drops the inherited %d-step sigma grid: running the "
                    "model schedule", rival or f"steps={spec.steps}", count)
        return None, steps
    return grid, count


__all__ = ["Picture", "Positive", "PositiveFinite", "Seed", "normalize_sigmas",
           "prefer", "resolve_ladder", "resolve_seed"]

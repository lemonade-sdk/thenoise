"""The recipe for the pass that cleans an upscaled latent.

A latent transform hands back a bigger latent that was never denoised at its own
resolution; the refine re-noises it to a low sigma and walks it back down to zero through
the model's own DiT. How far to re-noise and how to descend belong to the release, not to
the pipeline, which is why this is a value a model declares rather than a pair of
constants the pipeline reads on its behalf.

One shape covers both kinds in the tree: two points ``(σ, 0.0)`` for a uniform descent, a
release's published tail — LTX's ``REFINE_GRID`` — for a shaped one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from thenoise.samplers import Step, sigma_ladder, sigma_steps


@dataclass(frozen=True)
class Refine:
    """A ladder of sigmas and the number of solver steps that walk it."""

    #: Descending, ending on 0.0. Its first entry is the level to re-noise to.
    ladder: tuple[float, ...]
    #: None = the ladder's own span. 0 opts the model out of the pass.
    steps: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "ladder", tuple(float(s) for s in self.ladder))
        if len(self.ladder) < 2:
            raise ValueError(f"a refine ladder needs a level and a 0.0, got {self.ladder}")
        if self.ladder[-1] != 0.0 or any(a <= b for a, b in zip(self.ladder, self.ladder[1:])):
            raise ValueError(f"a refine ladder must descend to 0.0, got {self.ladder}")
        if self.steps is not None and self.steps < 0:
            raise ValueError(f"refine steps cannot be negative, got {self.steps}")

    @property
    def sigma(self) -> float:
        """The level a clean latent is re-noised to."""
        return self.ladder[0]

    @property
    def count(self) -> int:
        """Solver steps the pass runs; zero means the model keeps the raw transformed latent."""
        return len(self.ladder) - 1 if self.steps is None else self.steps

    def grid(self) -> list[float]:
        """The sigmas walked, ending on ``0.0``: the ladder resampled to :attr:`count`.

        Floats rather than ``Step`` tensors because re-noising consumes a sigma directly,
        and a grid rounded through the model's dtype would make the noise scaling depend
        on whether the run is bf16.
        """
        return sigma_ladder(self.ladder, self.count)

    def schedule(self, device: str, dtype) -> list[Step]:
        """One :class:`~thenoise.samplers.Step` per rung, in the model's device and dtype."""
        return sigma_steps(self.grid(), device, dtype)

    def describe(self) -> Dict[str, int]:
        """Keyed by the names a caller sets to ask for the cleaning."""
        return {"steps": self.count, "denoise": self.sigma}

    def with_request(self, *, steps: Optional[int] = None,
                     denoise: Optional[float] = None) -> "Refine":
        """This recipe as a request sized it, unset knobs leaving it alone. ``denoise``
        re-anchors the ladder and leaves a shaped one its own tail; a request to re-noise
        by nothing is the same decline as ``steps=0``, not a ladder of zeroes.
        """
        if denoise == 0.0:
            steps = 0
        if steps is None and denoise is None:
            return self
        return Refine(
            ladder=self.ladder if denoise is None else (denoise, *self.ladder[1:]),
            steps=self.steps if steps is None else steps,
        )


#: One step down from a quarter noise.
DEFAULT_REFINE = Refine(ladder=(0.25, 0.0))


__all__ = ["Refine", "DEFAULT_REFINE"]

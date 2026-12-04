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

import dataclasses
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

from thenoise.samplers import Step, sigma_ladder, sigma_steps


@dataclass(frozen=True)
class Refine:
    """A ladder of sigmas and the number of solver steps that walk it."""

    #: Descending, ending on 0.0. Its first entry is the level to re-noise to.
    ladder: tuple[float, ...]
    #: None = the ladder's own span. 0 opts the model out of the pass.
    steps: int | None = None
    #: This fraction of the main run's steps, for a release whose recipe is a share of its
    #: published ladder rather than a count (LTX: three of eight intervals). Not with
    #: ``steps``: a recipe answering "how long" twice reads differently to each reader.
    share: float | None = None
    #: The refine's noise is drawn away from the run's seed, so a clip's endpoints and its
    #: cleaning are not the same draw. LTX: +5.
    seed_offset: int = 0
    #: None = inherit the run's solver. :data:`DEFAULT_REFINE` names ``"euler"``, which is
    #: what a cleaning of this strength is walked with here.
    sampler: str | None = None
    #: The ladder is a caller's grid rather than the release's, which is what
    #: :meth:`describe` records: resampled to the same length, the two look identical.
    verbatim: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "ladder", tuple(float(s) for s in self.ladder))
        if len(self.ladder) < 2:
            raise ValueError(f"a refine ladder needs a level and a 0.0, got {self.ladder}")
        if self.ladder[-1] != 0.0 or any(a <= b for a, b in zip(self.ladder, self.ladder[1:])):
            raise ValueError(f"a refine ladder must descend to 0.0, got {self.ladder}")
        if self.steps is not None and self.steps < 0:
            raise ValueError(f"refine steps cannot be negative, got {self.steps}")
        if self.share is not None:
            if self.steps is not None:
                raise ValueError(
                    f"a refine of {self.share} the run's steps cannot also state {self.steps}")
            if not 0.0 < self.share <= 1.0:
                raise ValueError(f"a refine share is a fraction of the run, got {self.share}")

    @property
    def sigma(self) -> float:
        """The level a clean latent is re-noised to."""
        return self.ladder[0]

    @property
    def count(self) -> int:
        """The length this recipe states for itself: ``steps``, else the ladder's span.

        A ``share`` is a rule about a run, so it has no answer here: :meth:`steps_for`.
        """
        if self.share is not None:
            raise ValueError(
                "a refine whose length is a share of the run has to be resolved against "
                "one: steps_for(main_steps) or resolved(main_steps)")
        return len(self.ladder) - 1 if self.steps is None else self.steps

    def steps_for(self, main_steps: int) -> int:
        """How long the pass is: an explicit count, else ``share`` of the main run rounded
        to at least one step, else the ladder's own span. 0 means no cleaning at all.
        """
        if self.share is None:
            return self.count
        return max(1, round(main_steps * self.share))

    def resolved(self, main_steps: int) -> "Refine":
        """This recipe with a length stated on it, which is what a plan and a record owe:
        a rule about a run is not something a finished job can be read back from.
        """
        if self.share is None:
            return self
        return dataclasses.replace(self, steps=self.steps_for(main_steps), share=None)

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

    def describe(self) -> Dict[str, object]:
        """Keyed by the names a caller sets to ask for the cleaning — or by the grid, when a
        caller wrote one: ``steps`` and ``denoise`` are both derivable from it.
        """
        if self.verbatim:
            return {"sigmas": list(self.ladder)}
        return {"steps": self.count, "denoise": self.sigma}

    def with_request(self, *, steps: Optional[int] = None,
                     denoise: Optional[float] = None,
                     sigmas: Optional[Sequence[float]] = None) -> "Refine":
        """This recipe as a request sized it, unset knobs leaving it alone. ``denoise``
        re-anchors the ladder and leaves a shaped one its own tail; a request to re-noise
        by nothing is the same decline as ``steps=0``, not a ladder of zeroes.

        A grid is the tail verbatim — its first rung the level, its length the count — so it
        is refused beside either knob and ends the recipe's ``share``. It arrives normalized:
        descending, ending on ``0.0``.
        """
        if sigmas is not None:
            rival = "refine_steps" if steps is not None else "refine_denoise"
            if steps is not None or denoise is not None:
                raise ValueError(
                    f"refine_sigmas and {rival} are two answers to how the cleaning runs: "
                    "send one of them")
            return dataclasses.replace(self, ladder=tuple(sigmas),
                                       steps=len(sigmas) - 1, share=None,
                                       verbatim=True)
        if denoise == 0.0:
            steps = 0
        if steps is None and denoise is None:
            return self
        return dataclasses.replace(
            self,
            ladder=self.ladder if denoise is None else (denoise, *self.ladder[1:]),
            steps=self.count if steps is None else steps,
            share=None,
        )


#: One step down from a quarter noise, on a solver named so that a run choosing UniPC for
#: its main ladder does not choose it here too.
DEFAULT_REFINE = Refine(ladder=(0.25, 0.0), sampler="euler")


__all__ = ["Refine", "DEFAULT_REFINE"]

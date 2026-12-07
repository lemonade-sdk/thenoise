"""The passes between the DiT's latent and the file on disk.

The list is *derived*: each pass contributes the gain its weights were made for, so
nothing a caller asks can disagree with what runs. ``plan_upscale`` is pure, torch-free
and run before a weight is staged, and what it returns is the whole of what a job echoes
and a PNG records about the upscale.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from thenoise.utils.spec import normalize_sigmas

from .recipe import Refine

if TYPE_CHECKING:  # pragma: no cover - only for annotations
    from .spec import UpscalerSpec

#: A transform of the latent, run before the decode.
LATENT = "latent"
#: A transform of the pixels, run after it.
PIXEL = "pixel"


@dataclass(frozen=True)
class Pass:
    """One transform in a plan, and what cleans it afterwards if anything must."""

    #: :data:`LATENT` or :data:`PIXEL`: which side of the decode it runs on.
    domain: str
    name: str
    scale: int
    #: What cleans the grown latent, ``None`` after the decode where no DiT is left.
    refine: Optional[Refine] = None
    #: Components the transform holds while it runs, named by its strategy. Placement
    #: rather than a fact about the file, so ``describe`` leaves them out.
    roles: Tuple[str, ...] = ()

    def describe(self) -> Dict[str, object]:
        """The pass as a record, keyed by the names a caller sets to ask for it --
        ``refine`` null rather than absent on a pixel pass, so one reader fits both
        domains.
        """
        return {
            "domain": self.domain, "name": self.name, "scale": self.scale,
            "refine": self.refine.describe() if self.refine is not None else None,
        }


@dataclass(frozen=True)
class UpscalePlan:
    """Every pass a run will make, and the two canvases that frame it.

    Hashable, tuple of passes included, so a cache key can hold the pre-decode half.
    """

    #: What the DiT samples -- what ``(width, height)`` has always meant on a request --
    #: and what the file will hold: the first times the product of the passes.
    sampled: Tuple[int, int]
    delivered: Tuple[int, int]
    passes: Tuple[Pass, ...] = ()

    @property
    def pre_decode(self) -> Tuple[Pass, ...]:
        """The latent passes, in order: the half a decoded latent is cached against."""
        return tuple(p for p in self.passes if p.domain == LATENT)

    @property
    def post_decode(self) -> Tuple[Pass, ...]:
        return tuple(p for p in self.passes if p.domain != LATENT)

    @property
    def upscaled(self) -> bool:
        return bool(self.passes)

    def describe(self) -> Dict[str, object]:
        """The plan as a record: what a job echoes and a PNG chunk carries."""
        return {
            "passes": [p.describe() for p in self.passes],
            "sampled": list(self.sampled),
            "delivered": list(self.delivered),
        }


def plan_upscale(
    *,
    model: str,
    sampled: Tuple[int, int],
    spec: Optional[UpscalerSpec] = None,
    upscale: Optional[bool] = None,
    refine_steps: Optional[int] = None,
    refine_denoise: Optional[float] = None,
    refine_sigmas: Optional[Sequence[float]] = None,
    pixel_upscaler: Optional[str] = None,
    pixel_scale: int = 0,
    main_steps: int = 0,
) -> UpscalePlan:
    """The pass list a request resolves to, or a refusal that says why.

    ``spec`` is the model's declaration or ``None``, ``pixel_scale`` the native scale read
    off the named pixel net's file, ``0`` when there is no net. ``main_steps`` sizes a
    recipe whose length is a share of the run; a model whose recipe states its own count
    never reads it, and neither does a request that wrote the tail out.
    """
    grid = normalize_sigmas(refine_sigmas)
    asked_refine = (refine_steps is not None or refine_denoise is not None
                    or grid is not None)
    if upscale is False and asked_refine:
        raise ValueError(
            "refine_steps, refine_denoise and refine_sigmas size the latent pass, which "
            "this request declined with upscale: false"
        )
    # Unstated is the declaration's answer, not the caller's; and sizing the cleaning
    # is asking for the thing being cleaned.
    latent = ((spec is not None and spec.default) or asked_refine
              if upscale is None else upscale)
    if latent and spec is None:
        raise ValueError(f"model '{model}' has no latent upscale pass to run")

    passes: List[Pass] = []
    if latent:  # refused above if the model has no pass to give
        recipe = spec.refine.resolved(main_steps).with_request(
            steps=refine_steps, denoise=refine_denoise, sigmas=grid)
        passes.append(spec.as_pass(recipe))
    if pixel_upscaler and pixel_scale > 0:
        passes.append(Pass(PIXEL, pixel_upscaler, pixel_scale))

    gain = 1
    for passed in passes:
        gain *= passed.scale
    return UpscalePlan(sampled=sampled,
                       delivered=(sampled[0] * gain, sampled[1] * gain),
                       passes=tuple(passes))


__all__ = ["LATENT", "PIXEL", "Pass", "UpscalePlan", "plan_upscale"]

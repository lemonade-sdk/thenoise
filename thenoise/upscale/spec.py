"""What an adapter declares about the latent pass it can run: a transform, what it is
worth, and what cleans it afterwards. None of it needs a weight, a device or a model,
which is what lets ``resolve`` and ``/health`` answer what an upscale costs before
anybody has paid for one.

Usage:
    class Flux2DevModel(PixelModel):
        LATENT_UPSCALE = UpscalerSpec("sesqui:flux2")
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, Optional, Tuple

from .base import UPSCALER_ROLE, LatentUpscaler
from .plan import LATENT, Pass
from .qwen21_transcode import Qwen21TranscodeUpscaler
from .recipe import DEFAULT_REFINE, Refine
from .sesqui import SesquiLSRUpscaler, _UPSCALER_FORMATS
from .vae_pixel import VAEPixelUpscaler

if TYPE_CHECKING:  # pragma: no cover - only for annotations
    from thenoise.models.pixel_base import PixelModel


@dataclass(frozen=True)
class Strategy:
    """A latent transform an adapter can name, and what it is worth by construction."""

    #: ``None`` where the transform grows a latent by whatever it is told.
    scale: Optional[int]

    build: Callable[[PixelModel, "UpscalerSpec"], LatentUpscaler]

    #: The roles the built transform owns. The strategy names them because it is the one
    #: building the weights; the transform offers them under the same names.
    roles: Tuple[str, ...] = ()


def _sesqui(format_name: str) -> Callable[["PixelModel", "UpscalerSpec"], LatentUpscaler]:
    def build(model: "PixelModel", spec: "UpscalerSpec") -> LatentUpscaler:
        return SesquiLSRUpscaler(format_name, device=model.device, dtype=model.dtype)

    return build


# Sesqui's head pixel-shuffles 2x whatever format it was trained on.
STRATEGIES: Dict[str, Strategy] = {
    **{f"sesqui:{fmt}": Strategy(SesquiLSRUpscaler.scale, _sesqui(fmt),
                                 roles=(UPSCALER_ROLE,))
       for fmt in _UPSCALER_FORMATS},
    # Named for the VAE it is conditioned on, and for nothing else: calling it
    # ``sesqui:qwen21`` would promise the super-resolution net where this is a transcode
    # bridge. The gain is 2x either way, fixed by the two interpolate calls inside.
    "qwen21:transcode": Strategy(
        Qwen21TranscodeUpscaler.scale,
        lambda model, spec: Qwen21TranscodeUpscaler(
            model.vae, device=model.device, dtype=model.dtype),
        roles=(UPSCALER_ROLE,)),
    # The gain is the model's own compression ratio, so a spec naming it states one.
    "vae-round-trip": Strategy(
        None,
        lambda model, spec: VAEPixelUpscaler(model.vae, scale=spec.scale)),
}


@dataclass(frozen=True)
class UpscalerSpec:
    """A latent pass, declared. Frozen and hashable, so the decode cache key can hold
    the pass whole rather than the numbers describing it."""

    #: A name in :data:`STRATEGIES`.
    strategy: str

    #: What the pass grows a latent by; ``None`` takes the strategy's answer. Stating
    #: one checks the strategy rather than overriding it, and checking at construction
    #: is the point: a spec is a class attribute, so a wrong one breaks the adapter at
    #: import instead of a generation partway through a paid run.
    scale: Optional[int] = None

    #: What follows the transform, on the assumption that it did not enlarge cleanly.
    refine: Refine = DEFAULT_REFINE

    #: Whose answer an unstated request gets. ``upscale: false`` still declines a pass
    #: that runs by default: this answers only the question nobody asked.
    default: bool = False

    def __post_init__(self) -> None:
        try:
            strategy = STRATEGIES[self.strategy]
        except KeyError:
            raise ValueError(
                f"unknown latent upscale strategy {self.strategy!r}; "
                f"known: {sorted(STRATEGIES)}") from None
        if self.scale is None:
            if strategy.scale is None:
                raise ValueError(
                    f"strategy {self.strategy!r} grows a latent by whatever it is told, "
                    "so the spec has to state the scale")
        elif strategy.scale is not None and self.scale != strategy.scale:
            raise ValueError(
                f"{self.strategy!r} grows a latent {strategy.scale}x and cannot be "
                f"talked into {self.scale}x")

    @property
    def resolved_scale(self) -> int:
        """The scale, whether the adapter stated it or the strategy did. Derived rather
        than filled in at construction, so the spec keeps saying which of the two."""
        if self.scale is not None:
            return self.scale
        return STRATEGIES[self.strategy].scale

    @property
    def roles(self) -> Tuple[str, ...]:
        """What a transform built here offers the memory manager."""
        return STRATEGIES[self.strategy].roles

    def build(self, model: "PixelModel") -> LatentUpscaler:
        """The transform named here, built for ``model``."""
        return STRATEGIES[self.strategy].build(model, self)

    def describe(self) -> Dict[str, object]:
        """The pass as ``/health`` reports it."""
        return self.as_pass().describe()

    def as_pass(self, refine: Optional[Refine] = None) -> Pass:
        """The declaration as a planned pass, so that what a model offers and what a run
        did are told in the same words.
        """
        return Pass(LATENT, self.strategy, self.resolved_scale,
                    self.refine if refine is None else refine, self.roles)


__all__ = ["STRATEGIES", "Strategy", "UpscalerSpec"]

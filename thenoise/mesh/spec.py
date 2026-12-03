from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from thenoise.mesh.finish.options import FINISH_NAMES, MeshFinishOptions, options_from
from thenoise.utils.lora_roles import LoraSpecs, lora_specs_by_role
from thenoise.utils.options import wire_fields

from .knobs import Knob, values_of
from thenoise.utils.spec import (Picture, Positive, Seed, prefer, resolve_seed)

OUTPUT_FORMATS = ("glb", "obj", "stl")


def finish_of(request: "_MeshBody", defaults: Mapping[str, Any]) -> MeshFinishOptions:
    """The finish knobs: the request's, with whatever it never sent taken from the model.
    """
    asked = options_from(request)
    own = {one: value for one, value in defaults.items()
           if one in FINISH_NAMES and one not in request.model_fields_set}
    return replace(asked, **own) if own else asked


def mode_of(images: tuple[bytes, ...]) -> str:
    """``t2d``, ``i2d`` or ``mv2d``, from how many pictures a request carries."""
    if not images:
        return "t2d"
    return "i2d" if len(images) == 1 else "mv2d"


@dataclass(frozen=True)
class ResolvedMesh:
    """What a run will do, with every unset request field filled from the model.

    ``knobs`` holds what the loaded model's own knobs are worth to this run, under the
    name the request used: a knob the model does not vary is simply not in it.
    """

    images: tuple[bytes, ...]
    steps: int
    guidance_scale: float
    sampler: str
    attention: str
    seed: int
    output_format: str
    knobs: dict[str, Any]
    lora_specs: dict[str, list[str]]
    finish: MeshFinishOptions

    @property
    def mode(self) -> str:
        return mode_of(self.images)

    def public(self) -> dict:
        return {
            "mode": self.mode,
            "steps": self.steps, "guidance_scale": self.guidance_scale,
            "sampler": self.sampler, "attention": self.attention,
            "seed": self.seed, "output_format": self.output_format,
            **self.knobs,
            "lora_specs": self.lora_specs, "finish": asdict(self.finish),
        }


class _MeshBody(BaseModel):
    """The fields every shape request has; a model's own knobs arrive as extra names.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    image: Picture | list[Picture] | None = None
    steps: Positive | None = None
    guidance_scale: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    sampler: Annotated[str, Field(min_length=1)] | None = None
    #: ``auto``, ``full`` or ``optimized``.
    attention: str | None = None
    seed: Seed = None
    output_format: Literal["glb", "obj", "stl"] | None = None
    lora_specs: LoraSpecs = None

    @property
    def images(self) -> tuple[bytes, ...]:
        """The pictures as a tuple, however many the request sent."""
        if self.image is None:
            return ()
        return tuple(self.image) if isinstance(self.image, list) else (self.image,)

    @property
    def mode(self) -> str:
        return mode_of(self.images)

    def resolve(self, defaults: Mapping[str, Any],
                knobs: Mapping[str, Knob]) -> ResolvedMesh:
        """Fill what the request left unset from the model's defaults, then check."""
        pref = prefer(self, defaults)
        steps, guidance_scale, sampler = pref("steps"), pref("guidance_scale"), \
            pref("sampler")
        output_format = pref("output_format")
        if steps < 1:
            raise ValueError("steps must be positive")
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError("guidance_scale must be finite and nonnegative")
        if not sampler:
            raise ValueError("sampler must not be empty")
        if output_format not in OUTPUT_FORMATS:
            raise ValueError(f"output_format must be one of {', '.join(OUTPUT_FORMATS)}")
        return ResolvedMesh(
            images=self.images,
            steps=steps, guidance_scale=guidance_scale, sampler=sampler,
            attention=pref("attention"), seed=resolve_seed(self.seed),
            output_format=output_format,
            knobs=values_of(self, knobs, defaults),
            lora_specs=lora_specs_by_role(self.lora_specs),
            finish=finish_of(self, defaults),
        )


MeshSpec = create_model("MeshSpec", __base__=_MeshBody, **wire_fields(MeshFinishOptions))
MeshSpec.__doc__ = "What a mesh request asks for, from cutting the surface to writing it."


__all__ = ["OUTPUT_FORMATS", "MeshSpec", "ResolvedMesh", "finish_of", "mode_of"]

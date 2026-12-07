"""The mesh request contract, independent of FastAPI and model libraries."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from thenoise.mesh.finish.options import MeshFinishOptions, options_from
from thenoise.mesh.options import ShapeOptions, VolumeOptions, options_for
from thenoise.utils.lora_roles import LoraSpecs, lora_specs_by_role
from thenoise.utils.options import option_values, wire_fields

from thenoise.utils.spec import (Picture, Positive, PositiveFinite, Seed,
                                check_flow_shift, prefer, resolve_ladder,
                                resolve_seed)

OUTPUT_FORMATS = ("glb", "obj", "stl")


def mode_of(images: tuple[bytes, ...]) -> str:
    """``t2d``, ``i2d`` or ``mv2d``, from how many pictures a request carries."""
    if not images:
        return "t2d"
    return "i2d" if len(images) == 1 else "mv2d"


@dataclass(frozen=True)
class ResolvedMesh:
    images: tuple[bytes, ...]
    steps: int
    #: The ladder the shape is denoised on, terminal 0 included, or None for the model's.
    sigmas: tuple[float, ...] | None
    #: The shift that ladder was walked at, or None for the model's own.
    flow_shift: float | None
    guidance_scale: float
    sampler: str
    attention: str
    seed: int
    output_format: str
    options: ShapeOptions
    lora_specs: dict[str, list[str]]
    finish: MeshFinishOptions

    @property
    def mode(self) -> str:
        return mode_of(self.images)

    def public(self) -> dict:
        return {
            "mode": self.mode,
            "steps": self.steps,
            "sigmas": list(self.sigmas) if self.sigmas else None,
            "flow_shift": self.flow_shift,
            "guidance_scale": self.guidance_scale, "sampler": self.sampler,
            "attention": self.attention,
            "seed": self.seed, "output_format": self.output_format,
            **option_values(self.options),
            "lora_specs": self.lora_specs, "finish": asdict(self.finish),
        }


class _MeshBody(BaseModel):
    """The picture, the ladder, the solver, the seed.

    A model's own options arrive as extras: which ones exist is a fact about the loaded
    model.
    """

    model_config = ConfigDict(extra="allow")

    image: Picture | list[Picture] | None = None
    steps: Positive | None = None
    #: A ladder to walk instead of the model's, decreasing towards 0.0 (implied). It
    #: settles the step count too, and a checkpoint marker carries one the same way.
    sigmas: list[float] | None = None
    #: The model's ladder walked at this shift. The shape's own ladder has no shift in it,
    #: so a request that asks for one is asking for it shifted.
    flow_shift: PositiveFinite | None = None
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
                options: type = ShapeOptions) -> ResolvedMesh:
        """Fill what the request left unset from the model's defaults, then check it
        against the declaration ``options``."""
        pref = prefer(self, defaults)

        # The ladder, and the step count that follows it: ``resolve_ladder``.
        flow_shift = check_flow_shift(pref("flow_shift"))
        sigmas, steps = resolve_ladder(self, pref, rivals=("flow_shift",))
        guidance_scale, sampler = pref("guidance_scale"), pref("sampler")
        attention = pref("attention")
        output_format = pref("output_format")
        shape = options_for(self, options, defaults)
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
            steps=steps, sigmas=sigmas, flow_shift=flow_shift,
            guidance_scale=guidance_scale, sampler=sampler, attention=attention,
            seed=resolve_seed(self.seed),
            output_format=output_format, options=shape,
            lora_specs=lora_specs_by_role(self.lora_specs),
            finish=options_from(self),
        )


MeshSpec = create_model("MeshSpec", __base__=_MeshBody,
                        **wire_fields(VolumeOptions, ask_the_model=True),
                        **wire_fields(MeshFinishOptions))
MeshSpec.__doc__ = "What a mesh request asks for, from cutting the surface to writing it."


__all__ = ["OUTPUT_FORMATS", "MeshSpec", "ResolvedMesh", "mode_of"]

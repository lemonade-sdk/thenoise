"""The mesh medium's wire body, and the resolved record a run reads."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Annotated, Any, Literal, Tuple

from pydantic import BaseModel, Field, create_model

from thenoise.mesh.finish.options import MeshFinishOptions
from thenoise.mesh.options import ShapeOptions
from thenoise.utils.lora_roles import LoraSpecs
from thenoise.utils.options import wire_fields
from thenoise.utils.spec import Picture, Positive, PositiveFinite, Seed

OUTPUT_FORMATS = ("glb", "obj", "stl")


def mode_of(images: tuple[bytes, ...]) -> str:
    if not images:
        return "t2d"
    return "i2d" if len(images) == 1 else "mv2d"


@dataclass(frozen=True)
class ResolvedMesh:
    images: tuple[bytes, ...]
    steps: int
    sigmas: tuple[float, ...] | None
    flow_shift: float | None
    guidance_scale: float
    sampler: str
    #: What this run permits, as the model answered; empty computes everything exactly.
    optimizations: Tuple[str, ...]
    seed: int
    output_format: str
    fields: dict[str, Any]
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
            "optimizations": list(self.optimizations),
            "seed": self.seed, "output_format": self.output_format,
            **self.fields,
            "lora_specs": self.lora_specs, "finish": asdict(self.finish),
        }


class _MeshBody(BaseModel):
    """The fields every shape request has; what a model accepts comes from its declaration."""

    image: Picture | list[Picture] | None = None
    steps: Positive | None = None
    sigmas: list[float] | None = None
    flow_shift: PositiveFinite | None = None
    guidance_scale: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    sampler: Annotated[str, Field(min_length=1)] | None = None
    #: Names to permit; null takes the model's own defaults.
    optimizations: list[str] | None = None
    seed: Seed = None
    output_format: Literal["glb", "obj", "stl"] | None = None
    lora_specs: LoraSpecs = None

    @property
    def images(self) -> tuple[bytes, ...]:
        if self.image is None:
            return ()
        return tuple(self.image) if isinstance(self.image, list) else (self.image,)

    @property
    def mode(self) -> str:
        return mode_of(self.images)


MeshSpec = create_model("MeshSpec", __base__=_MeshBody,
                        **wire_fields(ShapeOptions), **wire_fields(MeshFinishOptions))
MeshSpec.__doc__ = "What a mesh request asks for."


__all__ = ["MeshSpec", "OUTPUT_FORMATS", "ResolvedMesh", "mode_of"]

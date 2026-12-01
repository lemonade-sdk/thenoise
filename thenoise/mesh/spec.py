"""The mesh request contract, independent of FastAPI and model libraries."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from thenoise.mesh.finish.options import FINISH_NAMES, MeshFinishOptions, options_from
from thenoise.utils.lora_roles import LoraSpecs, lora_specs_by_role
from thenoise.utils.options import wire_fields

from thenoise.utils.spec import (Picture, Positive, PositiveFinite, Seed, prefer,
                                resolve_seed)

OUTPUT_FORMATS = ("glb", "obj", "stl")
DEFAULT_MESH_SCALE = 1.0

_LIMITS = {
    "latents": (1, 16384, "the attention inside them is quadratic"),
    "octree_resolution": (8, 768, "each step is eight times the memory of the one below"),
    "bounds": (0.05, 8.0, "a shape fills about ±1 of the volume"),
    "mc_level": (-0.5, 0.5, "the codec's field crosses near zero"),
    "scale": (0.001, 1000.0, "a mesh is read at about ±1, so past this someone is "
                             "reading a unit, not sizing a shape"),
}

KNOB_STEPS = {
    "octree_resolution": (("draft", 0.25), ("coarse", 0.5), ("standard", 1), ("ultra", 2)),
    "latents": (("lean", 0.5), ("standard", 1), ("detailed", 2)),
    "bounds": (("tight", 0.9), ("standard", 1), ("roomy", 1.2), ("wide", 1.5)),
    "mc_level": (("sharp", 0.5), ("standard", 1), ("fatten", 2), ("extra fatten", 4)),
    "scale": (("×0.5", 0.5), ("×1", 1), ("×2", 2), ("×4", 4)),
}

KNOB_PREFS = {"latents": "num_latents"}

_WHOLE_KNOBS = ("latents", "octree_resolution")


def limits(knob: str) -> tuple[float, float, str]:
    """``knob``'s edges and the reason for them: the check, the refusal and the menu."""
    try:
        return _LIMITS[knob]
    except KeyError:
        raise KeyError(f"no limit is declared for {knob!r}; known: "
                       f"{', '.join(sorted(_LIMITS))}") from None


def knob_menu(defaults: Mapping[str, Any]) -> dict[str, list[dict]]:
    """Each step's word with the model's own value scaled by its ratio, a step whose number
    a request would be refused for left out whole."""
    menu = {}
    for knob, steps in KNOB_STEPS.items():
        own = defaults.get(KNOB_PREFS.get(knob, knob))
        if own is None:
            continue
        low, high, _ = limits(knob)
        offered = []
        for name, ratio in steps:
            value = (round(own * ratio) if knob in _WHOLE_KNOBS
                     else round(own * ratio, 10))
            if low <= value <= high and value not in [one["value"] for one in offered]:
                offered.append({"value": value, "name": name})
        menu[knob] = offered
    return menu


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

    A shape knob is ``None`` when neither the request nor the model has one: the model
    varies that part of the shape not at all.
    """

    images: tuple[bytes, ...]
    latents: Optional[int]
    steps: int
    guidance_scale: float
    sampler: str
    attention: str
    seed: int
    output_format: str
    octree_resolution: Optional[int]
    bounds: Optional[float]
    mc_level: Optional[float]
    scale: float
    lora_specs: dict[str, list[str]]
    finish: MeshFinishOptions

    @property
    def mode(self) -> str:
        return mode_of(self.images)

    def public(self) -> dict:
        return {
            "mode": self.mode,
            "latents": self.latents, "steps": self.steps,
            "guidance_scale": self.guidance_scale, "sampler": self.sampler,
            "attention": self.attention,
            "seed": self.seed, "output_format": self.output_format,
            "octree_resolution": self.octree_resolution, "bounds": self.bounds,
            "mc_level": self.mc_level, "scale": self.scale,
            "lora_specs": self.lora_specs, "finish": asdict(self.finish),
        }


class _MeshBody(BaseModel):
    """The shape knobs; one left ``None`` takes the model's preference."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image: Picture | list[Picture] | None = None
    latents: Positive | None = None
    steps: Positive | None = None
    guidance_scale: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    sampler: Annotated[str, Field(min_length=1)] | None = None
    #: ``auto``, ``full`` or ``optimized``.
    attention: str | None = None
    seed: Seed = None
    output_format: Literal["glb", "obj", "stl"] | None = None
    octree_resolution: Positive | None = None
    bounds: PositiveFinite | None = None
    mc_level: Annotated[float, Field(allow_inf_nan=False)] | None = None
    scale: PositiveFinite | None = None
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


    def resolve(self, defaults: Mapping[str, Any]) -> ResolvedMesh:
        """Fill what the request left unset from the model's defaults, then check."""
        pref = prefer(self, defaults)

        def knob(name: str, default: Optional[str] = None):
            """The request's value, or the model's own — or ``None`` when neither has one.

            A model with no figure for a knob has said the shape does not vary that way,
            and asking it to is a refused request rather than a number to ignore.
            """
            asked, own = getattr(self, name), defaults.get(default or name)
            if own is None:
                if asked is not None:
                    raise ValueError(
                        f"{name} is not a knob of this model: it fixes {default or name}, "
                        f"so there is nothing for the request to set")
                return None
            return asked if asked is not None else own

        latents, steps = knob("latents", "num_latents"), pref("steps")
        guidance_scale, sampler = pref("guidance_scale"), pref("sampler")
        attention = pref("attention")
        output_format = pref("output_format")
        octree_resolution, bounds, mc_level = knob("octree_resolution"), knob("bounds"), \
            knob("mc_level")
        scale = self.scale
        if scale is None:
            scale = defaults.get("scale", DEFAULT_MESH_SCALE)
        if steps < 1:
            raise ValueError("steps must be positive")
        for name, value in (("latents", latents), ("bounds", bounds),
                            ("mc_level", mc_level), ("scale", scale),
                            ("octree_resolution", octree_resolution)):
            if value is None:
                continue
            low, high, why = limits(name)
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}, "
                                 f"got {value}: {why}")
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError("guidance_scale must be finite and nonnegative")
        if not sampler:
            raise ValueError("sampler must not be empty")
        if output_format not in OUTPUT_FORMATS:
            raise ValueError(f"output_format must be one of {', '.join(OUTPUT_FORMATS)}")
        return ResolvedMesh(
            images=self.images,
            latents=latents, steps=steps,
            guidance_scale=guidance_scale, sampler=sampler, attention=attention,
            seed=resolve_seed(self.seed),
            output_format=output_format, octree_resolution=octree_resolution,
            bounds=bounds, mc_level=mc_level, scale=scale,
            lora_specs=lora_specs_by_role(self.lora_specs),
            finish=finish_of(self, defaults),
        )


MeshSpec = create_model("MeshSpec", __base__=_MeshBody, **wire_fields(MeshFinishOptions))
MeshSpec.__doc__ = "What a mesh request asks for, from cutting the surface to writing it."


__all__ = ["DEFAULT_MESH_SCALE", "KNOB_STEPS", "OUTPUT_FORMATS", "MeshSpec",
           "ResolvedMesh", "knob_menu", "limits", "mode_of"]

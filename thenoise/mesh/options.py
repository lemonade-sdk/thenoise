"""Shape fields: bounds, the run stage each belongs to, resolution against a model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from thenoise.utils.options import option, option_meta, option_names, option_values, validate

PROMPT = "prompt"
SAMPLING = "sampling"
CUT = "cut"

DEFAULT_MESH_SCALE = 1.0


@dataclass(frozen=True)
class ShapeOptions:
    """Every field is optional; an unset one takes the loaded model's default."""

    scale: Optional[float] = option(
        None, label="Export scale", ge=0.001, le=1000.0,
        help="size multiplier for the exported mesh")

    latents: Optional[int] = option(
        None, label="Detail level", ge=1, le=16384, whole=True, step=256, stage=SAMPLING,
        help="how much detail the AI generates")

    octree_resolution: Optional[int] = option(
        None, label="Voxel resolution", ge=8, le=768, whole=True, step=8, stage=CUT,
        help="density of the voxel grid the surface is carved from")

    bounds: Optional[float] = option(
        None, label="Bounding volume", ge=0.05, le=8.0, step=0.01, stage=CUT,
        help="how much space the shape is generated in")

    mc_level: Optional[float] = option(
        None, label="Surface offset", ge=-0.5, le=0.5, step=0.01, stage=CUT,
        help="move the surface in or out: higher - trims material away, lower - keeps")

    def __post_init__(self) -> None:
        validate(self)


def in_stage(stage: str) -> tuple[str, ...]:
    """Which fields were declared for a run stage, in declaration order."""
    return tuple(name for name in option_names(ShapeOptions)
                 if option_meta(ShapeOptions, name).get("stage") == stage)


def field_schema(accepted: tuple[str, ...],
                 defaults: Mapping[str, Any] = {}) -> dict[str, Any]:
    served = {}
    for name in option_names(ShapeOptions):
        if name not in accepted:
            continue
        meta = option_meta(ShapeOptions, name)
        served[name] = {key: value for key, value in
                        (("label", meta["label"]), ("min", meta.get("ge")),
                         ("max", meta.get("le")), ("step", meta.get("step")),
                         ("default", defaults.get(name)))
                        if value is not None}
    return served


def fields_of(request: Any, model: Any, pref: Any) -> dict[str, Any]:
    """Accepted fields, request first and the model's defaults after; others are refused."""
    declared = option_names(ShapeOptions)
    accepted_fields = model.MESH_FIELDS
    undeclared = [name for name in accepted_fields if name not in declared]
    if undeclared:
        raise ValueError(f"{model.name} accepts {' or '.join(undeclared)}, which the "
                         f"medium declares no field for: {', '.join(declared)}")
    unsupported = [name for name in declared
                   if name not in accepted_fields
                   and getattr(request, name, None) is not None]
    if unsupported:
        raise ValueError(f"{model.name} accepts no {' or '.join(unsupported)}; it "
                         f"accepts {', '.join(accepted_fields) or 'nothing'}")
    solved = {}
    for name in accepted_fields:
        try:
            answer = pref(name)
        except KeyError:
            answer = None
        if answer is None:
            raise ValueError(f"{model.name} accepts {name}, which nothing answers a "
                             "default for; it needs a DEFAULT_PREFS entry") from None
        solved[name] = answer
    return {name: value for name, value in option_values(ShapeOptions(**solved)).items()
            if value is not None}


__all__ = ["CUT", "DEFAULT_MESH_SCALE", "PROMPT", "SAMPLING", "ShapeOptions",
           "field_schema", "fields_of", "in_stage"]

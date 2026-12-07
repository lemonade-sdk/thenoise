from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional

from thenoise.utils.options import option


@dataclass(frozen=True)
class ShapeOptions:
    scale: Optional[float] = option(
        None, label="Export scale", ge=0.001, le=1000.0,
        help="multiply the written coordinates; no mesh format carries a unit")


@dataclass(frozen=True)
class VolumeOptions(ShapeOptions):
    latents: Optional[int] = option(
        None, label="Detail level", ge=1, le=16384, whole=True, pref="num_latents",
        stage="sampling",
        help="tokens the shape is denoised as; the attention inside them is quadratic")

    octree_resolution: Optional[int] = option(
        None, label="Voxel resolution", ge=8, le=768, whole=True, stage="decode",
        help="finest voxel grid the surface is cut from; the knob that costs time and "
             "memory, and each step is eight times the one below")

    bounds: Optional[float] = option(
        None, label="Bounding volume", ge=0.05, le=8.0, stage="decode",
        help="half-width of the sampled volume, in latent units; a shape fills about ±1 "
             "of it")

    mc_level: Optional[float] = option(
        None, label="Surface offset", ge=-0.5, le=0.5, stage="decode",
        help="the field value the surface is cut at; the codec's field crosses near "
             "zero")


DEFAULT_MESH_SCALE = 1.0


def knob_values(request, options: type, prefs: Mapping[str, Any]) -> dict:
    """What this run's shape knobs are worth.

    A knob this model's declaration does not carry is dropped rather than refused, so a
    request aimed at another model keeps working against this one.
    """
    asked = dict(getattr(request, "model_extra", None) or {})
    solved = {}
    for entry in fields(options):
        meta = entry.metadata
        value = getattr(request, entry.name, asked.get(entry.name))
        if value is None:
            value = prefs.get(meta.get("pref") or entry.name)
        if value is None:
            continue
        if meta.get("whole"):
            if int(value) != value:
                raise ValueError(f"{entry.name} is a whole count, got {value}")
            value = int(value)
        low, high = meta.get("ge"), meta.get("le")
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"{entry.name} must be between {low} and {high}, "
                             f"got {value}: {meta.get('help', '')}")
        solved[entry.name] = value
    return solved


def figures(options: type, prefs: Mapping[str, Any]) -> dict:
    """What each declared knob is worth on this model, and the edges a request is refused
    past."""
    offered = {}
    for entry in fields(options):
        own = prefs.get(entry.metadata.get("pref") or entry.name)
        if own is None:
            continue
        offered[entry.name] = {"figure": own, "low": entry.metadata.get("ge"),
                               "high": entry.metadata.get("le")}
    return offered


def stage_reads(options: type, knobs: Mapping[str, Any], stage: str) -> list:
    """The knobs one cached stage reads, in a stable order, for that stage's key."""
    order = {entry.name: entry.metadata.get("stage") for entry in fields(options)}
    return sorted((name, value) for name, value in knobs.items()
                  if order.get(name) == stage)


__all__ = ["DEFAULT_MESH_SCALE", "ShapeOptions", "VolumeOptions", "figures",
           "knob_values", "stage_reads"]

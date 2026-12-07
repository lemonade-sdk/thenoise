from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional

from thenoise.utils.options import option, validate

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShapeOptions:
    scale: Optional[float] = option(
        1.0, label="Export scale", ge=0.001, le=1000.0,
        help="multiply the written coordinates; no mesh format carries a unit",
        rungs=(("×0.5", 0.5), ("×1", 1), ("×2", 2), ("×4", 4)))

    def for_stage(self, stage: str) -> list:
        return sorted((entry.name, getattr(self, entry.name))
                      for entry in fields(type(self))
                      if entry.metadata.get("stage") == stage)

    def __post_init__(self) -> None:
        validate(self)


@dataclass(frozen=True)
class VolumeOptions(ShapeOptions):
    latents: Optional[int] = option(
        None, label="Detail level", ge=1, le=16384, whole=True, pref="num_latents",
        stage="sampling",
        help="tokens the shape is denoised as; the attention inside them is quadratic",
        rungs=(("lean", 0.5), ("standard", 1), ("detailed", 2)))

    octree_resolution: Optional[int] = option(
        None, label="Voxel resolution", ge=8, le=768, whole=True, stage="decode",
        help="finest voxel grid the surface is cut from; what costs the time and the "
             "memory, each step being eight times the one below",
        rungs=(("draft", 0.25), ("coarse", 0.5), ("standard", 1), ("ultra", 2)))

    bounds: Optional[float] = option(
        None, label="Bounding volume", ge=0.05, le=8.0, stage="decode",
        help="half-width of the sampled volume, in latent units; a shape fills about ±1 "
             "of it",
        rungs=(("tight", 0.9), ("standard", 1), ("roomy", 1.2), ("wide", 1.5)))

    mc_level: Optional[float] = option(
        None, label="Surface offset", ge=-0.5, le=0.5, stage="decode",
        help="the field value the surface is cut at; the codec's field crosses near "
             "zero",
        rungs=(("sharp", 0.5), ("standard", 1), ("fatten", 2), ("extra fatten", 4)))


def _figure(entry, prefs: Mapping[str, Any]):
    """What this model answers for a declared option, under the name the model writes it."""
    return prefs.get(entry.metadata.get("pref") or entry.name, entry.default)


def options_for(request, options: type, prefs: Mapping[str, Any]) -> ShapeOptions:
    """A name this model's declaration does not carry is left out rather than refused: a
    request aimed at another model keeps working against this one."""
    asked = dict(getattr(request, "model_extra", None) or {})
    solved = {}
    for entry in fields(options):
        value = getattr(request, entry.name, asked.get(entry.name))
        if value is None:
            value = _figure(entry, prefs)
        if value is None:
            raise ValueError(f"{options.__name__} declares {entry.name}, which nothing answers")
        solved[entry.name] = value
    left_out = sorted(set(asked) - set(solved))
    if left_out:
        logger.debug("shape: %s declares no knob %s, so the request asks for nothing",
                     options.__name__, ", ".join(left_out))
    return options(**solved)


def figures(options: type, prefs: Mapping[str, Any]) -> dict:
    offered = {}
    for entry in fields(options):
        own = _figure(entry, prefs)
        if own is None or not entry.metadata.get("rungs"):
            continue
        offered[entry.name] = {"figure": own, "steps": _steps(entry, own)}
    return offered


def _steps(entry, own) -> list:
    """A step past an edge goes with its word; two words over one whole number are one."""
    meta = entry.metadata
    low, high = meta.get("ge"), meta.get("le")
    steps, seen = [], set()
    for word, ratio in meta.get("rungs"):
        value = own * ratio
        value = round(value) if meta.get("whole") else round(value, 10)
        if value in seen or (low is not None and value < low) \
                or (high is not None and value > high):
            continue
        seen.add(value)
        steps.append({"value": value, "name": word})
    return steps


__all__ = ["ShapeOptions", "VolumeOptions", "figures", "options_for"]

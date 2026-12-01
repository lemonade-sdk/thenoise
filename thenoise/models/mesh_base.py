"""What a shape adapter shares with every model that renders a surface, and what only it
has: the knobs a request moves on a shape, and what one run is worth in memory.
"""
from __future__ import annotations

from typing import Any, ClassVar, Mapping

from thenoise.mesh.knobs import DEFAULT_MESH_SCALE, SHARED, Knob
from thenoise.models.base import DiffusionModel
from thenoise.models.config import MeshSamplingParams


class MeshModel(DiffusionModel):
    MEDIUM = "mesh"

    CAPABILITIES: ClassVar[Mapping[str, Any]] = {**DiffusionModel.CAPABILITIES,
                                                 "mesh": {"i2d": False, "t2d": False}}

    MESH_KNOBS: ClassVar[Mapping[str, Knob]] = SHARED

    DEFAULT_PREFS = {
        **DiffusionModel.DEFAULT_PREFS,
        "sampler": "euler",
        "negative_prompt": "",
        "output_format": "glb",
        "scale": DEFAULT_MESH_SCALE,
    }

    def mesh_sampling_params(self, spec) -> MeshSamplingParams:
        """The run a resolved shape request asks for; a model adds its own knob values."""
        return MeshSamplingParams(height=0, width=0, steps=spec.steps, seed=spec.seed,
                                  guidance_scale=spec.guidance_scale,
                                  sampler=spec.sampler, attention=spec.attention)

    def mesh_work(self, knobs: Mapping[str, Any]) -> int:
        """What one shape run is worth, for the memory claim."""
        raise ValueError(f"{self.name} varies no shape size and answers no mesh_work()")

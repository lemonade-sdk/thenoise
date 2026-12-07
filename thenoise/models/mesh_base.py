from __future__ import annotations

from typing import Any, ClassVar, Mapping

from thenoise.mesh.options import DEFAULT_MESH_SCALE, ShapeOptions
from thenoise.models.base import DiffusionModel
from thenoise.models.config import MeshSamplingParams


class MeshModel(DiffusionModel):
    MEDIUM = "mesh"

    CAPABILITIES: ClassVar[Mapping[str, Any]] = {**DiffusionModel.CAPABILITIES,
                                                 "mesh": {"i2d": False, "t2d": False}}

    MESH_OPTIONS: ClassVar[type] = ShapeOptions

    DEFAULT_PREFS = {
        **DiffusionModel.DEFAULT_PREFS,
        "sampler": "euler",
        "negative_prompt": "",
        "output_format": "glb",
        "scale": DEFAULT_MESH_SCALE,
    }

    def mesh_sampling_params(self, spec) -> MeshSamplingParams:
        """The run a resolved shape request asks for; a model adds the fields only it reads."""
        return MeshSamplingParams(height=0, width=0, steps=spec.steps, seed=spec.seed,
                                  guidance_scale=spec.guidance_scale, sampler=spec.sampler,
                                  attention=spec.attention, flow_shift=spec.flow_shift)

    def mesh_work(self, knobs) -> int:
        """What one shape run is worth, which is what the memory claim is sized by."""
        raise ValueError(f"{self.name} varies no shape size and answers no mesh_work()")

    def triangle_budget(self, cut: int, fraction: float) -> int:
        """How many triangles a request asking for ``fraction`` of a ``cut`` keeps."""
        return round(cut * fraction)


__all__ = ["MeshModel"]

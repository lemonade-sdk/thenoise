"""The mesh pipeline controller."""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Callable

from thenoise.inference import inference
from thenoise.jobs import Cancellation
from thenoise.mesh.options import DEFAULT_MESH_SCALE, in_stage
from thenoise.mesh.spec import MeshSpec, ResolvedMesh
from thenoise.models.mesh_base import Phase, ShapeRun
from thenoise.stages import Stages
from thenoise.utils.image_tensor import load_image
from thenoise.utils.pipeline_cache import PipelineCache, content_digest

from .finish import finish_mesh
from .write import write_mesh

logger = logging.getLogger(__name__)


class MeshPipelineController:
    """Runs the steps a shape model declares, in order, caching each one."""

    def __init__(self, model):
        self.model = model
        self._cache = PipelineCache(tuple(one.name for one in model.MESH_PHASES))

    def list_loras(self) -> list[str]:
        return self.model.list_loras()

    def resolve(self, spec: MeshSpec) -> ResolvedMesh:
        """Refuse what this model cannot serve, then apply its defaults."""
        return self.model.resolve_mesh(spec)

    def render(self, spec: ResolvedMesh, token: Cancellation,
               progress: Callable[[str, int, int], None], output: Path) -> None:
        """The last step hands over the surface; what follows is its finish and the file."""
        model = self.model
        images = tuple(load_image(io.BytesIO(one)) for one in spec.images)
        with inference():
            if spec.lora_specs and not model.lora_dir:
                raise ValueError("mesh LoRAs require --lora-dir")
            params = model.mesh_sampling_params(spec)
            stages = Stages(model, self._cache)

            # Keys chain, so no step is reused against an input upstream of it that changed.
            # The picture is keyed by its pixels: a re-saved reference is still the same one.
            carrier: Any = None
            key: tuple = content_digest(images)
            for phase in model.MESH_PHASES:
                progress(phase.name)
                key = (*key, *self._reads(phase, spec))
                body = getattr(model, phase.body)
                run = ShapeRun(spec=spec, params=params, images=images, phase=phase,
                               token=token, progress=progress)
                carrier = stages.run(lambda: body(carrier, run),
                                     resident=phase.resident,
                                     pixels=phase.claim(model, carrier, run),
                                     prepare=self._wear(model, spec, phase),
                                     cache=phase.name, key=key)
                token.check()

            cut = carrier.faces.shape[0]
            sized = carrier.scaled(spec.fields.get("scale", DEFAULT_MESH_SCALE))
            mesh = finish_mesh(sized, spec.finish, token.check, progress)
            drawn = write_mesh(mesh, output, spec.output_format)
            logger.info("shape: %d triangles cut, %d written (%s)",
                        cut, drawn.faces.shape[0], spec.finish)

    @staticmethod
    def _reads(phase: Phase, spec: ResolvedMesh) -> tuple:
        return (*[getattr(spec, name) for name in phase.reads],
                *(spec.fields[name] for name in in_stage(phase.name) if name in spec.fields))

    @staticmethod
    def _wear(model, spec: ResolvedMesh, phase: Phase) -> Callable[[], None]:
        """A LoRA is baked into weights, so only a step holding them may mount one."""
        worn = model.lora_components()

        def mount() -> None:
            for role, component in worn.items():
                if role in phase.resident:
                    model.switch_loras(spec.lora_specs.get(role), component, role)

        return mount


__all__ = ["MeshPipelineController"]

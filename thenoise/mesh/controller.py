"""The mesh pipeline controller."""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Callable

from thenoise.inference import inference
from thenoise.jobs import Cancellation, stepping
from thenoise.mesh.options import (CUT, DEFAULT_MESH_SCALE, PROMPT, SAMPLING,
                                   in_stage)
from thenoise.models.config import EncodePromptArgs
from thenoise.samplers import create_sampler, run_schedule
from thenoise.stages import Stages
from thenoise.utils.image_tensor import load_image
from thenoise.utils.pipeline_cache import PipelineCache, content_digest

from .finish import finish_mesh
from .spec import MeshSpec, ResolvedMesh
from .write import write_mesh

logger = logging.getLogger(__name__)


class MeshPipelineController:
    """Runs the stages in order, caching them; the model answers residency and size."""

    def __init__(self, model):
        self.model = model
        self._cache = PipelineCache((PROMPT, SAMPLING, CUT))

    def list_loras(self) -> list[str]:
        return self.model.list_loras()

    def resolve(self, spec: MeshSpec) -> ResolvedMesh:
        """Refuse what this model cannot serve, then apply its defaults."""
        return self.model.resolve_mesh(spec)

    def render(self, spec: ResolvedMesh, token: Cancellation,
               progress: Callable[[str, int, int], None], output: Path) -> None:
        model = self.model
        images = [load_image(io.BytesIO(one)) for one in spec.images]
        with inference():
            if spec.lora_specs and not model.lora_dir:
                raise ValueError("mesh LoRAs require --lora-dir")
            params = model.mesh_sampling_params(spec)
            stages = Stages(model, self._cache)
            work = model.mesh_work(spec.fields)

            # Conditioning's claim is the picture's size; with none, the shape's.
            progress("conditioning")
            cond = stages.run(
                model.encode_prompt,
                EncodePromptArgs(prompt="", guidance_scale=spec.guidance_scale,
                                 image=images or None),
                resident=model.residency(PROMPT),
                pixels=sum(image.width * image.height for image in images) or work,
                cache=PROMPT, key=self._picture_key(spec),
            )
            token.check()

            latents = model.init_latents(params)

            def wear_loras():
                """Mount this run's LoRAs, and unmount what an unnamed role still carries."""
                for role, component in model.lora_components().items():
                    model.switch_loras(spec.lora_specs.get(role), component, role)

            # Each stage's key includes the earlier stages' inputs, so a cached answer is
            # never reused against changed input.
            key = self._sampling_key(spec)
            x = stages.run(self._denoise, latents, model.fuse_text(cond), params, spec,
                           token, progress, resident=model.residency(SAMPLING), pixels=work,
                           prepare=wear_loras, cache=SAMPLING, key=key)
            token.check()

            progress("cutting")
            mesh = stages.run(
                model.decode_mesh, x, spec.fields,
                resident=model.residency(CUT), pixels=work, cache=CUT,
                key=(*key, *self._stage_fields(spec, CUT)),
            )
            cut = mesh.faces.shape[0]
            sized = mesh.scaled(spec.fields.get("scale", DEFAULT_MESH_SCALE))
            mesh = finish_mesh(sized, spec.finish, token.check, progress)
            drawn = write_mesh(mesh, output, spec.output_format)
            logger.info("shape: %d triangles cut, %d written (%s)",
                        cut, drawn.faces.shape[0], spec.finish)

    @staticmethod
    def _picture_key(spec: ResolvedMesh) -> tuple:
        """Conditioning depends on the pixels and on whether guidance runs."""
        return ("prompt", spec.guidance_scale,
                content_digest(load_image(io.BytesIO(one)) for one in spec.images))

    def _sampling_key(self, spec: ResolvedMesh) -> tuple:
        worn = tuple(sorted((role, tuple(files))
                            for role, files in spec.lora_specs.items()))
        return (*self._picture_key(spec), spec.seed, spec.steps, spec.sigmas,
                spec.flow_shift, spec.sampler, spec.attention, worn,
                *self._stage_fields(spec, SAMPLING))

    def _stage_fields(self, spec: ResolvedMesh, stage: str) -> tuple:
        """The stage's field values, picked by declaration."""
        return tuple(spec.fields[name] for name in in_stage(stage) if name in spec.fields)

    def _denoise(self, latents, cond, params, spec: ResolvedMesh, token: Cancellation,
                 progress):
        """A new solver per call, its state cannot carry between runs."""
        return create_sampler(params.sampler, self.model).sample(
            latents, list(run_schedule(self.model, params, spec.sigmas)), cond,
            spec.guidance_scale, params.seed,
            step_callback=stepping(token, progress, "sampling", 0, spec.steps))


__all__ = ["MeshPipelineController"]

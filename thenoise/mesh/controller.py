from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Callable

from thenoise.inference import inference
from thenoise.jobs import Cancellation, stepping
from thenoise.models.config import EncodePromptArgs
from thenoise.samplers import check_sampler, create_sampler
from thenoise.stages import Stages
from thenoise.utils.image_tensor import load_image
from thenoise.utils.lora_roles import check_lora_roles
from thenoise.utils.pipeline_cache import PipelineCache, content_digest

from .finish import finish
from .knobs import DEFAULT_MESH_SCALE
from .spec import MeshSpec, ResolvedMesh
from .write import write_mesh

logger = logging.getLogger(__name__)


class MeshPipelineController:
    """The shape pipeline: picture, denoise, volume, file, each stage behind the cache."""

    def __init__(self, model):
        self.model = model
        self._cache = PipelineCache()

    def list_loras(self) -> list[str]:
        return self.model.list_loras()

    def resolve(self, spec: MeshSpec) -> ResolvedMesh:
        """Refuse what this model cannot serve, then apply its defaults."""
        model = self.model
        capacity = model.capability("mesh").get(spec.mode)
        if not capacity:
            if spec.mode == "mv2d":
                raise ValueError(f"{model.name} conditions on one image: it has no "
                                 f"multi-view tower, and {len(spec.images)} were sent")
            raise ValueError(f"model '{model.name}' does not support {spec.mode}")
        if spec.mode == "mv2d" and len(spec.images) > capacity:
            raise ValueError(f"{model.name} takes at most {capacity} views, "
                             f"got {len(spec.images)}")
        resolved = spec.resolve(model.default_prefs, model.MESH_KNOBS)
        check_sampler(resolved.sampler)
        model.resolve_attention(resolved.attention)
        check_lora_roles(resolved.lora_specs, model.lora_components())
        return resolved

    def render(self, spec: ResolvedMesh, token: Cancellation,
               progress: Callable[[str, int, int], None], output: Path) -> None:
        model = self.model
        images = [load_image(io.BytesIO(one)) for one in spec.images]
        with inference():
            if spec.lora_specs and not model.lora_dir:
                raise ValueError("mesh LoRAs require --lora-dir")
            params = model.mesh_sampling_params(spec)
            stages = Stages(model, self._cache)
            work = model.mesh_work(spec.knobs)

            progress("conditioning")
            cond = stages.run(
                model.encode_prompt,
                EncodePromptArgs(prompt="", guidance_scale=spec.guidance_scale,
                                 image=images or None),
                resident=("conditioner",),
                pixels=sum(image.width * image.height for image in images) or work,
                cache="prompt", key=self._cache_key(spec),
            )
            token.check()

            latents = model.init_latents(params)

            def wear_loras():
                # Empty specs included: a LoRA the last shape wore must come off this one.
                for role, component in model.lora_components().items():
                    model.switch_loras(spec.lora_specs.get(role), component, role)

            key = self._sampling_key(spec)
            denoise = getattr(model, "denoise_cascade", self._denoise)
            x = stages.run(denoise, latents, model.fuse_text(cond), params, spec, token,
                           progress, resident=("dit",), pixels=work,
                           prepare=wear_loras,
                           cache="sampling", key=key)
            token.check()

            progress("cutting")
            mesh = stages.run(
                model.decode_mesh, x, spec.knobs,
                resident=("codec",), pixels=work,
                cache="decode",
                key=(*key, *self._knob_key(spec, "decode")),
            )
            cut = mesh.faces.shape[0]
            mesh = finish(mesh.scaled(spec.knobs.get("scale", DEFAULT_MESH_SCALE)),
                          spec.finish, token.check, progress,
                          budget=model.triangle_budget(cut, spec.finish.triangles))
            drawn = write_mesh(mesh, output, spec.output_format)
            logger.info("shape: %d triangles cut, %d written (%s)",
                        cut, drawn.faces.shape[0], spec.finish)

    @staticmethod
    def _cache_key(spec: ResolvedMesh) -> tuple:
        """The pixels condition; the guidance decides whether an unguided branch exists."""
        return ("prompt", spec.guidance_scale,
                content_digest(load_image(io.BytesIO(one)) for one in spec.images))

    def _sampling_key(self, spec: ResolvedMesh) -> tuple:
        """Another seed, sampler, attention method, LoRA, or sampled knob is another shape."""
        worn = tuple(sorted((role, tuple(files))
                            for role, files in spec.lora_specs.items()))
        return (*self._cache_key(spec), spec.seed, spec.steps, spec.sampler,
                spec.attention, *self._knob_key(spec, "sampling"), worn)

    def _knob_key(self, spec: ResolvedMesh, stage: str) -> list:
        """The knobs one cached stage reads, in a stable order, by the stage each declares."""
        declared = self.model.MESH_KNOBS
        return sorted((name, value) for name, value in spec.knobs.items()
                      if declared[name].stage == stage)

    def _denoise(self, latents, cond, params, spec: ResolvedMesh, token: Cancellation,
                 progress):
        """One solver run, from a fresh solver: a retried stage must not carry history."""
        return create_sampler(params.sampler, self.model).sample(
            latents, list(self.model.schedule(params)), cond, spec.guidance_scale,
            params.seed, step_callback=stepping(token, progress, "sampling", 0,
                                                spec.steps))


__all__ = ["MeshPipelineController"]

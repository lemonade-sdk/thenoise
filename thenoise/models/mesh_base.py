"""Base for shape adapters: request resolution, the declared cascade, the steps it runs."""
from __future__ import annotations

import math
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Mapping

import torch
from PIL import Image

from thenoise.jobs import Cancellation, Progress, stepping
from thenoise.mesh.extract import Mesh
from thenoise.mesh.finish.options import options_from
from thenoise.mesh.options import DEFAULT_MESH_SCALE, fields_of
from thenoise.mesh.spec import OUTPUT_FORMATS, ResolvedMesh, mode_of
from thenoise.models.base import Conditioning, DiffusionModel
from thenoise.models.config import EncodePromptArgs, SamplingParams
from thenoise.samplers import check_sampler, run_schedule, walk
from thenoise.utils.lora_roles import check_lora_roles, lora_specs_by_role
from thenoise.utils.spec import check_flow_shift, prefer, resolve_ladder, resolve_seed


def shape_room(model: "MeshModel", carrier: Any, run: "ShapeRun") -> int:
    return model.mesh_work(run.fields)


def picture_room(model: "MeshModel", carrier: Any, run: "ShapeRun") -> int:
    """A conditioner with no picture in front of it is sized by the shape it will feed."""
    return run.pixels or model.mesh_work(run.fields)


@dataclass(frozen=True)
class Phase:
    """One step of a shape run."""

    name: str
    resident: tuple[str, ...]
    body: str
    claim: Callable = shape_room
    reads: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShapeRun:
    """What a step's body may read."""

    spec: ResolvedMesh
    params: SamplingParams
    images: tuple[Image.Image, ...]
    phase: Phase
    token: Cancellation
    progress: Progress

    @property
    def pixels(self) -> int:
        return sum(one.width * one.height for one in self.images)

    @property
    def fields(self) -> dict[str, Any]:
        return self.spec.fields


class MeshModel(DiffusionModel):
    """A surface model: no pixel canvas."""

    MEDIUM = "mesh"

    REQUIRED_COMPONENTS: ClassVar[tuple[str, ...]] = ()

    CAPABILITIES: ClassVar[Mapping[str, Any]] = {**DiffusionModel.CAPABILITIES,
                                                 "mesh": {"i2d": False, "t2d": False}}

    #: Which of the medium's fields this model varies; a request naming another is refused.
    MESH_FIELDS: ClassVar[tuple[str, ...]] = ()

    #: The run, in order. Each step is a cache slot as well as a step.
    MESH_PHASES: ClassVar[tuple[Phase, ...]] = ()

    DEFAULT_PREFS: ClassVar[dict[str, Any]] = {
        **DiffusionModel.DEFAULT_PREFS,
        "sampler": "euler",
        "negative_prompt": "",
        "output_format": "glb",
        "scale": DEFAULT_MESH_SCALE,
    }

    def resolve_mesh(self, request) -> ResolvedMesh:
        """Resolve a request against the model; refusals precede any weight load."""
        self._check_mode(request.images)
        pref = prefer(request, self.default_prefs)
        flow_shift = check_flow_shift(pref("flow_shift"))
        sigmas, steps = resolve_ladder(request, pref, rivals=("flow_shift",))
        guidance_scale, sampler = pref("guidance_scale"), pref("sampler")
        output_format = pref("output_format")
        if steps < 1:
            raise ValueError("steps must be positive")
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError("guidance_scale must be finite and nonnegative")
        if not sampler:
            raise ValueError("sampler must not be empty")
        check_sampler(sampler)
        if output_format not in OUTPUT_FORMATS:
            raise ValueError(f"output_format must be one of {', '.join(OUTPUT_FORMATS)}")
        loras = lora_specs_by_role(request.lora_specs)
        check_lora_roles(loras, self.lora_components())
        return ResolvedMesh(
            images=request.images,
            steps=steps, sigmas=sigmas, flow_shift=flow_shift,
            guidance_scale=guidance_scale, sampler=sampler,
            attention=self.resolve_attention(pref("attention")),
            seed=resolve_seed(request.seed), output_format=output_format,
            fields=fields_of(request, self, pref), lora_specs=loras,
            finish=options_from(request),
        )

    def _check_mode(self, images: tuple[bytes, ...]) -> None:
        """Refuse a mode the model cannot condition, and views past its capacity."""
        mode = mode_of(images)
        capacity = self.capability("mesh").get(mode)
        if not capacity:
            if mode == "mv2d":
                raise ValueError(f"{self.name} conditions on one image: it has no "
                                 f"multi-view tower, and {len(images)} were sent")
            raise ValueError(f"model '{self.name}' does not support {mode}")
        if mode == "mv2d" and len(images) > capacity:
            raise ValueError(f"{self.name} takes at most {capacity} views, "
                             f"got {len(images)}")

    def mesh_work(self, fields: Mapping[str, Any]) -> int:
        raise ValueError(f"{self.name} answers no mesh_work(), so a shape run cannot be "
                         "claimed on the device")

    def sampling_fields(self, resolved: ResolvedMesh) -> dict[str, Any]:
        """Solver fields with the canvas zeroed, for an adapter's own params subclass."""
        return {
            "height": 0, "width": 0, "steps": resolved.steps, "seed": resolved.seed,
            "guidance_scale": resolved.guidance_scale, "sampler": resolved.sampler,
            "attention": resolved.attention, "flow_shift": resolved.flow_shift,
        }

    def mesh_sampling_params(self, resolved: ResolvedMesh) -> SamplingParams:
        return SamplingParams(**self.sampling_fields(resolved))

    # ------------------------------------------------------------ the medium's steps
    def condition(self, carrier: Any, run: ShapeRun) -> Conditioning:
        """These releases ship no text: the pictures are the whole conditioning."""
        return self.encode_prompt(EncodePromptArgs(
            prompt="", guidance_scale=run.spec.guidance_scale, image=run.images or None))

    def solve(self, carrier: Any, run: ShapeRun) -> Any:
        """The noise is drawn here too, so a step replayed after a squeeze starts again."""
        params, spec = run.params, run.spec
        return walk(self, self.init_latents(params), run_schedule(self, params, spec.sigmas),
                    self.fuse_text(carrier), spec.guidance_scale, params.seed,
                    sampler=params.sampler,
                    step_callback=stepping(run.token, run.progress, run.phase.name,
                                           0, spec.steps))

    # The adapter cuts from the fields alone, so the step takes the run's down to them.
    def cut(self, latents: Any, run: ShapeRun) -> Mesh:
        return self.decode_mesh(latents, run.fields)

    @abstractmethod
    def decode_mesh(self, latents: torch.Tensor, fields: Mapping[str, Any]) -> Mesh:
        """Latents to a surface, reading the accepted fields from ``fields``."""


__all__ = ["MeshModel", "Phase", "ShapeRun", "picture_room", "shape_room"]

"""Base for shape adapters: request resolution, accepted fields, per-stage residency."""
from __future__ import annotations

import math
from abc import abstractmethod
from typing import Any, ClassVar, Mapping

import torch

from thenoise.mesh.extract import Mesh
from thenoise.mesh.finish.options import options_from
from thenoise.mesh.options import DEFAULT_MESH_SCALE, fields_of
from thenoise.mesh.spec import OUTPUT_FORMATS, ResolvedMesh, mode_of
from thenoise.models.base import DiffusionModel
from thenoise.models.config import SamplingParams
from thenoise.samplers import check_sampler
from thenoise.utils.lora_roles import check_lora_roles, lora_specs_by_role
from thenoise.utils.spec import check_flow_shift, prefer, resolve_ladder, resolve_seed


class MeshModel(DiffusionModel):
    """A surface model: no pixel canvas."""

    MEDIUM = "mesh"

    REQUIRED_COMPONENTS: ClassVar[tuple[str, ...]] = ()

    CAPABILITIES: ClassVar[Mapping[str, Any]] = {**DiffusionModel.CAPABILITIES,
                                                 "mesh": {"i2d": False, "t2d": False}}

    #: Which of the medium's fields this model varies; a request naming another is refused.
    MESH_FIELDS: ClassVar[tuple[str, ...]] = ()

    #: Stage (`PROMPT`, `SAMPLING`, `CUT`) to the weights it needs resident.
    MESH_RESIDENCY: ClassVar[Mapping[str, tuple[str, ...]]] = {}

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

    def residency(self, part: str) -> tuple[str, ...]:
        """Weights ``part`` needs resident; undeclared is refused."""
        try:
            return self.MESH_RESIDENCY[part]
        except KeyError:
            raise ValueError(f"{self.name} declares no weights for the {part} part of a "
                             f"shape run; it declares "
                             f"{', '.join(sorted(self.MESH_RESIDENCY)) or 'none'}") from None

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

    @abstractmethod
    def decode_mesh(self, latents: torch.Tensor, fields: Mapping[str, Any]) -> Mesh:
        """Latents to a surface, reading the accepted fields from ``fields``."""


__all__ = ["MeshModel"]

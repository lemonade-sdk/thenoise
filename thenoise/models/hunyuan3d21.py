"""Hunyuan3D 2.1 shape adapter."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import torch

from thenoise.dit.hunyuan3d21 import (
    SHAPE_SIGNATURE,
    Hunyuan3D21CodecParams,
    Hunyuan3D21ConditionerParams,
    Hunyuan3D21ShapeParams,
    codec_params,
    conditioner_params,
    load_hunyuan3d21_image_encoder,
    load_hunyuan3d21_shape_codec,
    load_hunyuan3d21_shape_dit,
    shape_params,
)
from thenoise.mesh.extract import Mesh, extract_surface
from thenoise.mesh.octree import sample_sdf
from thenoise.mesh.options import CONDITION, CUT, SAMPLING
from thenoise.mesh.spec import ResolvedMesh
from thenoise.utils.math import time_shift
from thenoise.models.base import (
    Conditioning,
    Step,
    VISION_REF_METHOD,
)
from thenoise.models.config import (
    EncodePromptArgs,
    ModelConfig,
    SamplingParams,
)
from thenoise.models.mesh_base import MeshModel, Phase, picture_room
from thenoise.samplers import sigma_steps
from thenoise.utils.image_tensor import cover_crop

logger = logging.getLogger(__name__)

REFERENCE_SIDE = 518

NEAR_BAND = 0.95


@dataclass(frozen=True)
class Hunyuan3D21SamplingParams(SamplingParams):
    num_latents: int = field(kw_only=True)


class Hunyuan3D21ShapeModel(MeshModel):
    name = "hunyuan3d21"

    REF_METHODS = (VISION_REF_METHOD,)

    CAPABILITIES = {**MeshModel.CAPABILITIES,
                    "mesh": {"i2d": True, "t2d": False}}

    MESH_FIELDS = ("scale", "latents", "octree_resolution", "bounds", "mc_level")

    MESH_PHASES = (
        Phase(CONDITION, ("conditioner",), "condition", picture_room,
              reads=("guidance_scale",)),
        Phase(SAMPLING, ("dit",), "solve",
              reads=("seed", "steps", "sigmas", "flow_shift", "sampler", "optimizations",
                     "lora_specs")),
        Phase(CUT, ("codec",), "cut"),
    )

    SIGNATURE = SHAPE_SIGNATURE

    DEFAULT_PREFS = {**MeshModel.DEFAULT_PREFS,
                     "steps": 30,
                     "guidance_scale": 5.0,
                     "latents": 4096,
                     "octree_resolution": 384,
                     "bounds": 1.01,
                     "mc_level": 1 / 512}

    def prepare_reference(self, image: Image.Image) -> Image.Image:
        """The tower's own fit: a stretched reference would interpolate its position grid."""
        return cover_crop(image, REFERENCE_SIDE, REFERENCE_SIDE)

    def __init__(self, *, config: ModelConfig):
        super().__init__(config=config)
        header = config.header()
        shapes = header.shapes
        self.shape_params: Hunyuan3D21ShapeParams = shape_params(shapes)
        self.conditioner_params: Hunyuan3D21ConditionerParams = conditioner_params(shapes)
        self.codec_params: Hunyuan3D21CodecParams = codec_params(shapes)

        target = self._load_target(config.dit_path)
        logger.info("Loading Hunyuan3D shape DiT from %s", header.path)
        self.dit = load_hunyuan3d21_shape_dit(header, self.shape_params,
                                            device=target, dtype=config.dtype)
        logger.info("Loading its DINOv2 conditioner (%d positions)",
                    self.conditioner_params.num_tokens)
        self.conditioner = load_hunyuan3d21_image_encoder(
            header, self.conditioner_params, device=target, dtype=config.dtype)
        logger.info("Loading its shape codec (%d latent layers)", self.codec_params.layers)
        self.codec = load_hunyuan3d21_shape_codec(header, self.codec_params,
                                                device=target, dtype=config.dtype)

        self.memory.register("dit", self.dit)
        self.memory.register("conditioner", self.conditioner)
        self.memory.register("codec", self.codec)
        logger.info("Hunyuan3D shape model ready on %s (%s)", config.device, config.dtype)

    # ------------------------------------------------------------ kernels
    def encode_prompt(self, args: EncodePromptArgs) -> Conditioning:
        """No text: the reference picture is the only conditioning."""
        images = self.conditioned_images(args)
        if not images:
            raise ValueError(f"{self.name} conditions on a picture: an image is required")
        cond = self.conditioner(images, self.dtype)
        null = (self.conditioner.unconditional(cond) if args.guidance_scale > 1.0
                else None)
        return Conditioning(cond=cond, null=null)

    def init_latents(self, params: Hunyuan3D21SamplingParams) -> torch.Tensor:
        dev = torch.device(self.device)
        generator = torch.Generator(device=dev).manual_seed(params.seed)
        shape = (1, params.num_latents, self.shape_params.in_channels)
        return torch.randn(shape, generator=generator, device=dev, dtype=self.dtype)

    def mesh_work(self, fields: Mapping[str, Any]) -> int:
        """Tokens, because attention over them is quadratic."""
        return fields["latents"]

    def mesh_sampling_params(self, resolved: ResolvedMesh) -> Hunyuan3D21SamplingParams:
        return Hunyuan3D21SamplingParams(**self.sampling_fields(resolved),
                                         num_latents=resolved.fields["latents"])

    def schedule(self, params: Hunyuan3D21SamplingParams) -> list[Step]:
        """``Step.t`` is the sigma. A requested grid replaces this in ``run_schedule``."""
        grid = torch.linspace(1.0, 0.0, params.steps + 1).tolist()
        shift = params.flow_shift
        if shift is not None:
            self.warn_off_release_ladder(shift, "its uniform ladder shifted, where the "
                                                "released sampler shifts nothing")
            grid = [time_shift(one, shift) for one in grid]
        return sigma_steps(grid, torch.device(self.device), torch.float32)

    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        predicted = self._velocity(latents, t, cond.cond)
        if guidance_scale > 1.0 and cond.null is not None:
            unguided = self._velocity(latents, t, cond.null)
            return unguided + guidance_scale * (predicted - unguided)
        return predicted

    def _velocity(self, latents: torch.Tensor, sigma: torch.Tensor,
                  context: torch.Tensor) -> torch.Tensor:
        """The DiT counts up and predicts ``x0 - noise``, so clock and flow both invert."""
        t = (1.0 - sigma).expand(latents.shape[0])
        return -self.dit(latents, t, context)

    # ------------------------------------------------------------ the mesh half
    def sdf_function(self, latents: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """One refinement for the volume; the codec's field is inside-positive."""
        tokens = self.codec.tokens(latents / self.codec.scale_factor)

        def sdf(points: torch.Tensor) -> torch.Tensor:
            return -self.codec.sdf(tokens, points[None])[0]

        return sdf

    def decode_mesh(self, latents: torch.Tensor, fields: Mapping[str, Any]) -> Mesh:
        level, bounds = fields["mc_level"], fields["bounds"]
        volume = sample_sdf(self.sdf_function(latents), fields["octree_resolution"],
                            device=self.device, bounds=bounds, level=level, band=NEAR_BAND)
        mesh = extract_surface(volume)
        if mesh.is_empty:
            seen = latents.float()
            raise RuntimeError(
                f"no corner changed sign across level {level}: the field spanned "
                f"{volume.span()} over {volume.queries} queries of "
                f"±{bounds}, latents mean {seen.mean():.3f} std {seen.std():.3f}")
        return mesh


__all__ = ["Hunyuan3D21ShapeModel"]

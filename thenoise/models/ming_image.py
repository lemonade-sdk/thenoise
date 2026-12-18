"""Ming-Image 0.1 adapter — Lumina DiT, two conditioning tensors per branch, RGBA.

``Step.t`` carries sigma; the DiT's timestep is ``1 - sigma`` and the velocity is the
negated DiT output.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from thenoise.dit.lumina.keys import LORA_ALIASES, has_learned_pad_tokens, is_s3dit
from thenoise.dit.ming_image import sampling as ming_sampling
from thenoise.dit.ming_image.utils import load_ming_dit
from thenoise.text_encoders.ming_image import encode_ming_prompt, load_ming_text_encoder
from thenoise.models.base import (
    Conditioning,
    Step,
)
from thenoise.models.pixel_base import PixelModel
from thenoise.models.config import EncodePromptArgs, ModelConfig, SamplingParams
from thenoise.upscale import UpscalerSpec
from thenoise.utils.c2s import C2SSupport, C2SView, Spectrum
from thenoise.utils.lora_names import QKV
from thenoise.utils.math import round_up
from thenoise.utils.optimizations import COARSE_PHASE
from thenoise.utils.safetensors import Header
from thenoise.vae import load_ming_vae

logger = logging.getLogger(__name__)


@dataclass
class MingConditioning(Conditioning):
    """``Conditioning`` plus each branch's ``direct_context`` (``[1, n_text, dim]``,
    already at DiT width)."""

    cond_extra: Optional[torch.Tensor] = None
    null_extra: Optional[torch.Tensor] = None


def _branch(extra: Optional[torch.Tensor]) -> Optional[list]:
    """The DiT's per-sample list form of a branch's extra tensor (``None`` kept)."""
    return None if extra is None else [extra[0]]


class MingImageModel(PixelModel):
    name = "ming_image"

    # Defaults at the 1024 bucket it was trained on; the schedule's shift is
    # resolution dependent.
    DEFAULT_PREFS = {
        **PixelModel.DEFAULT_PREFS,
        "steps": 12,
        "guidance_scale": 1.0,
        "sampler": "euler",
    }

    #: Coarse early steps are on offer: fitted on this codec's latents,
    #: awaiting validation on hardware.
    EXTRA_OPTIMIZATIONS = (COARSE_PHASE,)

    LATENT_UPSCALE = UpscalerSpec("vae-round-trip", scale=2)

    lora_aliases = (QKV, *LORA_ALIASES)

    @classmethod
    def detect(cls, header: Header) -> bool:
        """S3-DiT signature; Ming-Image zero-fills and masks its padding, so it ships
        no learned pad tokens."""
        return is_s3dit(header.names) and not has_learned_pad_tokens(header.names)

    def __init__(self, *, config: ModelConfig):
        super().__init__(config=config)

        self.dit = load_ming_dit(self.header,
                                 device=self._load_target(self.dit_path),
                                 dtype=config.dtype)

        # The BailingMM2 conditioner; its tokenizer travels inside the file.
        logger.info("Loading Ming-Image text encoder from %s", config.text_encoder_path)
        self.text_encoder, self.tokenizer = load_ming_text_encoder(
            config.text_encoder_path,
            device=self._load_target(config.text_encoder_path),
            dtype=config.dtype,
        )

        logger.info("Loading Ming-Image VAE from %s", config.vae_path)
        self.vae = load_ming_vae(self.vae_path, device=self._load_target(self.vae_path))

        self.memory.register("dit", self.dit)
        self.memory.register("text_encoder", self.text_encoder)
        self.memory.register("vae", self.vae)

        logger.info("Ming-Image model ready on %s (%s)", config.device, config.dtype)

    # ------------------------------------------------------------ kernels
    def encode_prompt(self, args: EncodePromptArgs) -> Conditioning:
        if args.image is not None:
            raise ValueError(
                "Ming-Image editing is not implemented: the released file's image "
                "tower (vision.* / linear_proj.*) is not loaded, so there is nothing "
                "to condition on. Text-to-image only."
            )
        cond, cond_extra = self._encode_prompt(args.prompt)
        null = null_extra = None
        if args.guidance_scale > 1.0:
            if args.negative_prompt:
                logger.info(
                    "Ming-Image ignores --negative-prompt: its unconditional branch "
                    "is the conditioning zeroed out, not a second encode (the "
                    "reference deprecates the negative prompt)."
                )
            # The vendor's ``negative = condition * 0``; the branch's RoPE table is
            # built from these shapes.
            null = torch.zeros_like(cond)
            null_extra = torch.zeros_like(cond_extra)
        return MingConditioning(
            cond=cond, cond_extra=cond_extra, null=null, null_extra=null_extra
        )

    def _encode_prompt(self, prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(cap_feats [1, 256, cap_feat_dim], direct_context [1, P, dim])``."""
        return encode_ming_prompt(
            self.text_encoder, self.tokenizer, prompt, dtype=self.dtype
        )

    def init_latents(self, params: SamplingParams) -> torch.Tensor:
        dev = torch.device(self.device)
        # The DiT patchifies the VAE latent itself, so the VAE's geometry is the noise's.
        shape = (
            1, self.vae.z_dim,
            params.height // self.vae.spatial_compression,
            params.width // self.vae.spatial_compression,
        )
        generator = torch.Generator(device=dev).manual_seed(params.seed)
        return torch.randn(shape, generator=generator, device=dev, dtype=self.dtype)

    def prepare_latent(
        self,
        latents: torch.Tensor,
        cond: Conditioning,
        params: SamplingParams,
    ) -> torch.Tensor:
        # The DiT expects an F (frame) axis: [B, C, H, W] -> [B, C, 1, H, W].
        latents = latents.unsqueeze(2)
        self._cond0 = cond.cond[0]
        self._branch = _branch(getattr(cond, "cond_extra", None))
        if cond.null is not None:
            self._null0 = cond.null[0]
            self._null_branch = _branch(getattr(cond, "null_extra", None))
        else:
            self._null0 = self._null_branch = None
        self.on_c2s_grid((latents.shape[-2], latents.shape[-1]), latents)
        return latents

    def c2s_support(self) -> C2SSupport:
        # Fitted with scripts/c2s_fit_spectrum.py; the walk is the canonical
        # latent plus a singleton F axis, so the identity fit frame is exact.
        # The DiT patchifies the canvas itself; coarse grids stay divisible.
        return C2SSupport(Spectrum(A_sp=142.63, beta_sp=1.426),
                          name="ming_image", spatial_align=self.dit.patch_size)

    def c2s_view(self, params: SamplingParams) -> C2SView:
        """The walk carries a singleton frame axis the spectral ops would
        mistake for the temporal one: the canvas is the 4D canonical latent.
        """
        sc = self.vae.spatial_compression
        return C2SView((params.height // sc, params.width // sc),
                       lambda x, grid: x.squeeze(2),
                       lambda canvas: canvas.unsqueeze(2))

    def on_c2s_grid(self, grid: tuple[int, ...], x: torch.Tensor) -> None:
        # Per-branch RoPE follows the grid: each branch's positions depend on
        # its own caption length, and the negative table keeps its own key.
        self.dit.prepare_rope([x[0]], [self._cond0], self._branch)
        if self._null0 is not None:
            self.dit.prepare_rope([x[0]], [self._null0], self._null_branch,
                                  key="_neg", clear=False)

    def schedule(self, params: SamplingParams) -> list[Step]:
        dev = torch.device(self.device)
        sigmas = ming_sampling.get_sigmas(params.steps, params.height, params.width,
                                        dev, self.ladder_shift(params))
        # ``Step.t`` carries the sigma grid; the model timestep ``t = 1 - sigma`` is
        # derived in ``denoise_step``.
        return [
            Step(t=sigmas[i], delta=sigmas[i] - sigmas[i + 1])
            for i in range(params.steps)
        ]

    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        dev = torch.device(self.device)
        x_list = [latents[0]]  # [C, 1, H, W]
        cap = [cond.cond[0]]   # [n, cap_feat_dim]
        extra = _branch(getattr(cond, "cond_extra", None))
        # ``t`` is sigma (see ``schedule``); the DiT's model timestep is ``1 - sigma``.
        t_full = torch.full((1,), 1.0 - float(t), device=dev, dtype=latents.dtype)

        # The reference integrates the negated DiT output and the Euler loop
        # subtracts, so ``v = -out``.
        pos = self.dit(x_list, t_full, cap, extra)[0].unsqueeze(0)  # [1, C, 1, H, W]
        v_pos = -pos
        if guidance_scale > 1.0 and cond.null is not None:
            neg = self.dit(
                x_list,
                t_full,
                [cond.null[0]],
                _branch(getattr(cond, "null_extra", None)),
                rope_key="_neg",
            )[0].unsqueeze(0)
            v_uncond = -neg
            v = v_uncond + guidance_scale * (v_pos - v_uncond)
        else:
            v = v_pos
        return v

    def finalize_latent(self, latents: torch.Tensor, params: SamplingParams) -> torch.Tensor:
        # [B, C, 1, H, W] -> [B, C, H, W]
        return latents.squeeze(2)

    def resolve_size(self, width: int, height: int) -> tuple[int, int]:
        # Pixel dims must be a multiple of the VAE compression * DiT patch size.
        align = self.vae.spatial_compression * self.dit.patch_size
        return round_up(width, align), round_up(height, align)


__all__ = ["MingConditioning", "MingImageModel"]

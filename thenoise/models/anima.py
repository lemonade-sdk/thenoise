"""Anima (Cosmos-Predict2 2B text2image) adapter."""
from __future__ import annotations

import logging

import torch

from thenoise.dit.anima import utils as anima_utils
from thenoise.dit.anima import sampling as anima_sampling
from thenoise.dit.anima.strategy import AnimaTextEncodingStrategy, AnimaTokenizeStrategy
from thenoise.models.base import (
    Conditioning,
    Step,
)
from thenoise.models.pixel_base import PixelModel
from thenoise.models.config import EncodePromptArgs, ModelConfig, SamplingParams
from thenoise.upscale import UpscalerSpec
from thenoise.utils.c2s import C2SSupport, C2SView
from thenoise.utils.math import round_up
from thenoise.utils.optimizations import COARSE_PHASE
from thenoise.utils.text_encoder import load_qwen3_text_encoder, load_t5_tokenizer
from thenoise.vae import load_qwen_vae
from thenoise.vae.qwen_image import QWEN_IMAGE_VAE_SPECTRUM

logger = logging.getLogger(__name__)


class AnimaModel(PixelModel):
    name = "anima"

    #: Coarse early steps are on offer: fitted on the Qwen-Image codec krea2
    #: shares, awaiting validation on hardware.
    EXTRA_OPTIMIZATIONS = (COARSE_PHASE,)

    # Defaults for the turbo version
    DEFAULT_PREFS = {
        **PixelModel.DEFAULT_PREFS,
        "steps": 8,
        "guidance_scale": 1,
        "flow_shift": 3.0,
    }

    SIGNATURE = anima_utils.ANIMA_SIGNATURE

    LATENT_UPSCALE = UpscalerSpec("sesqui:wan21")

    def __init__(
        self,
        *,
        config: ModelConfig,
    ):
        super().__init__(config=config)

        self.dit = anima_utils.load_anima_model(
            self._load_target(self.dit_path),
            self.header,
            dit_weight_dtype=config.dtype,
        )

        # Text encoder (Qwen3-0.6B) + tokenizers.
        logger.info("Loading Anima text encoder from %s", config.text_encoder_path)
        self.text_encoder, self.qwen3_tokenizer = load_qwen3_text_encoder(
            config.text_encoder_path, dtype=config.dtype, device=self._load_target(config.text_encoder_path)
        )
        self.t5_tokenizer = load_t5_tokenizer(None)

        self.tokenize_strategy = AnimaTokenizeStrategy(
            qwen3_tokenizer=self.qwen3_tokenizer,
            t5_tokenizer=self.t5_tokenizer,
            qwen3_max_length=512,
            t5_max_length=512,
        )
        self.encoding_strategy = AnimaTextEncodingStrategy()

        self.vae = load_qwen_vae(self.vae_path, device=self._load_target(self.vae_path))

        self.memory.register("dit", self.dit)
        self.memory.register("text_encoder", self.text_encoder)
        self.memory.register("vae", self.vae)

        logger.info("Anima model ready on %s (%s)", config.device, config.dtype)

    # ------------------------------------------------------------ kernels
    def encode_prompt(
        self,
        args: EncodePromptArgs,
    ) -> Conditioning:
        """Raw Qwen3/T5 embeddings; the DiT-side fusion happens in ``fuse_text``."""
        dev = torch.device(self.device)
        cond = self._encode_raw(args.prompt, dev)
        null = (
            self._encode_raw(args.negative_prompt, dev)
            if args.guidance_scale > 1.0
            else None
        )
        return Conditioning(cond=cond, null=null)

    def _encode_raw(self, prompt: str, dev: torch.device):
        """Tokenize -> Qwen3 encode -> ``[prompt_embeds, qwen3_mask, t5_ids, t5_mask]``."""
        tokens = self.tokenize_strategy.tokenize(prompt)
        return self.encoding_strategy.encode_tokens(
            self.tokenize_strategy, [self.text_encoder], tokens
        )

    def fuse_text(self, cond: Conditioning) -> Conditioning:
        """DiT-side fusion: raw embeddings -> LLM-adapter cross-attention conditioning."""
        dev = torch.device(self.device)
        fused = self._fuse_raw(cond.cond, dev)
        null = self._fuse_raw(cond.null, dev) if cond.null is not None else None
        return Conditioning(cond=fused, null=null)

    def _fuse_raw(self, embed, dev: torch.device) -> torch.Tensor:
        """DiT LLM-adapter cross-attention embedding (bf16)."""
        crossattn_emb = self.dit._preprocess_text_embeds(
            source_hidden_states=embed[0].to(dev),
            target_input_ids=embed[2].to(dev),
            target_attention_mask=embed[3].to(dev),
            source_attention_mask=embed[1].to(dev),
        )
        crossattn_emb[~embed[3].bool()] = 0
        return crossattn_emb.to(torch.bfloat16)

    def init_latents(self, params: SamplingParams) -> torch.Tensor:
        dev = torch.device(self.device)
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
        # The Anima DiT expects a frame axis: [B, C, H, W] -> [B, C, 1, H, W].
        # RoPE depends only on (T, H, W), so it follows the grid in on_c2s_grid.
        latents = latents.unsqueeze(2)
        self.on_c2s_grid((latents.shape[-2], latents.shape[-1]), latents)
        return latents

    def c2s_support(self) -> C2SSupport:
        return C2SSupport(QWEN_IMAGE_VAE_SPECTRUM, name="anima",
                          spatial_align=self.dit.patch_spatial)

    def c2s_view(self, params: SamplingParams) -> C2SView:
        """The walk carries a singleton frame axis the spectral ops would
        mistake for the temporal one: the canvas is the 4D canonical latent.
        """
        sc = self.vae.spatial_compression
        target = (params.height // sc, params.width // sc)
        return C2SView(target,
                       lambda x, grid: x.squeeze(2),
                       lambda canvas: canvas.unsqueeze(2))

    def on_c2s_grid(self, grid: tuple[int, ...], x: torch.Tensor) -> None:
        self.dit.pos_embedder.clear()
        self.dit.pos_embedder.store("emb", x.shape, x.device, dtype=self.dtype)

    def schedule(self, params: SamplingParams) -> list[Step]:
        dev = torch.device(self.device)
        timesteps, sigmas = anima_sampling.get_timesteps_sigmas(
            params.steps, self.ladder_shift(params), dev)
        timesteps = (timesteps / 1000).to(dev, dtype=self.dtype)
        sigmas = sigmas.to(dev)
        return [
            Step(t=timesteps[i], delta=sigmas[i] - sigmas[i + 1])
            for i in range(len(sigmas) - 1)
        ]

    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        t_expand = t.expand(latents.shape[0])
        noise_pred = self.dit(latents, t_expand, cond.cond)
        if guidance_scale > 1.0 and cond.null is not None:
            uncond = self.dit(latents, t_expand, cond.null)
            noise_pred = uncond + guidance_scale * (noise_pred - uncond)
        return noise_pred

    def finalize_latent(self, latents: torch.Tensor, params: SamplingParams) -> torch.Tensor:
        # [B, C, 1, H, W] -> [B, C, H, W]
        return latents.squeeze(2)

    def resolve_size(self, width: int, height: int) -> tuple[int, int]:
        # Pixel dims must be a multiple of the VAE compression * DiT patch size.
        align = self.vae.spatial_compression * self.dit.patch_spatial
        return round_up(width, align), round_up(height, align)

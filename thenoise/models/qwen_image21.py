"""Qwen-Image 2.1 adapter — single-stream DiT with a causal text/reference prefix.

Qwen3-VL-8B conditioner, Wan-2.2-layout 64-channel/16x RGBA VAE. The latent is the
DiT's own input: ``img_in`` takes the VAE's 64 channels directly and one token is one
latent cell, so there is no pack/unpack step and ``prepare_latent``/
``finalize_latent`` only move it.

Editing feeds the reference in twice: as vision tokens to the text encoder, and as a
VAE latent spliced into the DiT's text stream at the slot the tokenizer recorded. The
whole text + reference prefix is modulated at ``t = 0`` and is causally upstream of
the target, so its K/V are step-invariant and the KV cache is exact. That timestep-zero
conditioning is architectural, so ``index_timestep_zero`` is the only reference method.

The two halves of an edit are kept in step by construction: both are fitted by the
same ``prepare_reference``, so the vision tokens removed and the latent tokens
replacing them describe the same picture (one vision token per 32x32 pixels, one
latent cell per 16x16 — hence the 32-pixel alignment of both).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from thenoise.dit.qwen_image21 import sampling as qwen21_sampling
from thenoise.dit.qwen_image21.encoder import (
    QwenImage21TextEncoder,
    load_qwen_image21_text_encoder,
)
from thenoise.dit.qwen_image21.models import QwenImage21Params, QwenImage21Sequence
from thenoise.dit.qwen_image21.utils import (
    QWEN_IMAGE21_SIGNATURE,
    detect_params,
    load_qwen_image21_dit,
)
from thenoise.models.base import (
    LATENT_REF_METHODS,
    VISION_REF_METHOD,
    Conditioning,
    Step,
)
from thenoise.models.pixel_base import PixelModel, expect_latent_width
from thenoise.models.config import EncodePromptArgs, ModelConfig, SamplingParams
from thenoise.upscale import UpscalerSpec
from thenoise.utils.image_tensor import ReferenceSizing
from thenoise.utils.c2s import C2SSupport, Spectrum
from thenoise.utils.lora_names import GATE_UP
from thenoise.utils.math import round_up
from thenoise.utils.optimizations import COARSE_PHASE, DEFAULT_OPTIMIZATIONS, KVCACHE
from thenoise.vae import load_wan22_vae

logger = logging.getLogger(__name__)


@dataclass
class QwenImage21Conditioning(Conditioning):
    """``Conditioning`` plus the per-branch reference-image token slots.

    ``cond_slots[i]`` is the index in ``cond`` where the ``i``-th reference latent is
    spliced into the text stream. They are per-branch because the two prompts have
    different lengths.
    """

    cond_slots: Optional[List[int]] = None
    null_slots: Optional[List[int]] = None


class QwenImage21Model(PixelModel):
    name = "qwen_image21"

    #: Coarse early steps are on offer: fitted on this engine's qwen 2.1 latents
    #: (the wan-lineage codec gives this family its own, steeper spectrum).
    EXTRA_OPTIMIZATIONS = (COARSE_PHASE,)

    DEFAULT_PREFS = {
        **PixelModel.DEFAULT_PREFS,
        "steps": 8,
        "guidance_scale": 1.0,
        "sampler": "euler",
        "ref_method": "index_timestep_zero",
        "sigmas": [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568],
        "optimizations": (*DEFAULT_OPTIMIZATIONS, KVCACHE),
    }

    CAPABILITIES = {**PixelModel.CAPABILITIES,
                    "image": {**PixelModel.CAPABILITIES["image"], "i2i": True}}
    # Qwen2.5-VL was built multimodal, so the same reference can be read by the
    # conditioner instead of encoded: a hint rather than a canvas to repaint.
    REF_METHODS = LATENT_REF_METHODS + (VISION_REF_METHOD,)

    LATENT_UPSCALE = UpscalerSpec("qwen21:transcode")

    # The step-invariant slice is the LEADING text/reference prefix (target last).
    KV_CACHED_SLICE = "prefix"

    # 32 px: a reference latent replaces whole 32x32 vision tokens, as in ``resolve_size``.
    REFERENCE_SIZING = ReferenceSizing(align=32)

    #: Its per-run ``modulation`` and zero-centred ``txt_in.text_norm``, over the
    #: family's projections.
    SIGNATURE = QWEN_IMAGE21_SIGNATURE

    def __init__(self, *, config: ModelConfig):
        super().__init__(config=config)

        self.params: QwenImage21Params = detect_params(self.header)
        self.dit = load_qwen_image21_dit(
            self.header, self.params,
            device=self._load_target(self.dit_path), dtype=config.dtype
        )

        # A fused-MLP checkpoint needs a LoRA's split SwiGLU names fused onto gate_up.
        self.lora_aliases = (GATE_UP,) if self.params.fused_mlp else ()

        # Per-run state, filled in by ``prepare_latent``.
        self._seqs: dict[str, QwenImage21Sequence] = {}

        logger.info("Loading Qwen-Image 2.1 text encoder (Qwen3-VL-8B) from %s", config.text_encoder_path)
        self.text_encoder: QwenImage21TextEncoder = load_qwen_image21_text_encoder(
            config.text_encoder_path, dtype=config.dtype, device=self._load_target(config.text_encoder_path)
        )

        self.vae = load_wan22_vae(self.vae_path, device=self._load_target(self.vae_path))
        expect_latent_width(self.params.in_channels, self.vae.z_dim)

        self.memory.register("dit", self.dit)
        self.memory.register("text_encoder", self.text_encoder)
        self.memory.register("vae", self.vae)

        logger.info("Qwen-Image 2.1 model ready on %s (%s)", config.device, config.dtype)

    # ------------------------------------------------------------ kernels
    def encode_prompt(self, args: EncodePromptArgs) -> Conditioning:
        """Prompt (and, when editing, the references) -> embeddings + image slots.

        One prompt at a time needs no padding, so there is no attention mask: the
        DiT splices the reference latents into the vision tokens' places.
        """
        images = self.conditioned_images(args)
        cond, cond_slots = self.text_encoder(args.prompt, images)
        null = null_slots = None
        if args.guidance_scale > 1.0:
            null, null_slots = self.text_encoder(args.negative_prompt, images)
        return QwenImage21Conditioning(
            cond=cond, null=null, cond_slots=cond_slots, null_slots=null_slots
        )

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
        ref: Optional[torch.Tensor] = None,
        ref_method: str = "index",
    ) -> torch.Tensor:
        """Build each branch's causal sequence once for the run and keep the latent.

        The sequence holds the *projected* text + reference tokens and their RoPE
        table, so a denoise step is only the target-image tokens plus the block loop.
        Each branch gets its own, keyed ``cond`` / ``uncond`` like the KV caches.
        """
        dev = torch.device(self.device)
        x = latents.to(device=dev, dtype=self.dtype)

        refs = None
        if ref is not None:
            refs = [self.pack_reference_latent(r, ref_method, ref_index=i + 1)[0]
                    for i, r in enumerate(ref)]

        self._seqs = {
            "cond": self.dit.build_sequence(
                x, cond.cond, refs, getattr(cond, "cond_slots", None),
                name="seq", dtype=self.dtype,
            )
        }
        if cond.null is not None:
            self._seqs["uncond"] = self.dit.build_sequence(
                x, cond.null, refs, getattr(cond, "null_slots", None),
                name="seq_uncond", dtype=self.dtype,
            )
        self._c2s_refs = refs
        self._grid = tuple(int(s) for s in x.shape[-2:])

        self.start_kv_caches(
            cacheable=self._seqs["cond"].prefix is not None,  # text also caches in T2I
            has_uncond=params.guidance_scale > 1.0 and "uncond" in self._seqs,
        )
        return x

    def schedule(self, params: SamplingParams) -> list[Step]:
        # One token per latent cell, so the shift's token count is the 16x grid.
        comp = self.vae.spatial_compression
        image_seq_len = (params.height // comp) * (params.width // comp)
        ts = qwen21_sampling.get_schedule(params.steps, image_seq_len,
                                       flow_shift=self.ladder_shift(params))
        return [Step(t=ts[i], delta=ts[i] - ts[i + 1]) for i in range(params.steps)]

    def c2s_support(self) -> C2SSupport:
        # Fitted with scripts/c2s_fit_spectrum.py (qi21 corpora, 270 images).
        return C2SSupport(Spectrum(A_sp=423.09, beta_sp=2.359), name="qwen_image21")

    def _fit_grid(self, latents: torch.Tensor, cond: Conditioning) -> None:
        """Rebuild both branches' causal sequences when a coarse jump moved the
        grid — their rope tables embed the target tokens. Refs come from what
        prepare stashed; text and slots from this step's conditioning.
        """
        grid = tuple(int(s) for s in latents.shape[-2:])
        if grid == self._grid:
            return
        self._grid = grid
        self._seqs = {"cond": self.dit.build_sequence(
            latents, cond.cond, self._c2s_refs, getattr(cond, "cond_slots", None),
            name="seq", dtype=self.dtype)}
        if cond.null is not None:
            self._seqs["uncond"] = self.dit.build_sequence(
                latents, cond.null, self._c2s_refs, getattr(cond, "null_slots", None),
                name="seq_uncond", dtype=self.dtype)
        # The rebuilt sequence is a new total length: the K/V buffers were sized
        # for the old grid, so drop them and let this step refill.
        self.refill_kv_caches()

    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        """One DiT forward (+ CFG) returning the velocity, in canonical latent form."""
        dev = torch.device(self.device)
        self._fit_grid(latents, cond)
        t_full = torch.full((1,), float(t), dtype=latents.dtype, device=dev)
        with torch.autocast(device_type=dev.type, dtype=self.dtype):
            pos = self.dit(latents, t_full, self._seqs["cond"], self.kv_cache("cond"))
            if guidance_scale > 1.0 and "uncond" in self._seqs:
                neg = self.dit(latents, t_full, self._seqs["uncond"], self.kv_cache("uncond"))
                v = neg + guidance_scale * (pos - neg)
            else:
                v = pos
        return v

    def finalize_latent(self, latents: torch.Tensor, params: SamplingParams) -> torch.Tensor:
        self.end_kv_caches()
        self._seqs = {}
        self._c2s_refs = None
        return latents

    def resolve_size(self, width: int, height: int) -> tuple[int, int]:
        """Align to 32 pixels: two latent cells, and one Qwen3-VL vision token.

        The edit path needs the extra factor: the reference latent replaces whole
        32x32 vision tokens.
        """
        align = 2 * self.vae.spatial_compression
        return round_up(width, align), round_up(height, align)

    # ------------------------------------------------------------ editing
    def encode_reference(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode input pixels (``[C,H,W]`` in [-1, 1]) -> canonical reference latent."""
        return self.vae.encode_pixels_to_latents(pixels.unsqueeze(0))

    def pack_reference_latent(
        self,
        latents: torch.Tensor,
        method: str = "index_timestep_zero",
        ref_index: int = 1,
    ) -> Tuple[torch.Tensor, None]:
        """Validate the reference method and hand back the latent unchanged."""
        if method != "index_timestep_zero":
            raise ValueError(
                f"unsupported ref_latents_method {method!r}; Qwen-Image 2.1 always "
                "conditions its text/reference prefix at timestep zero"
            )
        dev = torch.device(self.device)
        return latents.to(device=dev, dtype=self.dtype), None


__all__ = ["QwenImage21Conditioning", "QwenImage21Model"]

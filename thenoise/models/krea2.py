"""Krea 2 (K2) adapter."""
from __future__ import annotations

import logging
import math
import re

import torch
from einops import rearrange

from thenoise.dit.krea2 import utils as krea2_utils
from thenoise.dit.krea2.sampling import encode_prompts, prepare, timesteps
from thenoise.models.base import (
    VISION_REF_METHOD,
    Conditioning,
    Step,
)
from thenoise.models.pixel_base import PixelModel
from thenoise.models.config import EncodePromptArgs, ModelConfig, SamplingParams
from thenoise.upscale import UpscalerSpec
from thenoise.utils.c2s import C2SSupport, C2SView
from thenoise.utils.image_tensor import ReferenceSizing
from thenoise.utils.lora_names import Alias
from thenoise.utils.math import round_up
from thenoise.utils.optimizations import COARSE_PHASE
from thenoise.utils.safetensors import Signature
from thenoise.vae import load_qwen_vae
from thenoise.vae.qwen_image import QWEN_IMAGE_VAE_SPECTRUM

logger = logging.getLogger(__name__)

#: Diffusers' names for each block and the layers in it, as diffusers' own Krea 2 LoRA
#: conversion maps them. Every layer keeps its rows, so each name is the whole layer.
_DIFFUSERS_BLOCKS = (
    (r"blocks\.(\d+)", r"transformer_blocks.\1"),
    (r"txtfusion\.(layerwise_blocks|refiner_blocks)\.(\d+)", r"text_fusion.\1.\2"),
)
_DIFFUSERS_BLOCK_LAYERS = (
    ("attn.wq", "attn.to_q"), ("attn.wk", "attn.to_k"), ("attn.wv", "attn.to_v"),
    ("attn.wo", "attn.to_out.0"), ("attn.gate", "attn.to_gate"),
    ("mlp.gate", "ff.gate"), ("mlp.up", "ff.up"), ("mlp.down", "ff.down"),
)
_DIFFUSERS_LAYERS = (
    ("first", "img_in"), ("last.linear", "final_layer.linear"),
    ("tmlp.0", "time_embed.linear_1"), ("tmlp.2", "time_embed.linear_2"),
    ("tproj.1", "time_mod_proj"), ("txtmlp.1", "txt_in.linear_1"),
    ("txtmlp.3", "txt_in.linear_2"), ("txtfusion.projector", "text_fusion.projector"),
)


class Krea2Model(PixelModel):
    name = "krea2"

    #: Coarse early steps are on offer: fitted on the Qwen-Image codec anima
    #: shares, awaiting validation on hardware.
    EXTRA_OPTIMIZATIONS = (COARSE_PHASE,)

    #: The μ the distilled checkpoint was trained at, which is how the release states it;
    #: the wire's field is linear, so the declaration below is its exponential.
    DEFAULT_MU = 1.15

    # Model-owned defaults, including the schedule shaping constants below.
    DEFAULT_PREFS = {
        **PixelModel.DEFAULT_PREFS,
        "steps": 8,
        "guidance_scale": 1.0,
        "ref_method": VISION_REF_METHOD,
        "flow_shift": math.exp(DEFAULT_MU),
    }

    CAPABILITIES = {**PixelModel.CAPABILITIES,
                    "image": {**PixelModel.CAPABILITIES["image"], "i2i": True}}
    # The single-stream DiT has no way to carry reference tokens, so a reference is
    # read by the Qwen3-VL conditioner it already ships with and nothing else.
    REF_METHODS = (VISION_REF_METHOD,)

    LATENT_UPSCALE = UpscalerSpec("sesqui:wan21")

    # One merged vision token per 32 px, and about 144 of them per picture at this
    # area: the conditioner's text window is 512, so a reference is a hint by design.
    REFERENCE_SIZING = ReferenceSizing(cap=384 * 384, align=32)
    DEFAULT_Y1 = 0.5
    DEFAULT_Y2 = 1.15

    # Resolution-aware schedule interpolation endpoints (image-token counts).
    DEFAULT_MINRES = 256
    DEFAULT_MAXRES = 1280

    #: The prompt's own two streams, which nothing else here has.
    SIGNATURE = Signature("Krea2 DiT", prefixes=("txtfusion.", "txtmlp."))

    lora_aliases = (
        *(Alias(rf"{block}\.{re.escape(ours)}", (f"{theirs_block}.{theirs}",))
          for block, theirs_block in _DIFFUSERS_BLOCKS for ours, theirs in _DIFFUSERS_BLOCK_LAYERS),
        *(Alias(re.escape(ours), (theirs,)) for ours, theirs in _DIFFUSERS_LAYERS),
    )

    def __init__(
        self,
        *,
        config: ModelConfig,
    ):
        super().__init__(config=config)

        self.dit = krea2_utils.load_krea2_dit(
            self.header,
            device=self._load_target(self.dit_path),
            dtype=config.dtype,
        )

        logger.info("Loading Krea 2 text encoder from %s", config.text_encoder_path)
        self.encoder = krea2_utils.load_krea2_text_encoder(
            config.text_encoder_path,
            dtype=config.dtype,
            device=self._load_target(config.text_encoder_path),
            tokenizer_dir=krea2_utils.find_tokenizer_dir(config.text_encoder_path),
        )

        self.vae = load_qwen_vae(self.vae_path, device=self._load_target(self.vae_path))

        # Cached: the schedule needs the compression per token.
        self._compression = self.vae.spatial_compression

        self.memory.register("dit", self.dit)
        self.memory.register("text_encoder", self.encoder)
        self.memory.register("vae", self.vae)

        logger.info("Krea 2 model ready on %s (%s)", config.device, config.dtype)

    # ------------------------------------------------------------ kernels
    def encode_prompt(
        self,
        args: EncodePromptArgs,
    ) -> Conditioning:
        """Raw prompt embeddings; the DiT-side fusion happens in ``fuse_text``.

        A reference is shown to both branches, so guidance measures the words.
        """
        cfg = args.guidance_scale > 1.0
        txt, txtmask, untxt, untxtmask = encode_prompts(
            self.encoder, [args.prompt], [args.negative_prompt], cfg=cfg,
            images=self.conditioned_images(args),
        )
        return Conditioning(
            cond=txt, cond_mask=txtmask, null=untxt, null_mask=untxtmask
        )

    def fuse_text(self, cond: Conditioning) -> Conditioning:
        """DiT text fusion: raw embeddings -> cross-attention conditioning.

        Fusion depends on the (LoRA-adjusted) DiT weights, so it runs after
        ``switch_loras``, and its result is reused across every denoise step.
        """
        dev = torch.device(self.device)
        txt_fused = self.dit.fuse_text(
            cond.cond.to(device=dev, dtype=self.dtype),
            cond.cond_mask.to(device=dev),
        )
        untxt_fused = None
        if cond.null is not None:
            untxt_fused = self.dit.fuse_text(
                cond.null.to(device=dev, dtype=self.dtype),
                cond.null_mask.to(device=dev),
            )
        return Conditioning(
            cond=txt_fused,
            cond_mask=cond.cond_mask,
            null=untxt_fused,
            null_mask=cond.null_mask,
        )

    def init_latents(self, params: SamplingParams) -> torch.Tensor:
        dev = torch.device(self.device)
        generator = torch.Generator(device=dev).manual_seed(params.seed)
        return torch.randn(
            1,
            self.vae.z_dim,
            params.height // self._compression,
            params.width // self._compression,
            device=dev,
            dtype=self.dtype,
            generator=generator,
        )

    def prepare_latent(
        self,
        latents: torch.Tensor,
        cond: Conditioning,
        params: SamplingParams,
    ) -> torch.Tensor:
        """Patchify the canonical latent; pos and mask are built by on_c2s_grid.

        The tokens are the walk tensor; positions and mask are grid-derived and
        stashed for the per-step ``denoise_step``, a pure DiT forward. Safe
        under the lock.
        """
        dev = torch.device(self.device)
        patch = self.dit.config.patch
        self._patch = patch
        self._txt = cond.cond.to(device=dev, dtype=self.dtype)
        self._txtmask = cond.cond_mask.to(device=dev)
        if cond.null is not None:
            self._untxt = cond.null.to(device=dev, dtype=self.dtype)
            self._untxtmask = cond.null_mask.to(device=dev)
        else:
            self._untxt = self._untxtmask = None
        img = rearrange(latents, "b c (h ph) (w pw) -> b (h w) (c ph pw)",
                        ph=patch, pw=patch)
        self.on_c2s_grid((latents.shape[-2], latents.shape[-1]), img)
        return img

    def c2s_support(self) -> C2SSupport:
        # The codec's spectrum, shared with anima; krea2 patchifies the same
        # unscaled canonical stream, so the canvas is the identity fit frame.
        # Coarse grids stay divisible by the patch the DiT unpatchifies by.
        return C2SSupport(QWEN_IMAGE_VAE_SPECTRUM, name="krea2",
                          spatial_align=self.dit.config.patch)

    def c2s_view(self, params: SamplingParams) -> C2SView:
        """The walk carries patchified tokens; the resampled field is the
        canonical latent, so the bridge un-patchifies and re-patchifies.
        """
        comp = self.vae.spatial_compression
        patch = self.dit.config.patch
        target = (params.height // comp, params.width // comp)

        def to_canvas(x, grid):
            h, w = grid[0] // patch, grid[1] // patch
            return rearrange(x, "b (h w) (c ph pw) -> b c (h ph) (w pw)",
                             h=h, w=w, ph=patch, pw=patch)

        def to_frame(canvas):
            return rearrange(canvas, "b c (h ph) (w pw) -> b (h w) (c ph pw)",
                             ph=patch, pw=patch)

        return C2SView(target, to_canvas, to_frame)

    def on_c2s_grid(self, grid: tuple[int, ...], x: torch.Tensor) -> None:
        """Rebuild the position/mask pair for ``grid``: image tokens lead the
        sequence, so a jump changes both their count and the mask width. The
        text mask is stashed; the image mask is all-valid, sized to the grid.
        """
        canvas = rearrange(x, "b (h w) (c ph pw) -> b c (h ph) (w pw)",
                           h=grid[0] // self._patch, w=grid[1] // self._patch,
                           ph=self._patch, pw=self._patch)
        self.dit.posemb.clear()
        _, pos, mask = prepare(canvas, self._txt.shape[1], self._patch,
                               self._txtmask)
        self.dit.posemb.store("cond", pos, dtype=self.dtype)
        self._mask = mask
        if self._untxt is not None:
            _, unpos, unmask = prepare(canvas, self._untxt.shape[1],
                                       self._patch, self._untxtmask)
            self.dit.posemb.store("uncond", unpos, dtype=self.dtype)
            self._unmask = unmask

    def schedule(self, params: SamplingParams) -> list[Step]:
        patch = self.dit.config.patch
        align = self._compression * patch
        seq_len = (params.height // align) * (params.width // align)
        x1 = (self.DEFAULT_MINRES // align) ** 2
        x2 = (self.DEFAULT_MAXRES // align) ** 2
        ts = timesteps(
            seq_len, params.steps, x1, x2,
            y1=self.DEFAULT_Y1, y2=self.DEFAULT_Y2, mu=self.ladder_mu(params),
        )
        return [Step(t=ts[i], delta=ts[i] - ts[i + 1]) for i in range(len(ts) - 1)]

    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        dev = torch.device(self.device)
        device_type = torch.device(dev).type
        t_full = torch.full((len(latents),), t, dtype=latents.dtype, device=dev)
        with torch.autocast(device_type=device_type, dtype=self.dtype):
            cond_out = self.dit(
                img=latents, context=self._txt, t=t_full, mask=self._mask, freqs=self.dit.posemb["cond"]
            )
            if guidance_scale > 1.0 and self._untxt is not None:
                uncond = self.dit(
                    img=latents, context=self._untxt, t=t_full, mask=self._unmask, freqs=self.dit.posemb["uncond"]
                )
                v = uncond + guidance_scale * (cond_out - uncond)
            else:
                v = cond_out
        return v

    def finalize_latent(self, latents: torch.Tensor, params: SamplingParams) -> torch.Tensor:
        # Unpatchify to the canonical 4D latent [B, C, H//8, W//8].
        patch = self.dit.config.patch
        h_ = params.height // (self._compression * patch)
        w_ = params.width // (self._compression * patch)
        return rearrange(
            latents,
            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            ph=patch,
            pw=patch,
            h=h_,
            w=w_,
        )

    def resolve_size(self, width: int, height: int) -> tuple[int, int]:
        # Pixel dims must be a multiple of the VAE compression * DiT patch size.
        align = self._compression * self.dit.config.patch
        return round_up(width, align), round_up(height, align)

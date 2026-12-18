"""Flux.2 (Flux Klein) adapter — supports the 4B and 9B Klein variants.

Flux Klein is a flow-matching MMDiT operating on the Flux.2 *packed* 128-channel
latent ``[B, 128, H//16, W//16]`` (the Flux.2 VAE packs a 32ch latent 2x2 and
normalizes it via BatchNorm). That is the canonical latent here: both the DiT and
the VAE take it directly and the adapter packs/unpacks only around the denoise loop.

The Klein variant (4B / 9B) is read from the checkpoint's ``img_in`` width and
selects the matching Qwen3 text encoder (4B / 8B).
"""
from __future__ import annotations

import logging
from typing import Optional

import torch

from thenoise.dit.flux2.models import Flux2Params
from thenoise.dit.flux2.sampling import get_schedule, prc_img, prc_txt, scatter_ids
from thenoise.dit.flux2.utils import (
    SIGNATURE as FLUX2_SIGNATURE,
    detect_klein_params,
    load_flux2_dit,
    load_qwen3_embedder,
)
from thenoise.dit.kvcache import KVCache
from thenoise.utils.text_encoder import find_tokenizer_dir
from thenoise.models.base import (
    LATENT_REF_METHODS,
    Conditioning,
    Step,
)
from thenoise.models.pixel_base import PixelModel
from thenoise.models.config import EncodePromptArgs, ModelConfig, SamplingParams
from thenoise.upscale import UpscalerSpec
from thenoise.utils.c2s import C2SSupport, C2SView, grid_refs
from thenoise.utils.lora_names import QKV, Alias
from thenoise.utils.math import round_up
from thenoise.utils.optimizations import COARSE_PHASE, DEFAULT_OPTIMIZATIONS, KVCACHE
from thenoise.vae import load_flux2_vae
from thenoise.vae.flux2 import FLUX2_VAE_SPECTRUM

logger = logging.getLogger(__name__)


class FluxKleinModel(PixelModel):
    name = "flux_klein"

    # Distilled defaults; base models: --steps 50 --guidance-scale 4.
    DEFAULT_PREFS = {
        **PixelModel.DEFAULT_PREFS,
        "steps": 4,
        "guidance_scale": 1.0,
        "sampler": "euler",
        "optimizations": (*DEFAULT_OPTIMIZATIONS, KVCACHE, COARSE_PHASE),
    }

    # Reference-latent editing, and nothing else: Flux.2's Qwen3 text encoder has no
    # vision tower, so there is no way to read a reference without encoding it.
    CAPABILITIES = {**PixelModel.CAPABILITIES,
                    "image": {**PixelModel.CAPABILITIES["image"], "i2i": True}}
    REF_METHODS = LATENT_REF_METHODS
    # Per-reference t-axis offset.
    REF_INDEX = 10

    LATENT_UPSCALE = UpscalerSpec("sesqui:flux2")

    #: Diffusers names, as diffusers' own Flux 2 LoRA conversion maps them. Its
    #: ``norm_out.linear`` is left out: it orders the final modulation (scale, shift)
    #: where ours is (shift, scale), and an alias can't swap rows.
    lora_aliases = (
        QKV,
        Alias(r"double_blocks\.(\d+)\.img_attn\.qkv", tuple(
            rf"transformer_blocks.\1.attn.{p}" for p in ("to_q", "to_k", "to_v"))),
        Alias(r"double_blocks\.(\d+)\.txt_attn\.qkv", tuple(
            rf"transformer_blocks.\1.attn.{p}" for p in ("add_q_proj", "add_k_proj", "add_v_proj"))),
        Alias(r"double_blocks\.(\d+)\.img_attn\.proj", (r"transformer_blocks.\1.attn.to_out.0",)),
        Alias(r"double_blocks\.(\d+)\.txt_attn\.proj", (r"transformer_blocks.\1.attn.to_add_out",)),
        Alias(r"double_blocks\.(\d+)\.img_mlp\.0", (r"transformer_blocks.\1.ff.linear_in",)),
        Alias(r"double_blocks\.(\d+)\.img_mlp\.2", (r"transformer_blocks.\1.ff.linear_out",)),
        Alias(r"double_blocks\.(\d+)\.txt_mlp\.0", (r"transformer_blocks.\1.ff_context.linear_in",)),
        Alias(r"double_blocks\.(\d+)\.txt_mlp\.2", (r"transformer_blocks.\1.ff_context.linear_out",)),
        Alias(r"single_blocks\.(\d+)\.linear1", (r"single_transformer_blocks.\1.attn.to_qkv_mlp_proj",)),
        Alias(r"single_blocks\.(\d+)\.linear2", (r"single_transformer_blocks.\1.attn.to_out",)),
        Alias(r"img_in", ("x_embedder",)),
        Alias(r"txt_in", ("context_embedder",)),
        Alias(r"time_in\.in_layer", ("time_guidance_embed.timestep_embedder.linear_1",)),
        Alias(r"time_in\.out_layer", ("time_guidance_embed.timestep_embedder.linear_2",)),
        Alias(r"(double_stream_modulation_img|double_stream_modulation_txt|single_stream_modulation)\.lin",
              (r"\1.linear",)),
        Alias(r"final_layer\.linear", ("proj_out",)),
    )

    SIGNATURE = FLUX2_SIGNATURE

    def __init__(self, *, config: ModelConfig):
        super().__init__(config=config)

        # Klein variant (4B / 9B) from the DiT checkpoint; selects the Qwen3 size.
        self.params: Flux2Params = detect_klein_params(self.header)
        self.is_8b = self.params.context_in_dim == 12288
        logger.info("Loading Flux Klein DiT (%s) from %s", self.variant_label, self.dit_path)
        self.dit = load_flux2_dit(self.header, self.params,
                                  device=self._load_target(self.dit_path),
                                  dtype=config.dtype)

        logger.info("Loading Flux Klein text encoder (Qwen3-%s) from %s", self.text_label, config.text_encoder_path)
        self.text_encoder = load_qwen3_embedder(
            config.text_encoder_path,
            is_8b=self.is_8b,
            dtype=config.dtype,
            device=self._load_target(config.text_encoder_path),
            tokenizer_dir=find_tokenizer_dir(config.text_encoder_path),
        )

        self.vae = load_flux2_vae(self.vae_path, device=self._load_target(self.vae_path))

        self.memory.register("dit", self.dit)
        self.memory.register("text_encoder", self.text_encoder)
        self.memory.register("vae", self.vae)

        logger.info("Flux Klein model (%s) ready on %s (%s)", self.variant_label, config.device, config.dtype)

    @property
    def variant_label(self) -> str:
        return "9B" if self.is_8b else "4B"

    @property
    def text_label(self) -> str:
        return "8B" if self.is_8b else "4B"

    # ------------------------------------------------------------ kernels
    def encode_prompt(
        self,
        args: EncodePromptArgs,
    ) -> Conditioning:
        """Encode the prompt (and the negative, under CFG).

        The edit image reaches the DiT as a reference latent.
        """
        cond = self.text_encoder(args.prompt)  # [1, 512, ctx_dim]
        null = None
        if args.guidance_scale > 1.0:
            null = self.text_encoder(args.negative_prompt)
        return Conditioning(cond=cond, null=null)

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
        """Pack the canonical latent into DiT tokens and stash conditioning, ONCE.

        ``prc_img`` converts ``[B, 128, H//16, W//16]`` -> ``[B, seq, 128]`` tokens
        plus ``[B, seq, 4]`` position ids. The text embeddings and their position ids
        are stashed too so the per-step ``denoise_step`` stays a pure DiT forward.
        Safe under the lock.

        In the edit path the references are packed the same way and concatenated into
        ``_ref_tokens``; ``ref_method`` decides whether those tokens are conditioned
        at timestep zero (``index_timestep_zero`` -> ``zero_cond_t``).
        """
        dev = torch.device(self.device)
        self._zero_cond_t = ref_method == "index_timestep_zero"
        x, x_ids = prc_img(latents.to(device=dev, dtype=self.dtype))
        self._img_ids = x_ids  # used by ``finalize_latent``

        self._txt = cond.cond.to(device=dev, dtype=self.dtype)
        _, txt_ids = prc_txt(self._txt)

        if cond.null is not None:
            self._un_txt = cond.null.to(device=dev, dtype=self.dtype)
            _, un_txt_ids = prc_txt(self._un_txt)
        else:
            self._un_txt = un_txt_ids = None

        if ref is not None:
            # Each ref gets a successive t-axis index; the target's image ids stay
            # apart from the reference ids so the KV cache can drop the reference
            # tokens from the sequence while still knowing their positions.
            self._c2s_refs = [r.to(device=dev, dtype=self.dtype) for r in ref]
        else:
            self._c2s_refs = []
        self._c2s_ref_method = ref_method
        self._c2s_full_grid = tuple(int(s) for s in latents.shape[-2:])
        self._ref_tokens, ref_ids = self._pack_refs(self._c2s_full_grid)
        self._ref_token_count = (
            0 if self._ref_tokens is None else self._ref_tokens.shape[1])

        self.dit.pe_embedder.clear()
        self.dit.pe_embedder.store("img", x_ids, dtype=self.dtype)
        self.dit.pe_embedder.store("ref", ref_ids, dtype=self.dtype)
        self.dit.pe_embedder.store("txt", txt_ids, dtype=self.dtype)
        if un_txt_ids is not None:
            self.dit.pe_embedder.store("txt_uncond", un_txt_ids, dtype=self.dtype)

        # The timestep-zero conditioning is what makes the reference rows cacheable;
        # an ``index`` run has nothing step-invariant to freeze.
        self.start_kv_caches(
            cacheable=self._ref_tokens is not None and self._zero_cond_t,
            has_uncond=params.guidance_scale > 1.0 and self._un_txt is not None,
        )

        return x

    def c2s_support(self) -> C2SSupport:
        # The codec's own spectrum: klein reads the flux2 stream unpacked and
        # unscaled. Refit of the thin corpus lands on FLUX2_VAE_SPECTRUM.
        return C2SSupport(FLUX2_VAE_SPECTRUM, name="flux_klein")

    def c2s_view(self, params: SamplingParams) -> C2SView:
        """The walk carries ``[B, seq, 128]`` tokens, one per latent cell: the
        bridge reshapes them to the canvas the spectral ops cut. The rope
        table follows the grid in :meth:`on_c2s_grid`.
        """
        sc = self.vae.spatial_compression
        target = (params.height // sc, params.width // sc)

        def to_canvas(x: torch.Tensor, grid):
            return x.transpose(1, 2).reshape(x.shape[0], x.shape[-1], *grid)

        def to_frame(canvas: torch.Tensor):
            return canvas.flatten(2).transpose(1, 2)

        return C2SView(target, to_canvas, to_frame)

    def _pack_refs(self, grid: tuple[int, ...]):
        """The reference tokens and position ids, resampled onto ``grid``.

        Reference ids span their own extent from 0, so leaving them at full
        scale while the target walks a coarse grid aligns every token with
        the source's top-left region; they ride the grid with it, packed
        from the originals.
        """
        refs = grid_refs(self._c2s_refs, self._c2s_full_grid, grid, align=2)
        if not refs:
            return None, torch.zeros(1, 0, 4, device=torch.device(self.device),
                                     dtype=torch.long)
        packed = [self.pack_reference_latent(r, self._c2s_ref_method,
                                             ref_index=i + 1)
                  for i, r in enumerate(refs)]
        return (torch.cat([t for t, _ in packed], dim=1),
                torch.cat([ids for _, ids in packed], dim=1))

    def on_c2s_grid(self, grid: tuple[int, ...], x: torch.Tensor) -> None:
        # prc_img reads only shape and device for the ids, so a dummy of
        # the new grid reproduces prepare's table exactly. The references
        # repack from the originals at the new scale.
        _, ids = prc_img(torch.zeros(1, 1, *grid, device=torch.device(self.device),
                                     dtype=self.dtype))
        self._img_ids = ids
        self.dit.pe_embedder.store("img", ids, dtype=self.dtype)
        self._ref_tokens, ref_ids = self._pack_refs(grid)
        self.dit.pe_embedder.store("ref", ref_ids, dtype=self.dtype)
        self._ref_token_count = (
            0 if self._ref_tokens is None else self._ref_tokens.shape[1])
        self.refill_kv_caches()

    def schedule(self, params: SamplingParams) -> list[Step]:
        image_seq_len = (params.width // self.vae.spatial_compression) * (
            params.height // self.vae.spatial_compression
        )
        ts = get_schedule(params.steps, image_seq_len,
                        flow_shift=self.ladder_shift(params))
        # Step.t is the flow timestep (1 -> 0); delta = t_i - t_{i+1}.
        return [Step(t=ts[i], delta=ts[i] - ts[i + 1]) for i in range(params.steps)]

    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        """One Flux.2 DiT forward (+ CFG), returning the raw output as velocity.

        The Flux.2 flow ODE integrates ``x += (t_prev - t_curr) * v``, which is the
        shared Euler update ``x -= delta * v`` when ``v`` is the model's raw output.
        """
        dev = torch.device(self.device)
        t_full = torch.full((len(latents),), float(t), dtype=latents.dtype, device=dev)
        pe_img = self.dit.pe_embedder["img"]
        pe_ref = self.dit.pe_embedder["ref"]
        kv_cond = self.kv_cache("cond")
        kv_uncond = self.kv_cache("uncond")
        with torch.autocast(device_type=dev.type, dtype=self.dtype):
            pos = self._dit_forward(latents, t_full, self._txt, self.dit.pe_embedder["txt"], kv_cond, pe_img, pe_ref)
            if guidance_scale > 1.0 and self._un_txt is not None:
                neg = self._dit_forward(latents, t_full, self._un_txt, self.dit.pe_embedder["txt_uncond"], kv_uncond, pe_img, pe_ref)
                v = neg + guidance_scale * (pos - neg)
            else:
                v = pos
        return v

    def _dit_forward(
        self,
        x: torch.Tensor,
        t_full: torch.Tensor,
        ctx: torch.Tensor,
        pe_ctx: torch.Tensor,
        kv: KVCache | None,
        pe_img: torch.Tensor,
        pe_ref: torch.Tensor,
    ) -> torch.Tensor:
        """One DiT forward with the KV cache's fill/read semantics.

        While the cache is empty the reference tokens are passed in (fill); once
        ``kv.filled`` they are dropped and each block works from its cache (read).
        """
        ref_tokens = self._ref_tokens
        if kv is not None and kv.filled:
            ref_tokens = None
        return self.dit(
            x=x,
            pe_x=pe_img,
            timesteps=t_full,
            ctx=ctx,
            pe_ctx=pe_ctx,
            ref_tokens=ref_tokens,
            ref_pe=pe_ref,
            kv=kv,
            zero_cond_t=self._zero_cond_t,
        )

    # ------------------------------------------------------------ editing
    def encode_reference(self, pixels: torch.Tensor) -> torch.Tensor:
        """Input pixels (``[C,H,W]`` in [-1, 1]) -> packed latent ``[1, 128, H//16, W//16]``."""
        return self.vae.encode_pixels_to_latents(pixels.unsqueeze(0))

    def pack_reference_latent(
        self,
        latents: torch.Tensor,
        method: str = "index",
        ref_index: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Canonical reference latent -> (tokens, ids) at t-axis ``REF_INDEX * ref_index``.

        ``ref_index`` is the 1-based position, so the refs land on 10, 20, ...
        ``index_timestep_zero`` packs identically to ``index``: only the modulation
        differs, via ``zero_cond_t``.
        """
        if method not in ("index", "index_timestep_zero"):
            raise ValueError(
                f"unsupported ref_latents_method {method!r}; expected 'index' or 'index_timestep_zero'"
            )
        dev = torch.device(self.device)
        index = self.REF_INDEX * ref_index
        return prc_img(
            latents.to(device=dev, dtype=self.dtype),
            t_coord=torch.tensor([index], device=dev),
        )

    def finalize_latent(self, latents: torch.Tensor, params: SamplingParams) -> torch.Tensor:
        """Unpack the DiT tokens back to the canonical packed latent."""
        self.end_kv_caches()
        x = torch.cat(scatter_ids(latents, self._img_ids)).squeeze(2)  # [B, 128, H//16, W//16]
        return x

    def resolve_size(self, width: int, height: int) -> tuple[int, int]:
        # The packed latent already is the DiT's grid: one 16x16 pixel cell per token.
        align = self.vae.spatial_compression
        return round_up(width, align), round_up(height, align)

__all__ = ["FluxKleinModel"]

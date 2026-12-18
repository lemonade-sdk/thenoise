"""H3-Image adapter — 50-layer packed DiT + truncated Qwen3-VL-32B + a 24ch 16x codec.

A distilled model with a fixed recipe: steps along the sigma grid baked into the
checkpoint, guidance folded into the weights, and a canvas of 2048x2048 pixels of area
at any aspect, rounded to 32.

An editing reference is fed in twice on purpose: the language model sees it as vision
tokens inside the prompt, the DiT as latent rows that are never denoised. Both paths must
agree on its aspect ratio, so one sizing rule (:attr:`REFERENCE_SIZING`) drives the
latent, the default canvas and — at a fixed short edge — the conditioning copy.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from thenoise.dit.h3.encoder import VISION_SHORT_EDGE, load_h3_text_encoder
from thenoise.dit.h3.checkpoint import (
    H3_IMAGE_SIGNATURE,
    detect_params,
    load_h3_image_dit,
)
from thenoise.dit.h3 import sampling as h3_sampling
from thenoise.dit.h3.layout import PATCH_SIZE, Layout, pad_to_patch
from thenoise.dit.h3.trunk import H3Params
from thenoise.models.base import (
    VISION_REF_METHOD,
    Conditioning,
)
from thenoise.models.pixel_base import PixelModel
from thenoise.models.config import EncodePromptArgs, ModelConfig, SamplingParams
from thenoise.samplers import Step, sigma_ladder
from thenoise.utils.c2s import C2SSupport, Spectrum, grid_refs
from thenoise.utils.optimizations import COARSE_PHASE, DEFAULT_OPTIMIZATIONS, KVCACHE, SPARSE_ATTENTION
from thenoise.utils.sol_attention import routing_unavailable
from thenoise.upscale import UpscalerSpec
from thenoise.utils.image_tensor import ReferenceSizing, resize_to_short_edge
from thenoise.utils.text_encoder import PICTURE_LABEL
from thenoise.utils.math import round_up
from thenoise.vae import load_h3_image_vae

logger = logging.getLogger(__name__)

#: The model's own canvas multiple.
CANVAS_MULTIPLE = 32

#: Text-to-image walks the distilled sigma grid bent by this flow shift, its steps told the
#: timestep of :data:`LIE_RATIOS` (a fraction of the gap to a neighbour, + toward noise).
#: Text-only conditioning makes this model commit to high-frequency detail on the mid and
#: late steps and never clear it; a noisier ladder stops it. Tuned on device, after
#: github.com/Alex240z/H3-ImageSigmaFix.
PDD_SHIFT = 1.85
LIE_RATIOS = (0.0, 0.0, 0.0, 0.25, 0.49, 0.05)


@dataclass
class H3ImageConditioning(Conditioning):
    """``Conditioning`` plus the per-branch modality tags the DiT modulates by.

    They are per-branch because the two prompts carry the images at different offsets.
    """

    tags: Optional[torch.Tensor] = None
    null_tags: Optional[torch.Tensor] = None


class H3ImageModel(PixelModel):
    name = "h3_image"

    DEFAULT_PREFS = {
        **PixelModel.DEFAULT_PREFS,
        "width": 2048,
        "height": 2048,
        "steps": 6,
        "guidance_scale": 1.0,
        "sampler": "euler",
        "ref_method": "index_timestep_zero",
        "optimizations": (*DEFAULT_OPTIMIZATIONS, SPARSE_ATTENTION, KVCACHE),
    }

    #: Coarse early steps are on offer: fitted on this codec's latents, and
    #: the 2048² canvas pays for it, but it awaits validation on hardware.
    EXTRA_OPTIMIZATIONS = (COARSE_PHASE,)

    CAPABILITIES = {**PixelModel.CAPABILITIES,
                    "image": {**PixelModel.CAPABILITIES["image"], "i2i": True}}
    KV_CACHED_SLICE = "suffix"

    def sparse_routing_blocked(self):
        return routing_unavailable(self.device, self.dtype, self.params.head_dim)

    REFERENCE_SIZING = ReferenceSizing(
        fit="short_edge", floor=1024, cap=2048, align=CANVAS_MULTIPLE
    )

    REF_METHODS = ("index_timestep_zero", VISION_REF_METHOD)

    LATENT_UPSCALE = UpscalerSpec("vae-round-trip", scale=2)

    SIGNATURE = H3_IMAGE_SIGNATURE

    #: Run state: the reference rows it steps through, whether its ladder is the bent one,
    #: and how far each step's timestep is moved off the sigma it stands at.
    _refs: Sequence = ()
    _shift_ladder = False
    _trunk_offsets: Tuple[float, ...] = ()

    def __init__(self, *, config: ModelConfig):
        super().__init__(config=config)

        self.params: H3Params = detect_params(self.header, self.SIGNATURE)
        self.dit = load_h3_image_dit(
            self.header, self.params,
            device=self._load_target(self.dit_path), dtype=config.dtype,
        )

        logger.info("Loading H3-Image text encoder from %s", config.text_encoder_path)
        self.text_encoder = load_h3_text_encoder(
            config.text_encoder_path,
            dtype=config.dtype,
            device=self._load_target(config.text_encoder_path),
            picture_label=PICTURE_LABEL,
        )

        logger.info("Loading H3-Image VAE from %s", self.vae_path)
        self.vae = load_h3_image_vae(self.vae_path, device=self._load_target(self.vae_path))

        self.memory.register("dit", self.dit)
        self.memory.register("text_encoder", self.text_encoder)
        self.memory.register("vae", self.vae)

        logger.info("H3-Image model ready on %s (%s)", config.device, config.dtype)

    # ------------------------------------------------------------ kernels
    def encode_prompt(self, args: EncodePromptArgs) -> H3ImageConditioning:
        """Prompt and references, as labelled vision blocks -> raw conditioning.

        The negative branch sees the same pictures: they are the edit's subject.
        """
        images = [resize_to_short_edge(img, VISION_SHORT_EDGE, align=CANVAS_MULTIPLE)
                  for img in _as_list(args.image)]

        cond, cond_mask, tags = self.text_encoder(args.prompt, images)
        null = null_mask = null_tags = None
        if args.guidance_scale > 1.0:
            null, null_mask, null_tags = self.text_encoder(args.negative_prompt, images)
        return H3ImageConditioning(
            cond=cond, cond_mask=cond_mask, null=null, null_mask=null_mask,
            tags=tags, null_tags=null_tags,
        )

    def fuse_text(self, cond: Conditioning) -> H3ImageConditioning:
        """Project and refine the prompt once per run: it does not depend on the step."""
        dev = torch.device(self.device)
        return H3ImageConditioning(
            cond=self.dit.refine_text(cond.cond.to(dev, self.dtype)),
            cond_mask=cond.cond_mask,
            null=(None if cond.null is None
                  else self.dit.refine_text(cond.null.to(dev, self.dtype))),
            null_mask=cond.null_mask,
            tags=getattr(cond, "tags", None),
            null_tags=getattr(cond, "null_tags", None),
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
        ref: Optional[List[torch.Tensor]] = None,
        ref_method: str = "index",
    ) -> torch.Tensor:
        """Stash the packed sequence this run steps through; the latent is unchanged.

        The DiT patches the canonical latent itself, so what is built is the
        layout, the reference latents and the K/V caches; the layouts and their
        rope tables follow the grid through :meth:`on_c2s_grid`.
        """
        dev = torch.device(self.device)
        x = latents.to(dev, self.dtype)

        # The patch pad is applied after any resampling: a zero-padded band
        # is a hard edge, and a spectral crop smears it into the content.
        self._c2s_refs = [r.to(dev, self.dtype) for r in _as_list(ref)]
        self._refs = [pad_to_patch(r, PATCH_SIZE)[0] for r in self._c2s_refs]
        self._shift_ladder = False
        self._seed = params.seed
        self._cond_len = cond.cond.shape[1]
        self._null_len = None if cond.null is None else cond.null.shape[1]
        self._c2s_full_grid = (x.shape[-2], x.shape[-1])
        self.on_c2s_grid((x.shape[-2], x.shape[-1]), x)

        self.start_kv_caches(
            cacheable=bool(self._refs),
            has_uncond=params.guidance_scale > 1.0 and self._null_layout is not None,
        )
        return x

    def c2s_support(self) -> C2SSupport:
        # Fitted on this codec's broad corpus (scripts/c2s_fit_spectrum.py).
        # The walk tensor is the canonical latent — the DiT patches it itself —
        # so the identity fit frame is exact; coarse grids stay divisible by
        # the DiT's patch.
        # PATCH_SIZE is the (t, h, w) patch; coarse grids divide spatially.
        # References are content-addressed: the short-edge sizing band
        # (1024–2048 px) decouples them from the canvas, so training never
        # paired a small canvas with a proportionally small reference, and
        # every resampled coarse-phase reference reads out-of-distribution —
        # the model recomposes from the prompt instead of editing. Edits run
        # dense; text-to-image keeps the coarse phase.
        return C2SSupport(Spectrum(A_sp=127.16, beta_sp=1.987), name="h3_image",
                          spatial_align=PATCH_SIZE[1], coarse_with_refs=False)

    def on_c2s_grid(self, grid: tuple[int, ...], x: torch.Tensor) -> None:
        """Rebuild the branch layouts, rope tables and references for ``grid``.

        The target's spans and coordinates sit inside both, and the reference
        planes share the target's spatial axes: they ride the grid or the
        conditioning reads off-register and textures smooth. Refilling the K/V
        buffers re-anchors the cached reference keys to the new table.
        """
        self._refs = [pad_to_patch(r, PATCH_SIZE)[0]
                      for r in grid_refs(self._c2s_refs, self._c2s_full_grid,
                                         grid)]
        ref_shapes = [(r.shape[-2], r.shape[-1]) for r in self._refs]
        self._layout = Layout.image(self._cond_len, grid[0], grid[1],
                                    ref_shapes)
        self._null_layout = (
            None if self._null_len is None
            else Layout.image(self._null_len, grid[0], grid[1], ref_shapes))
        self.dit.pe_embedder.clear()
        self.dit.prepare_rope(self._layout, self.dtype)
        if self._null_layout is not None:
            self.dit.prepare_rope(self._null_layout, self.dtype, name="uncond")
        self.refill_kv_caches()

    def finalize_latent(self, latents: torch.Tensor, params: SamplingParams) -> torch.Tensor:
        self.end_kv_caches()
        self.dit.pe_embedder.clear()
        self._c2s_refs = []
        return latents

    def begin_sampling(self, schedule: List[Step]) -> None:
        """The sigmas of this run's schedule, which the head bank averages over, and the
        offset each step's timestep is told at.
        """
        super().begin_sampling(schedule)
        self._sample_sigmas = torch.tensor(self._run_sigmas, dtype=torch.float32)
        # The ratios count intervals of the distilled grid: another ladder has other steps.
        lies = self._shift_ladder and len(schedule) == self.params.pdd_steps
        self._trunk_offsets = tuple(
            (h3_sampling.lie_sigma(i, LIE_RATIOS, self._run_sigmas) - float(step.t))
            if lies else 0.0
            for i, step in enumerate(schedule)
        )

    def schedule(self, params: SamplingParams) -> list[Step]:
        """Uniform in the distilled grid's index — the grid itself at ``pdd_steps`` steps,
        bent by :data:`PDD_SHIFT` for a run with nothing but text in its conditioning.

        The grid has no shift in it to bend, so a requested one walks the audiovisual
        model's instead, which is this repo's only other H3 recipe.
        """
        shift = params.flow_shift
        if shift is None:
            self._shift_ladder = not self._refs
            grid = (h3_sampling.shifted_grid(self.params.pdd_sigmas, PDD_SHIFT)
                    if self._shift_ladder else tuple(self.params.pdd_sigmas))
            ladder = sigma_ladder(grid, params.steps)
        else:
            ladder = h3_sampling.get_sigmas(params.steps, shift=shift)
            self.warn_off_release_ladder(
                shift, "the audiovisual model's grid, while its output heads are the "
                       f"{self.params.pdd_steps} points of the distilled one")
        return [Step(t=ladder[i], delta=ladder[i] - ladder[i + 1])
                for i in range(params.steps)]

    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        """One packed forward; ``t`` is the sigma itself."""
        sigma = float(t)
        # An offset, not a timestep: a solver may read a step between its endpoints.
        offset = self._trunk_offsets[i] if i < len(self._trunk_offsets) else 0.0
        trunk = min(max(sigma + offset, 0.0), 1.0)
        v = self.dit(
            latents, sigma, cond.cond, self._layout, self._refs,
            tags=getattr(cond, "tags", None), seed=self._seed,
            sample_sigmas=self._sample_sigmas, trunk_sigma=trunk,
            kv=self.kv_cache("cond"),
        )
        if guidance_scale > 1.0 and cond.null is not None:
            neg = self.dit(
                latents, sigma, cond.null, self._null_layout, self._refs,
                tags=getattr(cond, "null_tags", None), seed=self._seed,
                sample_sigmas=self._sample_sigmas, trunk_sigma=trunk, rope="uncond",
                kv=self.kv_cache("uncond"),
            )
            return neg + guidance_scale * (v - neg)
        return v

    def resolve_size(self, width: int, height: int) -> tuple[int, int]:
        """Round onto the canvas grid; any aspect is valid."""
        return round_up(width, CANVAS_MULTIPLE), round_up(height, CANVAS_MULTIPLE)

    def default_edit_size(self, width: int, height: int) -> Tuple[int, int]:
        """An unnamed edit is sampled at its first reference's fitted size."""
        return self.REFERENCE_SIZING.target_size(width, height)

    # ------------------------------------------------------------ editing
    def encode_reference(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.vae.encode_pixels_to_latents(pixels.unsqueeze(0))


def _as_list(value) -> list:
    """``None`` / one item / a sequence of them -> a list."""
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


__all__ = ["H3ImageConditioning", "H3ImageModel"]

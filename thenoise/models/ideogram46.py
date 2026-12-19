"""Ideogram 4.6 adapter — a single-stream DiT on the Flux.2 packed latent.

The canonical latent is the Flux.2 one: 128 packed channels at 1/16 of the pixels, one DiT
token per cell. The checkpoint denoises a frame of its own, a per-channel affine away from
the canonical (:mod:`thenoise.dit.ideogram46.latent`), so :meth:`prepare_latent` and
``finalize_latent`` are where a run crosses.

Prompt, reference latents and target are one stream, and the single AdaLN row taken from
``t`` covers all of them — nothing about the prefix is step-invariant, so there is no KV
cache here. The release runs without classifier-free guidance, twelve steps of a ladder
whose spacing follows the canvas (:mod:`thenoise.dit.ideogram46.sampling`).
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence, Tuple

import torch

from thenoise.dit.ideogram46.encoder import load_ideogram46_text_encoder
from thenoise.dit.ideogram46.latent import from_dit, to_dit
from thenoise.dit.ideogram46.models import Ideogram46Sequence
from thenoise.dit.ideogram46.sampling import MU, get_schedule
from thenoise.dit.ideogram46.sparse import sol_plan
from thenoise.dit.ideogram46.utils import (
    IDEOGRAM46_SIGNATURE,
    detect_params,
    load_ideogram46_dit,
)
from thenoise.models.base import Conditioning, Step
from thenoise.models.config import EncodePromptArgs, ModelConfig, SamplingParams
from thenoise.models.pixel_base import PixelModel, expect_latent_width
from thenoise.upscale import UpscalerSpec
from thenoise.utils.c2s import C2SSupport, grid_refs
from thenoise.utils.optimizations import (
    COARSE_PHASE,
    DEFAULT_OPTIMIZATIONS,
    SPARSE_ATTENTION,
)
from thenoise.utils.image_tensor import ReferenceSizing
from thenoise.utils.lora_names import QKV
from thenoise.utils.math import round_up
from thenoise.utils.sol_attention import routing_unavailable
from thenoise.vae import load_flux2_vae
from thenoise.vae.flux2 import FLUX2_VAE_SPECTRUM

logger = logging.getLogger(__name__)

#: The canvas the release documents. Warnings, not walls: the architecture runs at any
#: size, so the only hard geometry is :meth:`resolve_size` rounding onto the latent cell.
MIN_SIDE = 256
MAX_SIDE = 8192
MAX_AREA = 4096 * 4096
MAX_ASPECT = 6

#: The prompt and reference-token budgets of the release's config. A prompt is never cut.
MAX_TEXT_TOKENS = 2048
MAX_REF_TOKENS = 20480


class Ideogram46Model(PixelModel):
    name = "ideogram46"

    #: The released preset: twelve steps of the turbo ladder, one DiT pass
    #: each, coarse early steps included — fitted on the codec's broad corpus
    #: and validated on hardware.
    DEFAULT_PREFS = {
        **PixelModel.DEFAULT_PREFS,
        "steps": 12,
        "guidance_scale": 1.0,
        "sampler": "euler",
        "optimizations": (*DEFAULT_OPTIMIZATIONS, COARSE_PHASE),
    }

    CAPABILITIES = {
        **PixelModel.CAPABILITIES,
        "image": {**PixelModel.CAPABILITIES["image"], "i2i": True},
    }

    #: The C2S budget replaces a hand-picked keep fraction; offered until the
    #: maintainer's eyes have graded it against dense at the same seed.
    EXTRA_OPTIMIZATIONS = (SPARSE_ATTENTION,)

    #: An index row would promise a modulation this model does not have: its single AdaLN
    #: row covers the reference tokens at the sampled ``t`` like every other token.
    REF_METHODS = ("index",)

    #: One reference token covers a 2x2 block of latent cells, so a side lands on a whole
    #: 32 pixels.
    REFERENCE_SIZING = ReferenceSizing(
        fit="area", cap=MAX_AREA, align=32, down_only=True
    )

    SIGNATURE = IDEOGRAM46_SIGNATURE

    #: The released exports fuse the attention projections, as diffusers' naming does not.
    lora_aliases = (QKV,)

    _c2s_coarse: bool = False

    #: The release ships the stock Flux.2 VAE, so the raw latent Sesqui reads is Flux.2's.
    LATENT_UPSCALE = UpscalerSpec("sesqui:ideogram46")

    def __init__(self, *, config: ModelConfig):
        super().__init__(config=config)

        self.params = detect_params(self.header)
        logger.info("Loading Ideogram 4.6 DiT from %s", self.dit_path)
        self.dit = load_ideogram46_dit(
            self.header, self.params,
            device=self._load_target(self.dit_path), dtype=config.dtype,
        )

        logger.info(
            "Loading Ideogram 4.6 text encoder (Qwen3-VL-8B) from %s",
            config.text_encoder_path,
        )
        self.text_encoder = load_ideogram46_text_encoder(
            config.text_encoder_path,
            dtype=config.dtype,
            device=self._load_target(config.text_encoder_path),
        )

        self.vae = load_flux2_vae(self.vae_path, device=self._load_target(self.vae_path))
        expect_latent_width(self.params.in_channels, self.vae.z_dim)

        self.memory.register("dit", self.dit)
        self.memory.register("text_encoder", self.text_encoder)
        self.memory.register("vae", self.vae)

        logger.info(
            "Ideogram 4.6 model ready on %s (%s)", config.device, config.dtype
        )

    # ------------------------------------------------------------ request
    def resolve_size(self, width: int, height: int) -> Tuple[int, int]:
        """Rounded up onto the packed latent cell — one token per 16x16 pixel block."""
        align = self.vae.spatial_compression
        size = (round_up(width, align), round_up(height, align))
        outside = []
        if any(side < MIN_SIDE or side > MAX_SIDE for side in size):
            outside.append(f"a side outside {MIN_SIDE}…{MAX_SIDE}")
        if size[0] * size[1] > MAX_AREA:
            outside.append(f"more than {MAX_AREA} pixels")
        if max(size) > MAX_ASPECT * min(size):
            outside.append(f"an aspect past {MAX_ASPECT}:1")
        if outside:
            logger.warning(
                "%dx%d is %s, which Ideogram 4.6 was not trained on — it runs, off "
                "distribution", size[0], size[1], ", ".join(outside)
            )
        return size

    def default_edit_size(self, width: int, height: int) -> Tuple[int, int]:
        """An unnamed edit is sampled at its first reference's own fitted size."""
        return self.REFERENCE_SIZING.target_size(width, height)

    # ------------------------------------------------------------ kernels
    def encode_prompt(self, args: EncodePromptArgs) -> Conditioning:
        """The prompt, and the negative only if guidance is asked for.

        Guidance is off by default rather than off by absence; with it on, the
        unconditional branch is a different prompt length and so its own sequence.
        """
        cond = self.text_encoder(args.prompt)  # [1, L, 13 x 4096]
        if cond.shape[1] > MAX_TEXT_TOKENS:
            logger.warning(
                "the prompt conditions on %d tokens, past the %d Ideogram 4.6 was "
                "trained with; nothing is cut, the run is just off distribution",
                cond.shape[1], MAX_TEXT_TOKENS,
            )
        null = self.text_encoder(args.negative_prompt) if args.guidance_scale > 1.0 else None
        return Conditioning(cond=cond, null=null)

    def init_latents(self, params: SamplingParams) -> torch.Tensor:
        """Unit-variance noise drawn in the DiT's frame, handed over as a canonical latent.

        The affine has to hold at both ends of the flow ODE for the interpolation to stay
        itself, and the top of this model's ladder is unit-variance noise in the frame the
        model denoises.
        """
        dev = torch.device(self.device)
        shape = (
            1, self.vae.z_dim,
            params.height // self.vae.spatial_compression,
            params.width // self.vae.spatial_compression,
        )
        generator = torch.Generator(device=dev).manual_seed(params.seed)
        noise = torch.randn(shape, generator=generator, device=dev, dtype=torch.float32)
        return from_dit(noise).to(self.dtype)

    def c2s_support(self) -> C2SSupport:
        # The same encoder klein, fibo2 and moss read; the shared broad-corpus
        # fit covers it. Ideogram's own generations skew detailed, so its
        # earlier narrow fit was more conservative than the codec requires.
        return C2SSupport(FLUX2_VAE_SPECTRUM, name="ideogram46")

    def c2s_fit_frame(self, latents: torch.Tensor) -> torch.Tensor:
        return to_dit(latents)

    def prepare_latent(
        self,
        latents: torch.Tensor,
        cond: Conditioning,
        params: SamplingParams,
        ref: Optional[torch.Tensor] = None,
        ref_method: str = "index",
    ) -> torch.Tensor:
        """Both branches' sequences and rotary tables, built for this latent grid.

        Everything that depends on the prompt length and the reference shapes is
        step-invariant — the embedded prefix, every token's position, the rope table —
        so it is paid for here and :meth:`denoise_step` is a pure forward. Each branch
        keeps its own table under its own name; the latent and the references cross
        into the DiT's frame on the way in. A coarse-to-sparse expansion changes the
        grid mid-run, and the tables are exactly what that invalidates:
        :meth:`on_c2s_grid` rebuilds them from what this call caches.
        """
        dev = torch.device(self.device)
        refs = [to_dit(one.to(device=dev, dtype=self.dtype)) for one in ref or ()]
        self._warn_reference_budget(refs)
        self._c2s_cond = cond
        self._c2s_refs = refs
        self._c2s_full_grid = (latents.shape[-2], latents.shape[-1])
        self.on_c2s_grid((latents.shape[-2], latents.shape[-1]), latents)
        return to_dit(latents.to(device=dev, dtype=self.dtype))

    def on_c2s_grid(self, grid: tuple[int, ...], x: torch.Tensor) -> None:
        """Rebuild both branches' sequences and rope tables for ``grid``.

        The embedded prefix, every token's position and the rope table embed the
        grid, so a coarse-to-fine jump invalidates exactly these. prepare calls
        it once at the target grid; the transition calls it again on each jump,
        before the step that reads the new tables. ``x`` is unused: this trunk
        re-projects the live latent, and the cached sequence carries only
        grid-derived structure. The references ride the grid: their positions
        span their own extent, and a target walking a coarse grid with
        full-extent references reads its conditioning off-register.
        """
        cond = self._c2s_cond
        self._c2s_coarse = tuple(grid) != tuple(self._c2s_full_grid)
        refs = grid_refs(self._c2s_refs, self._c2s_full_grid, grid)
        self.dit.pe_embedder.clear()
        self._seq = self._branch(cond.cond, grid, refs, "joint")
        self._un_seq = (
            None if cond.null is None
            else self._branch(cond.null, grid, refs, "joint_uncond")
        )

    def _branch(
        self,
        context: torch.Tensor,
        grid: Tuple[int, int],
        refs: Sequence[torch.Tensor],
        name: str,
    ) -> Ideogram46Sequence:
        seq = self.dit.build_sequence(
            context.to(device=self.device, dtype=self.dtype), grid, refs
        )
        self.dit.pe_embedder.store(name, seq.positions, dtype=self.dtype)
        return seq

    def _warn_reference_budget(self, refs: Sequence[torch.Tensor]) -> None:
        """One sentence when a run asks for more reference tokens than the release trained with."""
        if not refs:
            return
        # A reference token covers 2x2 latent cells, and an odd side pads up to one.
        tokens = sum(
            -(-ref.shape[-2] // 2) * -(-ref.shape[-1] // 2) for ref in refs
        )
        if tokens > MAX_REF_TOKENS:
            logger.warning(
                "%d reference tokens across %d references, past the %d Ideogram 4.6 "
                "was trained with; they are all attended, so the run is slower and off "
                "distribution", tokens, len(refs), MAX_REF_TOKENS,
            )

    def schedule(self, params: SamplingParams) -> list[Step]:
        """The released ladder at this canvas, in the flow timestep.

        There is no shift term in it to bend, so a requested ``flow_shift`` enters as a
        change of ``mu``, the two being one curve.
        """
        mu = MU
        shift = self.ladder_shift(params)
        if shift is not None:
            mu = mu + self.ladder_mu(params)
            self.warn_off_release_ladder(shift, "the logit-normal ladder this model was "
                                                "released on, shifted in mu")
        ts = get_schedule(params.steps, params.width, params.height, mu=mu)
        # Step.t is the flow timestep (1 -> 0); delta = t_i - t_{i+1}.
        return [Step(t=ts[i], delta=ts[i] - ts[i + 1]) for i in range(params.steps)]

    def sparse_routing_blocked(self):
        return routing_unavailable(self.device, self.dtype,
                                    self.dit.params.head_dim)

    def _sol_plan(self, seq: Ideogram46Sequence, sigma: float):
        """This step's routing for one branch. The two branches answer apart:
        their prefixes differ.
        """
        return sol_plan(dense=self._c2s_coarse, grid=seq.grid,
                        prefix_length=seq.prefix_length, sigma=sigma,
                        spectrum=self.c2s_support().spectrum,
                        dtype=self.dtype, head_dim=self.dit.params.head_dim,
                        device=self.device)

    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        """One DiT forward (+ CFG), answering the velocity the Euler update integrates."""
        dev = torch.device(self.device)
        t_full = torch.full((len(latents),), float(t), dtype=latents.dtype, device=dev)
        sigma = float(t)
        with torch.autocast(device_type=dev.type, dtype=self.dtype):
            pos = self.dit(latents, t_full, self._seq,
                           self.dit.pe_embedder["joint"],
                           self._sol_plan(self._seq, sigma))
            if guidance_scale > 1.0 and self._un_seq is not None:
                neg = self.dit(
                    latents, t_full, self._un_seq, self.dit.pe_embedder["joint_uncond"],
                    self._sol_plan(self._un_seq, sigma),
                )
                return neg + guidance_scale * (pos - neg)
            return pos

    # ------------------------------------------------------------ editing
    def encode_reference(self, pixels: torch.Tensor) -> torch.Tensor:
        """Input pixels (``[C,H,W]`` in [-1, 1]) -> canonical latent ``[1, 128, h, w]``,
        which crosses into the DiT's frame in :meth:`prepare_latent` along with the target.
        """
        return self.vae.encode_pixels_to_latents(pixels.unsqueeze(0))

    def finalize_latent(self, latents: torch.Tensor, params: SamplingParams) -> torch.Tensor:
        """Back to the canonical latent, which is what the Flux.2 decoder reads."""
        return from_dit(latents)


__all__ = ["Ideogram46Model"]

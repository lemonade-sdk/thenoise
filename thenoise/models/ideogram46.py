"""Ideogram 4.6 adapter — a single-stream DiT on the Flux.2 packed latent.

The canonical latent is the Flux.2 one: 128 packed channels at 1/16 of the pixels, one
DiT token per cell. The checkpoint denoises a frame of its own, a per-channel affine
away from the canonical (:mod:`thenoise.dit.ideogram46.latent`), so
:meth:`prepare_latent`/``finalize_latent`` are where the run crosses, and the noise is
drawn on the side the model works on.

Conditioning is thirteen layers of Qwen3-VL-8B concatenated, and the whole sequence —
prompt, reference latents, target — is one stream that each step re-attends: the model
derives one AdaLN row from ``t`` and applies it to every token, so nothing about the
prefix is step-invariant and there is no KV cache to freeze it with. The release runs
without classifier-free guidance, in twelve steps, at a ladder whose spacing follows the
canvas (:mod:`thenoise.dit.ideogram46.sampling`).
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence, Tuple

import torch

from thenoise.dit.ideogram46.encoder import load_ideogram46_text_encoder
from thenoise.dit.ideogram46.latent import from_dit, to_dit
from thenoise.dit.ideogram46.models import Ideogram46Sequence
from thenoise.dit.ideogram46.sampling import MU, get_schedule
from thenoise.dit.ideogram46.utils import (
    IDEOGRAM46_SIGNATURE,
    detect_params,
    load_ideogram46_dit,
)
from thenoise.models.base import Conditioning, Step
from thenoise.models.config import EncodePromptArgs, ModelConfig, SamplingParams
from thenoise.models.pixel_base import PixelModel, expect_latent_width
from thenoise.upscale import UpscalerSpec
from thenoise.utils.image_tensor import ReferenceSizing
from thenoise.utils.lora_names import QKV
from thenoise.utils.math import round_up
from thenoise.vae import load_flux2_vae

logger = logging.getLogger(__name__)

#: The canvas the release documents: sides, area, aspect. None of them is a wall — the
#: architecture runs at any size and returns numbers — so they are warnings, and the only
#: hard geometry is :meth:`Ideogram46Model.resolve_size` rounding onto the latent cell.
MIN_SIDE = 256
MAX_SIDE = 8192
MAX_AREA = 4096 * 4096
MAX_ASPECT = 6

#: The prompt and reference-token budgets the release's config states. Past them a run is
#: slower and further from the training distribution, so these are warnings too: the
#: sequence has no length limit of its own and a prompt is never cut.
MAX_TEXT_TOKENS = 2048
MAX_REF_TOKENS = 20480


class Ideogram46Model(PixelModel):
    name = "ideogram46"

    #: The released preset: twelve steps of the turbo ladder, one DiT pass each.
    DEFAULT_PREFS = {
        **PixelModel.DEFAULT_PREFS,
        "steps": 12,
        "guidance_scale": 1.0,
        "sampler": "euler",
    }

    CAPABILITIES = {
        **PixelModel.CAPABILITIES,
        "kv_cache": False,
        "image": {**PixelModel.CAPABILITIES["image"], "i2i": True},
    }

    #: ``index_timestep_zero`` would promise a modulation this model does not have: its
    #: single AdaLN row covers the reference tokens at the sampled ``t`` like every other
    #: token, so both methods would be the same computation under different names.
    REF_METHODS = ("index",)

    #: One reference token covers a 2x2 block of latent cells, so a side has to land on a
    #: whole 32 pixels; references are never enlarged and never cropped.
    REFERENCE_SIZING = ReferenceSizing(
        fit="area", cap=MAX_AREA, align=32, down_only=True
    )

    SIGNATURE = IDEOGRAM46_SIGNATURE

    #: The released exports fuse the attention projections, as diffusers' own naming does
    #: not; everything else already agrees.
    lora_aliases = (QKV,)

    #: The release ships the stock Flux.2 VAE file, so the raw latent its Sesqui network
    #: reads is Flux.2's and the upscaler weights are shared with it.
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

        The release runs one pass per step and is tuned for it, so guidance is off by
        default rather than off by absence: ask for ``guidance_scale > 1`` and the
        unconditional branch is encoded and run as its own sequence, since its prompt is
        a different length and therefore a different set of positions.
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
        """Unit-variance noise in the DiT's frame, handed over as a canonical latent.

        The affine has to apply at both ends of the flow ODE for the interpolation to
        stay itself, and the top of this model's ladder is unit-variance noise in the
        frame the model denoises — so it is drawn there and mapped back here, with
        :meth:`prepare_latent` applying the forward map to arrive at the same numbers.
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

    def prepare_latent(
        self,
        latents: torch.Tensor,
        cond: Conditioning,
        params: SamplingParams,
        ref: Optional[torch.Tensor] = None,
        ref_method: str = "index",
    ) -> torch.Tensor:
        """Both branches' sequences and rotary tables, built ONCE before the loop.

        Everything that depends on the prompt length and the reference shapes — the
        embedded prefix, the position of every token, and with it the whole rope table —
        is step-invariant, so it is paid for here and :meth:`denoise_step` is a pure
        forward. Each branch stores its own table under its own name because their
        sequences are different lengths; the latent crosses into the DiT's frame on the
        way in, and the references with it.
        """
        dev = torch.device(self.device)
        refs = [to_dit(one.to(device=dev, dtype=self.dtype)) for one in ref or ()]
        self._warn_reference_budget(refs)

        grid = (latents.shape[-2], latents.shape[-1])
        self.dit.pe_embedder.clear()
        self._seq = self._branch(cond.cond, grid, refs, "joint")
        self._un_seq = (
            None if cond.null is None
            else self._branch(cond.null, grid, refs, "joint_uncond")
        )
        return to_dit(latents.to(device=dev, dtype=self.dtype))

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
        change of ``mu`` — the two are one curve — and is said to leave the preset.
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

    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        """One DiT forward (+ CFG), answering the velocity of the latent it was handed.

        The DiT returns the velocity of the flow ODE directly, which is the sign the
        shared Euler update ``x -= delta * v`` integrates. Both branches read the same
        prefix layout but their own sequence: the unconditional one is a different prompt
        length, so its positions — and its rope table — are its own.
        """
        dev = torch.device(self.device)
        t_full = torch.full((len(latents),), float(t), dtype=latents.dtype, device=dev)
        with torch.autocast(device_type=dev.type, dtype=self.dtype):
            pos = self.dit(latents, t_full, self._seq, self.dit.pe_embedder["joint"])
            if guidance_scale > 1.0 and self._un_seq is not None:
                neg = self.dit(
                    latents, t_full, self._un_seq, self.dit.pe_embedder["joint_uncond"]
                )
                return neg + guidance_scale * (pos - neg)
            return pos

    # ------------------------------------------------------------ editing
    def encode_reference(self, pixels: torch.Tensor) -> torch.Tensor:
        """Input pixels (``[C,H,W]`` in [-1, 1]) -> canonical latent ``[1, 128, h, w]``.

        The DiT's frame is applied to it in :meth:`prepare_latent`, with the target.
        """
        return self.vae.encode_pixels_to_latents(pixels.unsqueeze(0))

    def finalize_latent(self, latents: torch.Tensor, params: SamplingParams) -> torch.Tensor:
        """Back to the canonical latent, which is what the Flux.2 decoder reads."""
        return from_dit(latents)


__all__ = ["Ideogram46Model"]

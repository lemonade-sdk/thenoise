"""LTX 2.3/2.5 audiovisual video adapters for TheNoise's shared controller.

The controller owns execution, stages, LoRAs, cancellation, progress and encoding.
This module owns only the LTX kernels and the low-resolution -> refine transition.
All LTX numerical modules are native PyTorch and use TheNoise's existing
checkpoint loader, attention, quantization and memory-management seams.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass
from typing import ClassVar, Iterator

import torch
import torch.nn.functional as F
from torch import nn

from thenoise.dit.ltx_video.checkpoint import (
    VERSION_23, VERSION_25, load_original_components,
)
from thenoise.dit.ltx_video.keys import SIGNATURE_23, SIGNATURE_25
from thenoise.dit.ltx_video.sampling import (FULL_TERMINAL, MAIN_GRID, REFINE_GRID,
                                             full_sigmas)
from thenoise.models.config import EncodePromptArgs, VideoSamplingParams
from thenoise.models.video_base import VideoModel, Waveform
from thenoise.samplers import Step, sigma_ladder, sigma_steps
from thenoise.upscale import (UPSCALER_ROLE, LatentUpscaler, STRATEGIES, Refine,
                              Strategy, UpscalerSpec)
from thenoise.text_encoders.ltx_video import PROMPT_CONTEXT, load_ltx_gemma
from thenoise.utils.image_tensor import cover_crop
from thenoise.utils.c2s import C2SSupport, C2SView, Spectrum, grid_refs
from thenoise.utils.optimizations import COARSE_PHASE
from thenoise.vae.ltx_audio import LATENT_TOKENS_PER_SECOND
from thenoise.vae.ltx_video import TEMPORAL_COMPRESSION
from thenoise.video.spec import ResolvedVideo, VideoSpec, frame_grid

logger = logging.getLogger(__name__)

@dataclasses.dataclass(frozen=True)
class Frame:
    """One condition frame at each of the two canvases a pass runs between.

    Both are written together because a cleaning pass handed the frame its own resolution
    has never seen is a silent wrong answer.
    """

    low: torch.Tensor | None = None
    high: torch.Tensor | None = None


@dataclasses.dataclass(frozen=True)
class Clip:
    """The frames a request pins the clip to: its first, and optionally its last.

    One object rather than loose attributes because both ends are written and dropped
    together, and a clip left holding the previous clip's frame is a silent wrong answer.
    """

    start: Frame = Frame()
    end: Frame = Frame()


def _pack(x: torch.Tensor) -> torch.Tensor:
    """AV video tokens [B,C,T,H,W] -> [B,T*H*W,C]."""
    return x.permute(0, 2, 3, 4, 1).flatten(1, 3)


def _unpack(x: torch.Tensor, frames: int, height: int, width: int) -> torch.Tensor:
    return x.reshape(x.shape[0], frames, height, width, -1).permute(0, 4, 1, 2, 3)


@dataclass(frozen=True)
class AVConditioning:
    """Connector features for both streams, per the shared ``Conditioning`` convention:
    the ``null_*`` halves are ``None`` when guidance is off.
    """

    video: torch.Tensor
    audio: torch.Tensor
    mask: torch.Tensor
    null_video: torch.Tensor | None = None
    null_audio: torch.Tensor | None = None
    null_mask: torch.Tensor | None = None


class _PromptTower(nn.Module):
    """One TheNoise text-encoder residency role for Gemma and its LTX connectors."""

    def __init__(self, gemma: nn.Module, connectors: nn.Module):
        super().__init__()
        self.gemma = gemma
        self.connectors = connectors

    def forward(self, ids: torch.Tensor):
        """Gemma at the prompt's own length, then the connectors' fixed context.

        That width is a property of their learned registers, not of the tokenizer, so it
        is filled here: one copy of the features, instead of 48 layers of attention over
        a thousand positions of which two dozen are the prompt.
        """
        hidden = self.gemma(ids).to(self.connectors.dtype)
        pad = PROMPT_CONTEXT - hidden.shape[1]
        if pad < 0:
            raise ValueError(f"Gemma produced {hidden.shape[1]} tokens for a "
                             f"{PROMPT_CONTEXT}-wide connector context")
        hidden = F.pad(hidden, (0, 0, pad, 0))
        positions = torch.arange(PROMPT_CONTEXT, device=ids.device)
        mask = (positions >= pad).to(torch.long).expand(hidden.shape[0], -1)
        return self.connectors(hidden, mask)


class _ClipSpatialUpscaler(LatentUpscaler):
    """LTX's spatial x2 on the joined audiovisual latent: the picture half goes through
    the codec's raw space and comes back doubled, the sound rides through untouched.
    """

    scale = 2

    def __init__(self, model):
        self.model = model
        self.components = {UPSCALER_ROLE: model.upscaler}

    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        model = self.model
        t, h, w = model.clip_grid(model.step_params)
        video = _unpack(latents[:, :t * h * w], t, h, w)
        audio = latents[:, t * h * w:]
        raw = model.vae.from_canonical(video).to(model.upscaler.dtype)
        grown = model.vae.to_canonical(model.upscaler(raw)).float()
        return torch.cat((_pack(grown), audio), dim=1)


# Not in ``upscale.spec``, which cannot import an adapter.
STRATEGIES["ltx:spatial"] = Strategy(_ClipSpatialUpscaler.scale,
                                     lambda model, spec: _ClipSpatialUpscaler(model),
                                     roles=(UPSCALER_ROLE,))


class LTXVideo(VideoModel):
    """A shared LTX2.x kernel adapter with explicit 2.3/2.5 checkpoint differences."""

    version: ClassVar[str]
    COMPONENT_ROLES: ClassVar[tuple[str, ...]] = ("audio_vae", "upscaler",
                                                  "text_projection")
    CAPABILITIES = {**VideoModel.CAPABILITIES,
                    "video": {"t2v": True, "i2v": True, "flf2v": True,
                                  "ref2v": False}}
    #: The release's recipe is the two-span run; the pass that makes it is asked for rather
    #: than defaulted on, and a run that skips it is upstream's single-stage draft.
    LATENT_UPSCALE = UpscalerSpec(
        "ltx:spatial",
        refine=Refine(ladder=REFINE_GRID, share=3 / 8, seed_offset=5))
    DEFAULT_PREFS = {
        **VideoModel.DEFAULT_PREFS,
        "width": 768, "height": 512, "frames": 33, "fps": 24,
        "steps": 8, "guidance_scale": 1.0,
        "sampler": "euler", "ref_method": "index_timestep_zero",
    }
    #: In the video family this is not the default yet: validated models only.
    EXTRA_OPTIMIZATIONS = (COARSE_PHASE,)

    @classmethod
    def validate_paths(cls, checkpoints: dict[str, object]) -> None:
        for header in checkpoints.values():
            stated = str(header.metadata.get("model_version", "")
                         or header.metadata_json("config").get("model_version", ""))
            if stated and not stated.startswith(cls.version):
                raise ValueError(f"{header.path} states model_version {stated}, "
                                 f"which {cls.name} is not")
        if cls.version == VERSION_25 and "text_projection" in checkpoints:
            raise ValueError("LTX 2.5 keeps its text projections with --text-encoder")

    def __init__(self, *, config):
        super().__init__(config=config)
        self._clip = Clip()

        gemma, self.tokenizer, text_cfg = load_ltx_gemma(
            self.text_encoder_path, version=self.version,
            device=self._load_target(self.text_encoder_path),
        )
        components, _ = load_original_components(
            {"": self.dit_path, "vae": self.vae_path, **config.extra_paths,
             "text_encoder": self.text_encoder_path},
            version=self.version, gemma_text_config=text_cfg,
            headers=config.all_headers(),
            device_for=self.memory.device_for,
        )
        self.dit = components["dit"]
        self.vae = components["vae"]
        self.audio_vae = components["audio_vae"]
        self.vocoder = components["vocoder"]
        self.upscaler = components.get("upscaler")
        self.text_encoder = _PromptTower(gemma, components["connectors"])
        for role in ("vae", "audio_vae", "vocoder", "upscaler", "text_encoder"):
            module = getattr(self, role)
            if module is not None:
                self.memory.register(role, module)
        self.memory.register("dit", self.dit)
        logger.info("LTX %s loaded with shared MemoryManager residency", self.version)

    def _clear_weights(self):
        self.dit = self.vae = self.text_encoder = self.tokenizer = None
        self.audio_vae = self.vocoder = self.upscaler = None
        self.clear_video_state()

    def clear_video_state(self) -> None:
        """Drop reference latents on normal completion and on every failure/cancel."""
        super().clear_video_state()
        self._clip = Clip()
        self._c2s_grid = None

    def latent_pass(self):
        """The pass belongs to the release's spatial upscaler, and so is offered only when
        that checkpoint was loaded: without it every run is the single-stage draft, at the
        canvas the request names, with nothing to ask for or decline.
        """
        return self.LATENT_UPSCALE if self.upscaler is not None else None

    def resolve_size(self, width, height):
        # The codec's own compression, and nothing else: a request names the canvas the
        # DiT samples, and the file lands on twice that because the pass doubles it.
        grid = self.vae.spatial_compression_ratio
        width, height = (width // grid) * grid, (height // grid) * grid
        if width < grid or height < grid:
            raise ValueError(f"LTX requires width and height >= {grid} pixels")
        return width, height

    def default_edit_size(self, width, height):
        area = self.DEFAULT_PREFS["width"] * self.DEFAULT_PREFS["height"]
        scale = math.sqrt(area / (width * height))
        return round(width * scale), round(height * scale)

    def resolve_video(self, spec: VideoSpec) -> ResolvedVideo:
        r = super().resolve_video(spec)
        # Step count, guidance and solver are the request's: the released recipe is
        # DEFAULT_PREFS, and the schedule resamples the published grid to whatever else
        # is asked for. Mode/LoRA support is validated by the shared controller.
        return dataclasses.replace(r, frame_count=frame_grid(
            r.frame_count, compression=TEMPORAL_COMPRESSION, upward=r.explicit_frames))

    def encode_prompt(self, args: EncodePromptArgs) -> AVConditioning:
        """Both connector streams, and the unconditional halves guidance needs.

        Each prompt is encoded on its own. The released pipeline batches them, which
        means padding every prompt to the context width; alone, a prompt is 48 layers of
        attention over its own length and needs no mask at all. Two rows of two dozen
        tokens are not worth a wider kernel.
        """
        need_null = args.guidance_scale > 1.0 or bool(args.negative_prompt.strip())
        prompts = [args.prompt, args.negative_prompt] if need_null else [args.prompt]
        rows = [self.text_encoder(self.tokenizer.encode(prompt).to(self.device))
                for prompt in prompts]
        if not need_null:
            return AVConditioning(*rows[0])
        return AVConditioning(*rows[0], *rows[1])

    def fit_references(self, images, target):
        if len(images) > 2:
            raise ValueError("LTX pins a clip on its first frame and, at most, its last")
        return [cover_crop(image, target[0], target[1]) for image in images]

    def encode_references(self, pixels, frames=1):
        """Each frame the request pins, once, at the canvas the spans sample.

        A cleaning's own canvas is the pass's to encode, so a run that declines it pays
        for no second encode. The codec casts at its own boundary, as on decode.
        """
        with torch.no_grad():
            return [self.vae.encode_pixels_to_latents(image[None, :, None].to(self.device))
                    for image in pixels]

    def _geometry(self, params: VideoSamplingParams):
        """Latent (frames, height, width) for the canvas ``params`` names."""
        frames = (params.frames - 1) // self.vae.temporal_compression_ratio + 1
        compress = self.vae.spatial_compression_ratio
        return frames, params.height // compress, params.width // compress

    def clip_grid(self, params: VideoSamplingParams):
        """:meth:`_geometry`, for whatever has to split a clip latent on the grid."""
        return self._geometry(params)

    def init_latents(self, params: VideoSamplingParams):
        t, h, w = self._geometry(params)
        audio_length = max(1, round(params.frames / params.fps * LATENT_TOKENS_PER_SECOND))
        dev = self.device
        seed = torch.Generator(device=dev).manual_seed(params.seed)
        video = torch.randn((1, self.vae.latent_channels, t, h, w),
                            generator=seed, device=dev, dtype=torch.float32)
        audio = torch.randn((1, audio_length, 128),
                            generator=seed, device=dev, dtype=torch.float32)
        return torch.cat((_pack(video), audio), dim=1)

    def prepare_latent(self, latents, cond, params, ref=None, ref_method="index"):
        """Overwrite the clip's endpoints once, and keep them for every step besides.

        A pinned frame is never denoised rather than re-injected every step: the per-token
        timestep :meth:`_velocity` takes from the same mask makes its velocity come back
        zero, so the solver leaves it where it was written.
        """
        clip = Clip()
        if ref:
            if ref_method != "index_timestep_zero":
                raise ValueError("LTX pins a condition frame at timestep zero; it has no"
                                 f" '{ref_method}' path")
            if len(ref) not in (1, 2):
                raise ValueError("LTX pins its first frame and, at most, the frame it ends"
                                 f" on; it was handed {len(ref)}")
            clip = Clip(start=Frame(low=ref[0]),
                        end=Frame(low=ref[1]) if len(ref) > 1 else Frame())
            t, h, w = self._geometry(params)
            latents = latents.clone()
            for index, frame in ((0, clip.start), (t - 1, clip.end)):
                if frame.low is None:
                    continue
                if frame.low.shape != (1, self.vae.latent_channels, 1, h, w):
                    raise ValueError("LTX condition-frame latent geometry mismatch")
                latents[:, index * h * w:(index + 1) * h * w] = _pack(frame.low)
        self._clip = self._c2s_clip = clip
        self._c2s_full_grid = self._geometry(params)
        self._c2s_grid = None
        return latents

    # ------------------------------------------------------------- coarse phase
    #: The grid the walk stands on while the plan has it off canvas; None at
    #: the canvas the request named.
    _c2s_grid: tuple[int, int, int] | None = None
    _c2s_full_grid: tuple[int, int, int] = (0, 0, 0)
    #: The pinned endpoints as prepared. Every move rebuilds ``_clip`` from
    #: these; rebuilding from the last resample would compound the blur, and
    #: landing must hand back the tensors the encode produced.
    _c2s_clip: Clip = Clip()

    def c2s_support(self) -> C2SSupport:
        # Provisional: the wan family's fitted codec stands in, as the nearest
        # measured one -- scripts/c2s_fit_spectrum.py --model ltx_video has not
        # run. The frame axis is locked (the image family's video codec measures
        # it near-white); the pinned endpoints are canvas frames and ride the
        # moves, rebuilt from the prepared originals.
        #
        # The 16-cell floor is the model's own, not a measurement: its rope
        # names physical coordinates (rank x the 32x codec), so a grid under
        # ~512px per side is a smaller video than LTX was ever trained on,
        # not this one drawn smaller. The first smokes faded in through layout
        # collapse at 480x640 -- the one canvas where the feature also had
        # nothing to win. The spectrum fit retires the borrowed preset; this
        # floor stands regardless of what the fit says.
        return C2SSupport(Spectrum(A_sp=423.09, beta_sp=2.359),
                          min_spatial_cells=16, name="ltx_video")

    def c2s_view(self, params):
        """Bridge the pack: video tokens, then audio tokens, over the run's canvas.

        The sound has no coarse form and waits out each move at full width.
        """
        held: list[torch.Tensor] = []

        def to_canvas(x, grid):
            t, h, w = grid
            nv = t * h * w
            held[:] = [x[:, nv:]]
            return _unpack(x[:, :nv], t, h, w)

        def to_frame(canvas):
            return torch.cat((_pack(canvas), held[0]), dim=1)

        return C2SView(self._geometry(params), to_canvas, to_frame)

    def on_c2s_grid(self, grid, x) -> None:
        """Put the walk's grid on record and rescale the pinned endpoints.

        The trunk rewrites its per-token timesteps and its pin injections from
        its geometry every step, so recording the grid is nearly all a move
        needs. The pinned frames ride it rebuilt from the prepared originals,
        and landing hands those back untouched.
        """
        grid = tuple(int(v) for v in grid)
        self._c2s_grid = None if grid == self._c2s_full_grid else grid
        src = self._c2s_clip
        if self._c2s_grid is None:
            self._clip = src
            return
        _, h, w = grid
        full = self._c2s_full_grid

        def ride(frame: Frame) -> Frame:
            if frame.low is None:
                return frame
            return dataclasses.replace(
                frame, low=grid_refs([frame.low], (full[1], full[2]), (h, w))[0])

        self._clip = Clip(start=ride(src.start), end=ride(src.end))

    def schedule(self, params: VideoSamplingParams) -> list[Step]:
        """The published main ladder, resampled to the request's ``steps``.

        The cleaning tail is not in it: the pass's own recipe walks ``REFINE_GRID``.

        The distilled grid is eight published points with nothing in them to shift, so a
        requested shift asks for the other release: the full model's scheduler.
        """
        shift = params.flow_shift
        grid = (full_sigmas(params.steps, shift)
                if shift is not None else sigma_ladder(MAIN_GRID, params.steps))
        if shift is not None:
            self.warn_off_release_ladder(shift, "the full model's ladder, stretched to"
                                                f" {FULL_TERMINAL}")
        return sigma_steps(grid, self.device, torch.float32)

    def _pin_at(self, pixels: torch.Tensor, params: VideoSamplingParams):
        """A frame the request pinned, resampled in pixels and then encoded — not a grid
        resample of the encode, which is not the picture the request handed over.
        """
        frame = pixels[None, :, None].to(self.device)
        grown = F.interpolate(frame[:, :, 0], size=(params.height, params.width),
                              mode="bilinear", align_corners=False)[:, :, None]
        with torch.no_grad():
            return self.vae.encode_pixels_to_latents(grown)

    def enter_refine(self, latents, cond, params, frames=()):
        """Write the clip's endpoints at the pass's own resolution.

        After the re-noise, or the noise is written over; the trunk re-pins the frame on
        every step besides.
        """
        x = super().enter_refine(latents, cond, params, frames)
        t, h, w = self._geometry(params)
        video = _unpack(x[:, :t * h * w], t, h, w)
        audio = x[:, t * h * w:]
        first = self._pin_at(frames[0], params) if len(frames) else None
        last = self._pin_at(frames[-1], params) if len(frames) > 1 else None
        if first is not None:
            video[:, :, :1] = first
        if last is not None:
            video[:, :, -1:] = last
        self._clip = Clip(start=Frame(low=self._clip.start.low, high=first),
                          end=Frame(low=self._clip.end.low, high=last))
        return torch.cat((_pack(video), audio), dim=1)

    def denoise_step(self, latents, t, cond: AVConditioning, guidance_scale: float, i):
        """One step of the joined audio+video latent.

        Guidance is the shared two-forward CFG, one scale over both streams. The released
        distilled checkpoints run with it off; upstream's separate audio scale,
        ``guidance_rescale``, STG and modality-isolation guidance are not implemented here
        (see ``docs/models/ltx.md``).
        """
        vel = self._velocity(latents, t, cond.video, cond.audio, cond.mask)
        if cond.null_video is None:
            return vel
        uncond = self._velocity(latents, t,
                                cond.null_video, cond.null_audio, cond.null_mask)
        return uncond + guidance_scale * (vel - uncond)

    def _velocity(self, latents, t, video_cond, audio_cond, cond_mask) -> torch.Tensor:
        if self._segment is None:
            raise RuntimeError("LTX denoise_step is outside a segment")
        params = self.step_params
        near = self._refining is None
        lt, h, w = self._c2s_grid or self._geometry(params)
        nv = lt * h * w
        video = latents[:, :nv]
        audio = latents[:, nv:]
        if video.shape[1] != nv or audio.shape[-1] != 128:
            raise ValueError("LTX video/audio latent geometry mismatch")
        scaled_t = t.reshape(1).to(device=self.device, dtype=torch.float32) * float(
            self.dit.config.timestep_scale_multiplier
        )
        vtime = scaled_t
        mask = None
        pinned = [(index, frame.low if near else frame.high)
                  for index, frame in ((0, self._clip.start), (lt - 1, self._clip.end))]
        pinned = [(index, ref) for index, ref in pinned if ref is not None]
        if pinned:
            mask = torch.zeros((1, nv), device=self.device, dtype=torch.float32)
            video = video.clone()
            for index, ref in pinned:
                mask[:, index*h*w:(index + 1)*h*w] = 1.0
                video[:, index*h*w:(index + 1)*h*w] = _pack(ref).to(video.dtype)
            vtime = scaled_t[:, None] * (1 - mask)
        # 2.5's learned marker names the latent frame carrying a single pixel frame -- the
        # causal codec's first -- which is what ComfyUI adds it to on every run. A pinned
        # ending sits inside a whole temporal window, so it is not one of those.
        keyframes = None
        if self.dit.config.use_keyframes_abs_pos_embedding:
            keyframes = torch.zeros((1, nv), device=self.device, dtype=torch.float32)
            keyframes[:, :h*w] = 1.0
        dtype = self.dit.dtype
        pv, pa = self.dit(
            hidden_states=video.to(dtype),
            audio_hidden_states=audio.to(dtype),
            encoder_hidden_states=video_cond,
            audio_encoder_hidden_states=audio_cond,
            encoder_attention_mask=cond_mask,
            audio_encoder_attention_mask=cond_mask,
            timestep=vtime,
            audio_timestep=scaled_t,
            sigma=scaled_t,
            audio_sigma=scaled_t,
            num_frames=lt, height=h, width=w, fps=params.fps,
            audio_num_frames=audio.shape[1],
            video_keyframes_mask=keyframes,
            use_cross_timestep=True,
        )
        if mask is not None:
            pv = pv.float() * (1 - mask)[:, :, None]
        return torch.cat((pv.float(), pa.float()), dim=1)

    def finalize_latent(self, latents, params):
        self._clip = Clip()
        return latents

    def audio_components(self) -> tuple[str, ...]:
        return ("audio_vae", "vocoder")

    def decode_audio(self, latents, params: VideoSamplingParams):
        t, h, w = self._geometry(params)
        a = latents[:, t * h * w:]
        mel = self.audio_vae.decode_to_mel(a)
        sound = self.vocoder(mel.to(self.vocoder.dtype))
        return Waveform(sound, self.vocoder.output_sampling_rate)

    def decoded_pixels(self, spec: ResolvedVideo) -> int:
        # The released decoder is not causal along time: every output frame depends on
        # every latent frame, so all of them are live before the first one is yielded --
        # and the decode holds the delivered canvas, not the sampled one.
        return spec.delivered[0] * spec.delivered[1] * spec.frame_count

    def decode_frames(self, latents,
                      params: VideoSamplingParams) -> Iterator[torch.Tensor]:
        t, h, w = self._geometry(params)
        video = _unpack(latents[:, :t*h*w], t, h, w)
        pixels = self.vae.decode_to_pixels(video)
        for i in range(pixels.shape[2]):
            # VideoPipelineController converts these [-1,1] pixels once, not twice.
            yield pixels[0, :, i].float().clamp(-1, 1)


class LTX23Video(LTXVideo):
    name = "ltx23"
    version = VERSION_23
    SIGNATURE = SIGNATURE_23
    #: Its codecs, vocoder and projections ship inside the transformer file -- in BF16
    #: and in the quantised releases that pack the same way.
    REQUIRED_COMPONENTS = ("text_encoder",)


class LTX25Video(LTXVideo):
    name = "ltx25"
    version = VERSION_25
    SIGNATURE = SIGNATURE_25
    #: No all-in-one 2.5 release: its codecs and upscaler ship apart.
    REQUIRED_COMPONENTS = ("vae", "text_encoder")

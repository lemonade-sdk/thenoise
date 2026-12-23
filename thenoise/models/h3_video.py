"""H3 video adapter — one packed sequence carrying a clip and its sound.

Two streams, one solver, so the audio travels in a *carry* whose affine map lives in
:mod:`thenoise.dit.h3.sampling` and the two conversions in and out of it live here. The
codecs keep their own clocks: the picture's length is what the video codec decodes back from
its latent frames, the sound's forty latent frames to the second.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass
from typing import (TYPE_CHECKING, Iterator, List, NamedTuple, Optional,
                    Sequence, Tuple)

import torch
import torch.nn.functional as F

from thenoise.dit.h3 import (
    H3_AV_SIGNATURE,
    H3Params,
    Keyframe,
    Layout,
    pixel_frames,
    Reference,
    detect_params,
    load_h3_av_dit,
)
from thenoise.dit.h3 import sampling as h3_sampling
from thenoise.dit.h3.layout import (FRAME_PER_TOKEN, FRAME_RESCALE, PATCH_SIZE,
                                    CarryShape, time_spans)
from thenoise.dit.h3.encoder import (
    GuideMedia,
    VISION_FRAMES_PER_SECOND,
    VISION_SHORT_EDGE,
    VIDEO_CLIP_LABEL,
    VIDEO_PICTURE_LABEL,
    VIDEO_SOUND_LABEL,
    load_h3_text_encoder,
)
from thenoise.models.base import Conditioning
from thenoise.models.config import (
    EncodePromptArgs,
    ModelConfig,
    SamplingParams,
    VideoSamplingParams,
)
from thenoise.models.video_base import Condition, VideoModel, Waveform
from thenoise.samplers import Step
from thenoise.upscale import (UPSCALER_ROLE, STRATEGIES, LatentUpscaler, Refine,
                              Strategy, UpscalerSpec)
from thenoise.upscale.h3_net import load_h3_latent_resizer
from thenoise.utils.c2s import C2SSupport, C2SView, Spectrum, grid_refs
from thenoise.utils.optimizations import (
    COARSE_PHASE,
    DEFAULT_OPTIMIZATIONS,
    SPARSE_ATTENTION,
)
from thenoise.utils.sol_attention import routing_unavailable
from thenoise.utils.image_tensor import (
    ReferenceSizing, cover_crop, resize_to_short_edge)
from thenoise.utils.safetensors import Header
from thenoise.vae import load_h3_audio_vae, load_h3_video_family_vae
from thenoise.vae.h3 import (CLIP_LENGTH, TIME_RATIO, TemporalPlan,
                             snap_frames)
from thenoise.video.chain import ChainState, CycleCarryPlan
from thenoise.video.spec import ResolvedVideo, VideoSpec

if TYPE_CHECKING:  # pragma: no cover - only for annotations
    from PIL import Image

logger = logging.getLogger(__name__)

#: Pixels a latent cell covers once the DiT has patched it: 16 by the codec, 2 again by
#: the model. A canvas off this grid would be padded on the way in and cropped on the way
#: out, which is a resample nobody asked for.
CANVAS_MULTIPLE = 32

#: The area the release was trained at (1344×768 at 24 fps). Bigger works — the rope
#: normalizes by area, so the lattice does not break — but it is off distribution.
TRAINING_AREA = 768 * 1344

#: The head a continuation locks by default, in latent frames: the window the
#: ecosystem calls nearly seamless. A starting value to watch, not a trained one.
CARRY_HEAD_T = 7

#: The carried sound window in audio latents, deliberately shorter than the head:
#: longer windows hold the sound closer at one join and return it duller at the
#: next.
CARRY_SOUND_T = 30


class H3Carry(NamedTuple):
    """What a parent leaves its continuation: the picture tail as the sampler left
    it, to be the new clip's conditioned head, and the sound tail that will be
    heard reaching back to the join. Latent frames of the parent's own canvas;
    neither round-trips a codec.
    """

    video: torch.Tensor
    audio: Optional[torch.Tensor] = None


@dataclass
class H3VideoConditioning(Conditioning):
    """``Conditioning`` plus the modality tags the DiT modulates by, per branch: an
    non-empty negative prompt puts the keyframes at a different offset in each.
    """

    tags: Optional[torch.Tensor] = None
    null_tags: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class _Streams:
    """The run's two latents, and the one flat tensor the solver steps between them.

    The streams cannot share an axis, so the pack is flat and the split is a count.
    """

    video: Tuple[int, int, int, int]
    audio: Tuple[int, int, int]

    @property
    def video_rows(self) -> int:
        return math.prod(self.video)

    @property
    def audio_rows(self) -> int:
        return math.prod(self.audio)

    def split(self, flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = self.video_rows
        if flat.shape[1] != n + self.audio_rows:
            raise ValueError(
                f"the clip carries {self.video_rows} video and {self.audio_rows} audio "
                f"values, the latent has {flat.shape[1]}"
            )
        return (flat[:, :n].reshape((1, *self.video)),
                flat[:, n:].reshape((1, *self.audio)))

    def join(self, video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        return torch.cat((video.reshape(1, -1), audio.reshape(1, -1)), dim=1)


class _ClipResizer(LatentUpscaler):
    """The picture half of the pack at the canvas the run stands on — during a pass, still
    the sampled one, since it grows on the way out — with its sound riding through.
    """

    scale = 2

    def __init__(self, model):
        self.model = model
        self.components = {UPSCALER_ROLE: model.upscaler}

    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        model = self.model
        streams = model._streams(model.step_params)
        video, audio = streams.split(latents)
        grown = model.upscaler(
            video.to(model.device, model.dtype),
            (self.scale * video.shape[-2], self.scale * video.shape[-1]))
        return streams.join(grown.float(), audio)


STRATEGIES["h3:resizer2d"] = Strategy(_ClipResizer.scale,
                                      lambda model, spec: _ClipResizer(model),
                                      roles=(UPSCALER_ROLE,))


class H3VideoModel(VideoModel):
    """MiniMax H3: video with audio, keyed on frames or conditioned on references."""

    name = "h3_video"

    REQUIRED_COMPONENTS = ("vae", "text_encoder")
    COMPONENT_ROLES = ("audio_vae", UPSCALER_ROLE)

    DEFAULT_PREFS = {
        **VideoModel.DEFAULT_PREFS,
        "width": 1344, "height": 768, "frames": 124, "fps": 24,
        "steps": 20, "guidance_scale": 1.0, "flow_shift": 12.0,
        "sampler": "euler", "ref_method": "index_timestep_zero",
        "optimizations": (*DEFAULT_OPTIMIZATIONS, SPARSE_ATTENTION, COARSE_PHASE),
    }

    CAPABILITIES = {**VideoModel.CAPABILITIES,
                    "video": {"t2v": True, "i2v": True, "flf2v": True,
                                  "ref2v": True,
                                  "carry_conditions": True}}

    LATENT_UPSCALE = UpscalerSpec("h3:resizer2d", scale=2,
                                  refine=Refine(ladder=(0.20, 0.0), steps=4,
                                                sampler="euler"))

    #: What the canvas means to a reference: an area to fit into, never a frame to crop
    #: to. ``guide_fit`` restates the cap as the run's own canvas.
    REFERENCE_SIZING = ReferenceSizing(
        fit="area", cap=DEFAULT_PREFS["width"] * DEFAULT_PREFS["height"],
        align=CANVAS_MULTIPLE, down_only=True)
    def sparse_routing_blocked(self):
        return routing_unavailable(self.device, self.dtype, self.params.head_dim)

    #: A keyframe enters at a fixed timestep and is never denoised, which is what
    #: ``index_timestep_zero`` means here.
    REF_METHODS = ("index_timestep_zero",)

    SIGNATURE = H3_AV_SIGNATURE

    @classmethod
    def validate_paths(cls, checkpoints: dict[str, Header]) -> None:
        super().validate_paths(checkpoints)
        if "audio_vae" not in checkpoints:
            raise ValueError(
                f"{cls.name} decodes a sound as well as a picture, so it needs "
                "--audio-vae"
            )

    def __init__(self, *, config: ModelConfig):
        super().__init__(config=config)

        self.params: H3Params = detect_params(self.header, self.SIGNATURE)
        self.dit = load_h3_av_dit(
            self.header, self.params,
            device=self._load_target(self.dit_path), dtype=config.dtype,
        )

        logger.info("Loading H3 video VAE from %s", self.vae_path)
        self.vae = load_h3_video_family_vae(self.vae_path,
                                            device=self._load_target(self.vae_path))

        audio_path = config.extra_paths["audio_vae"]
        logger.info("Loading H3 audio VAE from %s", audio_path)
        self.audio_vae = load_h3_audio_vae(audio_path,
                                           device=self._load_target(audio_path))
        if self.params.audio_dim != self.audio_vae.z_dim:
            raise ValueError(
                f"{audio_path} decodes a {self.audio_vae.z_dim}-channel audio latent "
                f"while this DiT emits {self.params.audio_dim}; the two codecs are not a "
                "pair"
            )

        resizer_path = config.extra_paths.get(UPSCALER_ROLE, "")
        self.upscaler = (load_h3_latent_resizer(
            resizer_path, device=self._load_target(resizer_path), dtype=config.dtype)
            if resizer_path else None)
        if self.upscaler is not None and self.upscaler.latent_channels != self.vae.z_dim:
            raise ValueError(
                f"{resizer_path} resizes a {self.upscaler.latent_channels}-channel latent "
                f"while this codec writes {self.vae.z_dim}; that is not this model's "
                "latent space")

        logger.info("Loading H3 text encoder from %s", config.text_encoder_path)
        self.text_encoder = load_h3_text_encoder(
            config.text_encoder_path,
            dtype=config.dtype,
            device=self._load_target(config.text_encoder_path),
            picture_label=VIDEO_PICTURE_LABEL, clip_label=VIDEO_CLIP_LABEL,
            sound_label=VIDEO_SOUND_LABEL,
        )

        self.memory.register("dit", self.dit)
        self.memory.register("vae", self.vae)
        self.memory.register("audio_vae", self.audio_vae)
        self.memory.register("text_encoder", self.text_encoder)
        if self.upscaler is not None:
            self.memory.register(UPSCALER_ROLE, self.upscaler)

        self._reset_run()
        logger.info("H3 video model ready on %s (%s)", config.device, config.dtype)

    # ------------------------------------------------------------ request
    def resolve_size(self, width: int, height: int) -> Tuple[int, int]:
        """Rounded down onto the grid; the trained area is a warning, not a wall."""
        size = (width // CANVAS_MULTIPLE * CANVAS_MULTIPLE,
                height // CANVAS_MULTIPLE * CANVAS_MULTIPLE)
        if 0 in size:
            raise ValueError(f"H3 video requires width and height of at least {CANVAS_MULTIPLE}")
        if size[0] * size[1] > TRAINING_AREA:
            logger.warning(
                "%dx%d is more area than H3 video was trained on (%d); the rope "
                "normalizes by area, so this runs — it is just off distribution",
                size[0], size[1], TRAINING_AREA)
        return size

    def default_edit_size(self, width: int, height: int) -> Tuple[int, int]:
        """An unnamed keyed clip is sampled at its first frame's aspect, at the default area."""
        area = self.DEFAULT_PREFS["width"] * self.DEFAULT_PREFS["height"]
        scale = math.sqrt(area / (width * height))
        return round(width * scale), round(height * scale)

    def resolve_video(self, spec: VideoSpec) -> ResolvedVideo:
        resolved = super().resolve_video(spec)
        # Steps, guidance and solver stay the request's: DEFAULT_PREFS is the released
        # recipe and the schedule is rebuilt from whatever steps are asked for.
        return dataclasses.replace(
            resolved, frame_count=snap_frames(resolved.frame_count,
                                              upward=resolved.explicit_frames))

    def carry_plan(self):
        """The masked route exists and is trained: conditioned rows inside the clip's
        own spans, read at the conditioned timestep, are the architecture's native
        way to hold finished frames. The window is the decode plan's: whole
        latent frames of a five-frame, seventeen-pixel cycle, and a tail one
        cycle from the end — the last cycle is where the model winds motion down.
        """
        return CycleCarryPlan(temporal=TIME_RATIO, default_head=CARRY_HEAD_T,
                              tail_drop=CLIP_LENGTH, sound_rescale=FRAME_RESCALE,
                              default_sound_t=CARRY_SOUND_T,
                              schedule=FRAME_PER_TOKEN)

    def carry_condition(self, state: ChainState, head_t: int, sound_t: int,
                        total_t: int) -> H3Carry:
        """The parent's tails, cut to what this clip will lock and what it will hear.

        The picture tail is the last ``head_t`` latent frames *before the wind-down*
        the parent recorded — never its final frames, which were made to end a clip.
        The sound tail is the same moment found on the audio grid: the wind-down in
        pixels, re-timed at the clip's own rate, and the grid rounds it to a whole
        audio latent, which is the ~8 ms per link the research names and no window
        placement removes.
        """
        plan = self.carry_plan()
        drop_t = plan.latents_for(state.tail_drop) if state.tail_drop else 0
        end = state.latents.shape[2] - drop_t
        if end < head_t:
            raise ValueError(
                f"continues a clip whose usable {end} latent frames — "
                f"{state.latents.shape[2]} less the recorded {drop_t}-frame "
                f"wind-down — cannot give a {head_t}-frame head")
        video = state.latents[:, :, end - head_t:end]
        audio = None
        if sound_t:
            if state.audio is None:
                raise ValueError("this hand-off carries no sound: carry_sound"
                                 " continues nothing")
            sound_t = min(sound_t, int(sum(time_spans(head_t))))
            end_rows = min(
                state.audio.shape[-1],
                round((state.frames - state.tail_drop) / state.fps
                      * self.audio_vae.latents_per_second))
            if end_rows < sound_t:
                raise ValueError(
                    f"the parent leaves {end_rows} usable audio latents, fewer"
                    f" than the {sound_t} the window asks for")
            audio = state.audio[..., end_rows - sound_t:end_rows]
        # Coarse-to-fine resamples the canvas, and a carried head is a promise of
        # exact latents: the run stays dense from the moment a carry is read.
        self._carrying = True
        return H3Carry(video=video.contiguous(),
                       audio=None if audio is None else audio.contiguous())

    def fit_references(self, images: Sequence["Image.Image"],
                       target: Tuple[int, int]) -> List["Image.Image"]:
        """Cover-crop, both frames alike.

        The release's node stretches its first frame to the canvas and crops its last,
        which differs from cropping both only when the request names a size whose aspect
        the picture disagrees with — and a keyframe that is stretched is a keyframe the
        clip will not start on.
        """
        if len(images) > 2:
            raise ValueError("H3 video keys a clip on its first frame and, at most, its last")
        return [cover_crop(image, target[0], target[1]) for image in images]

    def guide_fit(self, target):
        """Scaled into the run's area, never cropped: a reference packs on a grid of its
        own, and the canvas only bounds how much area that grid covers.
        """
        return dataclasses.replace(self.REFERENCE_SIZING,
                                  cap=target[0] * target[1]).apply

    def encode_sound(self, pcm, sample_rate=None) -> torch.Tensor:
        """The codec's posterior mean for a reference's sound, in its own latent shape.

        Mono becomes the two lanes the stream carries, and any rate is moved here: a
        latent frame is a fixed number of samples at the codec's rate, so the sound has to
        arrive on that grid to be a condition at all.
        """
        return self.audio_vae.encode_to_latents(pcm, sample_rate)

    def encode_references(self, pixels, frames=1) -> List[torch.Tensor]:
        """One latent per condition, in the order the prompt labels them.

        A condition carries its own frames and the codec is causal, so a reference clip
        goes through in one piece and comes back one latent for all of them, cropped to the
        ladder the decoder walks. One frame in is the codec's posterior mean, the same
        answer every time.
        """
        clips = [one[:, None] if one.ndim == 3 else one[:, :guide_clip(one.shape[1])]
                 for one in pixels]
        return [self.vae.encode_pixels_to_latents(clip[None]) for clip in clips]

    # ------------------------------------------------------------ conditioning
    def encode_prompt(self, args: EncodePromptArgs) -> H3VideoConditioning:
        """Prompt and conditions through the language model, as raw conditioning.

        The negative branch sees the same conditions: a keyframe is not something to steer
        away from.
        """
        media = presented(args.image, args.guides)
        cond, cond_mask, tags = self.text_encoder(args.prompt, media)
        null = null_mask = null_tags = None
        if args.guidance_scale > 1.0:
            null, null_mask, null_tags = self.text_encoder(args.negative_prompt, media)
        return H3VideoConditioning(
            cond=cond, cond_mask=cond_mask, null=null, null_mask=null_mask,
            tags=tags, null_tags=null_tags,
        )

    def fuse_text(self, cond: Conditioning) -> H3VideoConditioning:
        """Project the prompt into the trunk once per run: it does not depend on the step."""
        dev = torch.device(self.device)
        return H3VideoConditioning(
            cond=self.dit.refine_text(cond.cond.to(dev, self.dtype)),
            cond_mask=cond.cond_mask,
            null=(None if cond.null is None
                  else self.dit.refine_text(cond.null.to(dev, self.dtype))),
            null_mask=cond.null_mask,
            tags=getattr(cond, "tags", None),
            null_tags=getattr(cond, "null_tags", None),
        )

    # ------------------------------------------------------------ latent pass
    def latent_pass(self):
        """The pass is the resizer checkpoint, so there is none until one is loaded."""
        return self.LATENT_UPSCALE if self.upscaler is not None else None

    # ------------------------------------------------------------ the run
    def _guide_sound(self, latent: torch.Tensor, frame: Optional[int],
                     frames: int, target_t: int) -> torch.Tensor:
        """A condition's sound, cut to the room the clip's audio timeline has for it.

        An anchored soundtrack sits inside the clip's own stretch of the time axis, so it
        ends where the clip does; one whose anchor leaves no whole audio frame is a sound
        this run cannot place. A condition with no frame keeps all of itself, because it
        moves the target ahead of it rather than into it.
        """
        if frame is None:
            return latent
        room = math.floor(target_t - FRAME_RESCALE * frame)
        if room < 1:
            raise ValueError(
                f"a sound anchored at frame {frame} has no room left in the {target_t} "
                f"audio frames of a {frames}-frame clip")
        return latent[..., :min(latent.shape[-1], room)]

    def _streams(self, params: VideoSamplingParams) -> _Streams:
        """The two latent shapes a request of this length and size implies."""
        video_t = TemporalPlan.of_frames(params.frames).latent_t
        h = params.height // self.vae.spatial_compression
        w = params.width // self.vae.spatial_compression
        # The sound is as long as the picture is, counted in the audio codec's frames.
        audio_t = max(1, round(params.frames / params.fps * self.audio_vae.latents_per_second))
        return _Streams(video=(self.vae.z_dim, video_t, h, w),
                        audio=(self.audio_vae.z_dim, 2, audio_t))

    def init_latents(self, params: VideoSamplingParams) -> torch.Tensor:
        """Noise for both streams as one flat row: the carry is 1 at pure noise, so neither
        stream needs pre-scaling to travel together.
        """
        dev = torch.device(self.device)
        streams = self._streams(params)
        generator = torch.Generator(device=dev).manual_seed(params.seed)
        video = torch.randn(streams.video, generator=generator, device=dev, dtype=torch.float32)
        audio = torch.randn(streams.audio, generator=generator, device=dev, dtype=torch.float32)
        return streams.join(video, audio)

    def prepare_latent(
        self,
        latents: torch.Tensor,
        cond: Conditioning,
        params: VideoSamplingParams,
        ref: Optional[List[torch.Tensor]] = None,
        ref_method: str = "index",
        conditions: Sequence[Condition] = (),
    ) -> torch.Tensor:
        """Build the packing this run steps through; the latent itself is untouched.

        ``conditions`` have been through the codec already, each with the frame it is
        anchored at or with none, and each carrying a picture, a sound, or the two of them
        as one condition.
        """
        arrivals = _as_list(ref)
        carry = next((one for one in arrivals if isinstance(one, H3Carry)), None)
        keyframes = [one for one in arrivals if not isinstance(one, H3Carry)]
        if ((keyframes or conditions or carry is not None)
                and ref_method != "index_timestep_zero"):
            raise ValueError(
                "H3 video reads a condition at the conditioned timestep and never "
                f"denoises it; '{ref_method}' describes overwriting a frame of the clip"
            )
        dev = torch.device(self.device)
        streams = self._streams(params)
        carry_shape = None
        if carry is not None:
            if (carry.video.shape[2] > streams.video[1]
                    or tuple(carry.video.shape[3:]) != tuple(streams.video[2:])):
                raise ValueError(
                    f"the carried head is {tuple(carry.video.shape[2:])} latents and"
                    f" this clip samples {tuple(streams.video[1:])}: a chain keeps"
                    " its canvas")
            head_t = carry.video.shape[2]
            carry_shape = CarryShape(latent_t=head_t,
                                     audio_t=0 if carry.audio is None
                                     else carry.audio.shape[-1])
            # The head enters as the clip's own first frames, exact: the solver
            # will never be handed a velocity for them.
            video_part, sound_part = streams.split(latents)
            video_part[:, :, :head_t] = carry.video.to(dev)
            latents = streams.join(video_part, sound_part)
        # A keyframe is a frame of the clip itself: the first opens it, the last
        # closes it, and a lone one is the opening frame — except beside a carry,
        # where the head owns the opening and the only keyframe the spec lets
        # through is the closer of a `last` link.
        slots = [params.frames - 1] if carry is not None else [0, params.frames - 1]
        pinned = [Keyframe(index) for index in slots[:len(keyframes)]]
        # Each stream is read off its own cursor, in its own segment order: the trunk's
        # rows go pinned conditions first and the ones ahead of the timeline after them.
        ahead: List[Reference] = []
        video_rows = [*keyframes]
        sound_rows: List[torch.Tensor] = []
        ahead_video: List[torch.Tensor] = []
        ahead_sound: List[torch.Tensor] = []
        for one in conditions:
            if one.video is None and one.audio is None:
                raise ValueError("a condition with nothing in it conditions nothing")
            frame = (None if one.frame is None
                     else one.frame if one.frame >= 0 else params.frames + one.frame)
            sound = (self._guide_sound(one.audio, frame, params.frames, streams.audio[2])
                     if one.audio is not None else None)
            audio_t = 0 if sound is None else sound.shape[3]
            latent_t, latent_h, latent_w = (one.video.shape[2:] if one.video is not None
                                            else (0, 0, 0))
            if one.frame is None:
                ahead.append(Reference(kind=("audio" if one.video is None
                                             else "image" if latent_t == 1 else "video"),
                                       latent_t=latent_t, latent_h=latent_h,
                                       latent_w=latent_w, audio_t=audio_t))
                if one.video is not None:
                    ahead_video.append(one.video)
                if sound is not None:
                    ahead_sound.append(sound)
                continue
            # The condition's own length in pixel frames, by the decode plan the clip
            # follows: an anchor near the end must leave room for all of them.
            length = pixel_frames(latent_t)
            if not 0 <= frame < params.frames or frame + length > params.frames:
                raise ValueError(
                    f"a {length}-frame condition anchored at frame {one.frame} does not fit "
                    f"a {params.frames}-frame clip")
            pinned.append(Keyframe(frame=frame, latent_t=latent_t, audio_t=audio_t))
            if one.video is not None:
                video_rows.append(one.video)
            if sound is not None:
                sound_rows.append(sound)
        self._streams_ = streams
        self._shift = float(self.ladder_shift(params))
        self._seed = params.seed
        self._conditions = conditions
        self._carry_shape = carry_shape
        self._keyframes = [one.to(dev, self.dtype) for one in [*video_rows, *ahead_video]]
        sounds = [*sound_rows, *ahead_sound]
        if carry is not None and carry.audio is not None:
            sounds.append(carry.audio)
        self._condition_audio = [one.to(dev, self.dtype) for one in sounds]
        # A coarse-to-fine move rebuilds from these originals, never from a
        # previous resample.
        self._c2s_refs = self._keyframes
        self._c2s_pinned_videos = len(video_rows)
        self._c2s_layout_args = (pinned, ahead, cond.cond.shape[1],
                                 None if cond.null is None else cond.null.shape[1])
        self._c2s_full_grid = tuple(streams.video[1:])
        self._layout = Layout.av(cond.cond.shape[1], *streams.video[1:],
                                 audio_t=streams.audio[2], keyframes=pinned, refs=ahead,
                                 carry=carry_shape)
        self._null_layout = (
            None if cond.null is None
            else Layout.av(cond.null.shape[1], *streams.video[1:],
                           audio_t=streams.audio[2], keyframes=pinned, refs=ahead,
                           carry=carry_shape)
        )
        self.dit.pe_embedder.clear()
        self.dit.prepare_rope(self._layout, self.dtype)
        if self._null_layout is not None:
            self.dit.prepare_rope(self._null_layout, self.dtype, name="uncond")
        return latents

    def renoise(self, latents: torch.Tensor, sigma: float, generator,
                params) -> torch.Tensor:
        """The picture rows only: re-noising the sound's would hand the trunk audio it is
        not being told to rebuild, and the recipe keeps pass one's exactly. The pack's split
        is a count, so it comes from ``params`` — the canvas this latent was just grown to —
        and not from the run state, which still holds pass one's.
        """
        streams = self._streams(params)
        video, audio = streams.split(latents)
        noised = (sigma * torch.randn_like(video, generator=generator)
                  + (1.0 - sigma) * video)
        return streams.join(noised, audio)

    def enter_refine(self, latents: torch.Tensor, cond, params,
                     frames: Sequence[torch.Tensor] = ()) -> torch.Tensor:
        """Re-pack at the canvas the cleaning walks: the trunk reads its geometry from run
        state, so the layout and the rope tables are rebuilt rather than stretched.

        A keyframe is a frame *of the clip*, so it is encoded again at the new canvas from
        the pixels the request pinned. A reference is looked at whatever its size, so it
        rides through on its own grid.
        """
        if getattr(self, "_carry_shape", None) is not None:
            raise ValueError(
                "a continuation carries the parent's exact latents; the cleaning"
                " pass resamples what it cleans")
        super().enter_refine(latents, cond, params, frames)
        keyframes = [self._encode_pinned(one, params) for one in frames]
        return self.prepare_latent(latents, cond, params, ref=keyframes or None,
                                   ref_method="index_timestep_zero",
                                   conditions=self._conditions)

    def _encode_pinned(self, pixels: torch.Tensor, params) -> torch.Tensor:
        """One pinned frame resampled in pixels, then encoded at the pass's canvas."""
        grown = F.interpolate(pixels[None].to(self.device),
                              size=(params.height, params.width),
                              mode="bilinear", align_corners=False)
        with torch.no_grad():
            return self.vae.encode_pixels_to_latents(grown[:, :, None])

    def begin_sampling(self, schedule: List[Step]) -> None:
        """This run's sigmas, which a PDD head bank averages over."""
        super().begin_sampling(schedule)
        self._sample_sigmas = torch.tensor(self._run_sigmas, dtype=torch.float32)

    def schedule(self, params: VideoSamplingParams) -> list[Step]:
        """The video stream's shifted ladder; the audio rides it, re-shifted per step."""
        ladder = h3_sampling.get_sigmas(params.steps,
                                         shift=self.ladder_shift(params))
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
        """One packed forward over both streams. ``t`` is the video sigma; the audio's is
        where its own schedule puts the same progress. The answer comes back in the carried
        variable, which is the one the solver steps.
        """
        sigma = float(t)
        velocity = self._velocity(latents, sigma, cond.cond, self._layout,
                                  getattr(cond, "tags", None))
        if guidance_scale > 1.0 and cond.null is not None:
            neg = self._velocity(latents, sigma, cond.null, self._null_layout,
                                 getattr(cond, "null_tags", None), rope="uncond")
            return neg + guidance_scale * (velocity - neg)
        return velocity

    def _velocity(self, latents, sigma, context, layout, tags, rope="cond"):
        streams = self._streams_
        if streams is None:
            raise RuntimeError("H3 video denoise_step outside a prepared run")
        video, carried = streams.split(latents)
        # A cleaning holds the sound still: the trunk is told it is already clean and the
        # answer for those rows is dropped, so nothing has to be restored afterwards.
        refining = self._refining is not None
        own = h3_sampling.carry(carried, 0.0 if refining else sigma, shift=self._shift)
        device = torch.device(self.device)
        video_velocity, audio_velocity = self.dit(
            video.to(device, self.dtype), own.to(device, self.dtype),
            sigma, 0.0 if refining else h3_sampling.audio_sigma(sigma, shift=self._shift),
            context, layout, self._keyframes, audio_conditions=self._condition_audio,
            tags=tags, seed=self._seed,
            sample_sigmas=self._sample_sigmas, rope=rope,
            dense=self._c2s_coarse,
        )
        carry_shape = getattr(self, "_carry_shape", None)
        if carry_shape is not None and carry_shape.latent_t:
            # The trunk answered for the denoised frames only; the locked head
            # travels the solver's steps on a velocity of exactly nothing.
            video_velocity = torch.cat(
                [video_velocity.new_zeros((*video_velocity.shape[:2],
                                           carry_shape.latent_t,
                                           *video_velocity.shape[3:])),
                 video_velocity], dim=2)
        if refining:
            return streams.join(video_velocity.float(), torch.zeros_like(carried))
        # The audio's velocity comes back in its own variable; the pack carries a scaled
        # version of it, and the carry's own slope belongs to the answer.
        return streams.join(video_velocity.float(),
                            h3_sampling.audio_velocity(audio_velocity, own, sigma=sigma,
                                                       shift=self._shift).float())

    def finalize_latent(self, latents: torch.Tensor, params: SamplingParams) -> torch.Tensor:
        self.dit.pe_embedder.clear()
        return latents

    def chain_streams(self, latents: torch.Tensor):
        """Picture and sound as the pack left them: the next link cuts its own
        windows out of both, and neither has met a codec. The sound un-carries
        first — the hand-off's audio is the stream's own latents, the domain a
        reference sound arrives in, while the pack's slice is ``S`` of those."""
        video, carried = self._streams_.split(latents)
        return video, h3_sampling.carry(carried, 0.0, shift=self._shift)

    # ------------------------------------------------------------ coarse phase
    def c2s_support(self) -> Optional[C2SSupport]:
        # ``getattr`` because the suite reads this support off the class with no
        # run standing; the carry flag is run state.
        if getattr(self, "_carrying", False):
            # A carried head is a promise of exact latents and the coarse move
            # resamples the canvas; a chain run earns its keep from the join.
            return None
        # Fitted on a 100-clip corpus with scripts/c2s_fit_spectrum.py
        # --model h3_video. The frame axis is locked: the temporal spectrum is
        # near-white and the sound has no coarse form. Pinned keyframes ride
        # the canvas, disjoint conditions stay native, and sparse attention
        # stands down on coarse grids.
        return C2SSupport(Spectrum(A_sp=123.43, beta_sp=1.969), name="h3_video",
                          spatial_align=PATCH_SIZE[1])

    def c2s_view(self, params: VideoSamplingParams) -> C2SView:
        """The video slice of the pack is the canvas; the sound waits aside.

        Only the picture has a coarse form.
        """
        streams = self._streams(params)
        held: List[torch.Tensor] = []

        def to_canvas(x: torch.Tensor, grid: tuple[int, ...]) -> torch.Tensor:
            # ``grid`` is the grid ``x`` stands on, which the coarse phase
            # makes smaller than the run's own; the sound's rows never change.
            video, audio = _Streams(video=(*streams.video[:1], *grid),
                                    audio=streams.audio).split(x)
            held[:] = [audio]
            return video

        def to_frame(canvas: torch.Tensor) -> torch.Tensor:
            return streams.join(canvas, held[0])

        return C2SView(tuple(streams.video[1:]), to_canvas, to_frame)

    def on_c2s_grid(self, grid: tuple[int, ...], x: torch.Tensor) -> None:
        """Rebuild the packing, rope tables and pinned frames for ``grid``.

        Pinned keyframes are clip frames and shrink with the canvas; the
        disjoint conditions never shared its axes and stay native.
        """
        t, h, w = grid
        self._c2s_coarse = (t, h, w) != self._c2s_full_grid
        pinned, ahead, cond_len, null_len = self._c2s_layout_args
        moved = grid_refs(self._c2s_refs[:self._c2s_pinned_videos],
                          self._c2s_full_grid[1:], (h, w), align=PATCH_SIZE[1])
        self._keyframes = [*moved, *self._c2s_refs[self._c2s_pinned_videos:]]
        self._streams_ = _Streams(video=(*self._streams_.video[:1], t, h, w),
                                  audio=self._streams_.audio)
        audio_t = self._streams_.audio[2]
        self._layout = Layout.av(cond_len, t, h, w, audio_t=audio_t,
                                 keyframes=pinned, refs=ahead)
        self._null_layout = (
            None if null_len is None
            else Layout.av(null_len, t, h, w, audio_t=audio_t,
                           keyframes=pinned, refs=ahead))
        self.dit.pe_embedder.clear()
        self.dit.prepare_rope(self._layout, self.dtype)
        if self._null_layout is not None:
            self.dit.prepare_rope(self._null_layout, self.dtype, name="uncond")

    # ------------------------------------------------------------ codec
    def decoded_pixels(self, spec: ResolvedVideo) -> int:
        """One clip walk's worth of pixels, which is not one frame's.

        The decoder re-reads each clip's overlap and composites the whole clip before it
        hands a frame back, so the canvas is live times that clip's frames however finely
        it is tiled in space.
        """
        plan = TemporalPlan.of(1)
        return spec.width * spec.height * (plan.chunk_tokens
                                           + plan.overlap_tokens) * plan.ratio_t

    def audio_components(self) -> tuple:
        return ("audio_vae",)

    def decode_audio(self, latents: torch.Tensor,
                     params: VideoSamplingParams) -> Optional[Waveform]:
        """The pack's audio slice, un-carried, then through the vocoder.

        The carry ends at ``S``, the ratio of the two shifts, so what reaches the vocoder is
        ``S`` times the latent it was trained on.
        """
        _, carried = self._streams(params).split(latents)
        own = h3_sampling.carry(carried, 0.0, shift=self.ladder_shift(params))
        pcm = self.audio_vae.decode_to_pcm(own.to(self.device))
        return Waveform(pcm[0].float(), self.audio_vae.sample_rate)

    def decode_frames(self, latents: torch.Tensor,
                      params: VideoSamplingParams) -> Iterator[torch.Tensor]:
        """The pack's video slice, decoded a clip at a time and yielded a frame at a time,
        already clamped to the range the pipeline works in.
        """
        video, _ = self._streams(params).split(latents)
        for run in self.vae.decode_to_pixel_frames(video.to(self.device)):
            for index in range(run.shape[2]):
                yield run[0, :, index].float()

    # ------------------------------------------------------------ teardown
    def _reset_run(self) -> None:
        self._streams_ = None
        self._shift = float(self.DEFAULT_PREFS["flow_shift"])
        self._seed = 0
        self._conditions: Sequence[Condition] = ()
        self._keyframes: List[torch.Tensor] = []
        self._condition_audio: List[torch.Tensor] = []
        self._carry_shape: Optional[CarryShape] = None
        self._carrying = False
        self._c2s_refs: List[torch.Tensor] = []
        self._c2s_pinned_videos = 0
        self._c2s_coarse = False
        self._c2s_layout_args: tuple = ((), (), 0, None)
        self._c2s_full_grid: tuple[int, int, int] = (0, 0, 0)
        self._layout: Optional[Layout] = None
        self._null_layout: Optional[Layout] = None
        self._sample_sigmas = None

    def clear_video_state(self) -> None:
        self._reset_run()

    def _clear_weights(self) -> None:
        self.dit = self.vae = self.audio_vae = self.text_encoder = None
        self.upscaler = None


def presented(images, guides) -> List[GuideMedia]:
    """What the conditioner is shown, in the order the release presents it.

    Pictures first -- a clip's own frames, then a picture reference -- then each reference
    clip with its soundtrack's label ahead of it, then a standalone sound.
    """
    items = [GuideMedia("picture", (_vision(image),)) for image in _as_list(images)]
    guides = list(guides)
    items += [GuideMedia("picture", (_vision(media.frames[0]),))
              for media in guides if len(media.frames) == 1]
    for media in guides:
        if len(media.frames) <= 1:
            continue
        if media.pcm is not None:
            items.append(GuideMedia("sound"))
        items.append(clip_vision(media))
    items += [GuideMedia("sound") for media in guides
              if not media.frames and media.pcm is not None]
    return items


def clip_vision(media) -> GuideMedia:
    """A reference clip at two frames a second, each tagged with the frame it came from.

    A file that states no rate is read at the sampling rate, which is the assumption the
    sampling itself was made under.
    """
    rate = media.fps or VISION_FRAMES_PER_SECOND
    shown = max(1, int(len(media.frames) * VISION_FRAMES_PER_SECOND / rate))
    indices = tuple(round(index * rate / VISION_FRAMES_PER_SECOND)
                    for index in range(shown))
    return GuideMedia("clip",
                      tuple(_vision(media.frames[min(index, len(media.frames) - 1)])
                            for index in indices),
                      indices, rate, len(media.frames))


def _vision(image):
    """The copy the vision tower is worth showing it: 32 pixels per token is coarser than
    the DiT's own, so a bigger picture buys detail the conditioning cannot carry."""
    return resize_to_short_edge(image, VISION_SHORT_EDGE, align=CANVAS_MULTIPLE)


def guide_clip(frames: int) -> int:
    """How many leading frames of a reference become one clip latent; 1 for a picture.

    The codec runs the shortest clip it trained on and whole clips more, so a guide is
    cropped down onto that ladder and never padded up to it: a clip that repeats its own
    last frame to reach a length is saying something the file did not. Fewer frames than
    the shortest clip is a picture, which is what a single frame is.
    """
    if frames < 2:
        return 1
    length = snap_frames(frames, upward=False)
    if length > frames:
        length -= CLIP_LENGTH
    return max(length, 1)


def _as_list(value) -> list:
    """``None`` / one item / a sequence of them -> a list."""
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


__all__ = ["H3VideoConditioning", "H3VideoModel"]

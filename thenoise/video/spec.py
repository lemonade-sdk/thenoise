"""The video request contract, independent of FastAPI and model libraries."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from thenoise.upscale import UpscalePlan
from thenoise.video.chain import ChainState
from thenoise.utils.lora_roles import LoraSpecs, lora_specs_by_role

#: What a request can be checked against before any model exists. A value it leaves unset
#: arrives from the model instead and is checked after the merge, in `resolve`.
from thenoise.utils.spec import (Picture, Positive, PositiveFinite, Seed,
                                check_flow_shift, prefer, resolve_ladder,
                                resolve_seed)


def frame_grid(wanted: float, *, compression: int, upward: bool) -> int:
    """The frame count a causal video codec can pack, nearest to the one that was asked for.

    A codec packs ``(F-1)/compression`` temporal cells around a first frame, so only
    ``compression*n+1`` frames exist at all. Explicit frame counts never shrink; a
    duration takes the nearest valid count, ties away from zero.
    """
    if not math.isfinite(wanted) or wanted <= 0:
        raise ValueError("video duration / frame count must be positive and finite")
    cells = (wanted - 1) / compression
    return compression * max(1, math.ceil(cells) if upward else math.floor(cells + 0.5)) + 1


def mode_of(image: bytes | None, end_image: bytes | None,
            references: tuple[Guide, ...] = (), carrying: bool = False) -> str:
    """``carry``, ``t2v``, ``i2v``, ``flf2v`` or ``ref2v``, from the conditions a request
    carries.

    A continuation carries its first frames as another clip's latent, which outranks
    every byte a request could also carry — it is a mode of its own precisely because
    the frames arrive through no image at all. References outrank keyframes: a clip
    given something to look like is a reference run whether or not it also names its
    first frame. Which architectures have anywhere to put one is the ``ref2v``
    capability, so this answers from what arrived rather than from a mode a caller also
    has to set and keep in agreement.
    """
    if carrying:
        return "carry"
    if references:
        return "ref2v"
    if image is None:
        return "t2v"
    return "flf2v" if end_image is not None else "i2v"


@dataclass(frozen=True)
class Guide:
    """One condition the clip is asked to resemble.

    ``media`` is a file's bytes and nothing else: whether it is a picture, a clip or a
    sound is asked of the bytes, because a client chooses the name and often chooses a
    wrong one.

    ``frame``, negative counted from the end, anchors it there; without one it is a
    resemblance and no frame of the clip.
    """

    media: bytes
    frame: int | None = None


@dataclass(frozen=True)
class ResolvedVideo:
    prompt: str
    negative_prompt: str
    #: What the DiT samples (D1): the request's own size, rounded onto the codec's grid.
    width: int
    height: int
    frame_count: int
    fps: int
    steps: int
    #: The ladder the spans walk, terminal 0 included, or None for the model's own.
    sigmas: tuple[float, ...] | None
    guidance_scale: float
    #: None = the model walks a ladder no single shift describes.
    flow_shift: float | None
    seed: int
    output_format: str
    image: bytes | None
    #: The clip's last frame, which only a concatenating reference has anywhere to put.
    end_image: bytes | None
    sampler: str
    #: LoRA specs by role, so a model with two LoRA-able components can be asked for a
    #: different set on each; every model has at least the default role to answer for.
    lora_specs: dict[str, list[str]]
    explicit_frames: bool = False
    #: What the clip is asked to look like, as opposed to the frame it starts or ends on.
    references: tuple[Guide, ...] = ()
    #: The hand-off this clip continues from, parsed and checked at resolve — ``None``
    #: is a clip that starts from noise, an image, or references like any other.
    carry: Optional["ChainState"] = None
    #: The request arrived with a hand-off; true from resolve on, whether or not the
    #: state has been read yet. A continuation is this mode before its bytes are parsed.
    carrying: bool = False
    #: The head the carry locks, in latent frames; a clip of its own answers 0.
    carry_head: int = 0
    #: The carried sound window in audio latents, ending at the join; 0 is no
    #: carried sound, which is every model that has none.
    carry_sound_t: int = 0
    #: Digest of the hand-off's bytes, so two parents are two runs.
    carry_digest: Optional[str] = None
    #: The clip's role in a chain: ``single``, ``first``, ``mid``, ``last``.
    #: ``first`` and ``mid`` leave a hand-off behind and cut the model's
    #: tail-drop from the delivered file; ``last`` continues a parent and ends
    #: the line.
    chain_role: str = "single"
    #: What this run permits, as the model answered; empty computes everything exactly.
    optimizations: Tuple[str, ...] = ()
    #: The passes between the sampled canvas and the file. ``None`` is a spec nobody
    #: resolved, which delivers exactly what it sampled.
    plan: Optional[UpscalePlan] = None

    @property
    def mode(self) -> str:
        return ("carry" if self.carrying or self.carry is not None
                else mode_of(self.image, self.end_image, self.references))

    @property
    def delivered(self) -> tuple[int, int]:
        """The canvas the file holds, which is the container's business and never the
        sampler's: the mux, the decode headroom and the echo read this, the spans read
        :attr:`width` and :attr:`height`.
        """
        return (self.width, self.height) if self.plan is None else self.plan.delivered

    def public(self) -> dict:
        delivered = self.delivered
        return {
            "mode": self.mode, "width": self.width, "height": self.height,
            "delivered_width": delivered[0], "delivered_height": delivered[1],
            "frame_count": self.frame_count, "fps": self.fps,
            "duration": self.frame_count / self.fps, "steps": self.steps,
            "sigmas": list(self.sigmas) if self.sigmas else None,
            "guidance_scale": self.guidance_scale,
            "flow_shift": self.flow_shift,
            "seed": self.seed,
            "output_format": self.output_format,
            "sampler": self.sampler, "optimizations": list(self.optimizations),
            "lora_specs": self.lora_specs,
            "upscale": self.plan.describe() if self.plan is not None else None,
            "carry_head_latents": self.carry_head or None,
            "carry_sound_latents": self.carry_sound_t or None,
            "chain": self.chain_role,
        }


#: The containers the muxer writes.
OUTPUT_FORMATS = ("mp4", "webm", "mkv")
DEFAULT_OUTPUT_FORMAT = "mp4"


class Continuation(BaseModel):
    """One clip's place in a chain, as a single thing.

    ``from`` is the parent's hand-off; ``role`` is where this clip sits. The role
    names itself from what arrived: a hand-off continues as ``mid``, an ask with
    nothing to continue starts as ``first``. Only a chain that ends names ``last``
    explicitly, and only a link with a parent carries windows of it.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    #: The hand-off of the clip continued, as its bytes were delivered.
    from_: Optional[bytes] = Field(default=None, alias="from")
    role: Literal["first", "mid", "last"] | None = None
    #: Pixel frames of the parent to carry as the head, snapped up to whole latent
    #: frames by the model's carry plan; unset takes the plan's default.
    frames: Positive | None = None
    #: Pixel frames of the parent's sound to carry, snapped up to whole audio
    #: latents; the window ends at the join. Needs a model that pairs sound with
    #: picture, and unset takes the plan's default window.
    sound: Positive | None = None

    @model_validator(mode="after")
    def _role_names_itself(self):
        role = self.role or ("mid" if self.from_ is not None else "first")
        if self.from_ is None and role in ("mid", "last"):
            raise ValueError(
                f"role={role!r} continues a clip that was never given: from"
                " names the hand-off")
        if self.from_ is not None and role == "first":
            raise ValueError(
                "first starts a chain and continues nothing: from belongs to"
                " mid (the chain goes on) or last (it ends here)")
        if (self.frames is not None or self.sound is not None) \
                and self.from_ is None:
            raise ValueError("frames and sound cut windows of a parent: this"
                             " continuation continues nothing")
        self.role = role
        return self


class VideoSpec(BaseModel):
    """What a video request asks for, before any model has been consulted.

    A field left as ``None`` was left unset and takes the selected model's preference.
    """

    prompt: str = ""
    negative_prompt: str | None = None
    width: Positive | None = None
    height: Positive | None = None
    frames: Positive | None = None
    duration: PositiveFinite | None = None
    fps: Positive | None = None
    steps: Positive | None = None
    #: A ladder to walk instead of the model's own, decreasing towards 0.0 (implied). It
    #: settles the step count too, and is refused beside ``flow_shift``: ``resolve_ladder``.
    sigmas: list[float] | None = None
    guidance_scale: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    #: The model's latent pass: unset takes the declaration's default, and a refine knob
    #: without it asks for the pass.
    upscale: bool | None = None
    refine_steps: Annotated[int, Field(ge=0)] | None = None
    refine_denoise: Annotated[float, Field(ge=0, le=1)] | None = None
    #: The cleaning's tail written out; refused beside the two knobs above.
    refine_sigmas: list[float] | None = None
    flow_shift: PositiveFinite | None = None
    seed: Seed = None
    output_format: Literal["mp4", "webm", "mkv"] | None = None
    image: Picture | None = None
    end_image: Picture | None = None
    references: list[Guide] = []
    #: Where this clip sits in a chain, and what it continues from: unset, the
    #: clip stands alone. See Continuation.
    continuation: Continuation | None = None
    #: Names to permit; null takes the model's own defaults.
    optimizations: list[str] | None = None
    sampler: Annotated[str, Field(min_length=1)] | None = None
    lora_specs: LoraSpecs = None

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be empty")
        return value

    @model_validator(mode="after")
    def _continuation_agrees_with_the_picture(self):
        cont = self.continuation
        if cont is not None and cont.from_ is not None:
            if self.image is not None:
                raise ValueError(
                    "continuation carries the clip's first frames as another"
                    " clip's latents: it takes no opening image")
            if self.end_image is not None and cont.role != "last":
                raise ValueError(
                    "end_image closes a clip, and every link that hands the chain"
                    " on trims its last frame cycle: the closing picture belongs"
                    " to a continuation whose role is last")
            # References ride along: they pack ahead of the clip's timeline and
            # meet the head nowhere. Anchored ones need the head's size to say
            # where they may not land, which is resolve's question.
        return self

    @property
    def carrying(self) -> bool:
        return (self.continuation is not None
                and self.continuation.from_ is not None)

    @property
    def chain_role(self) -> str:
        return self.continuation.role if self.continuation else "single"

    @property
    def mode(self) -> str:
        return mode_of(self.image, self.end_image, tuple(self.references),
                       carrying=self.carrying)

    def resolve(self, defaults: Mapping[str, Any]) -> ResolvedVideo:
        """Fill what the request left unset, then merge into one set of numbers.

        Anything here can have come from a checkpoint marker rather than from the
        request, so it is checked rather than trusted.
        """
        pref = prefer(self, defaults)

        negative_prompt = pref("negative_prompt")
        if (self.end_image is not None and self.image is None
                and not self.carrying):
            raise ValueError("end_image needs image: a clip cannot end before it"
                             " starts")
        width, height = pref("width"), pref("height")
        fps = pref("fps")
        guidance_scale = pref("guidance_scale")
        sampler = pref("sampler")
        output_format = self.output_format or DEFAULT_OUTPUT_FORMAT
        # The ladder, and the step count that follows it: ``resolve_ladder``.
        sigmas, steps = resolve_ladder(self, pref, rivals=("flow_shift",))
        if min(width, height, fps, steps) <= 0:
            raise ValueError("width, height, fps and steps must be positive")
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError("guidance_scale must be finite and nonnegative")
        flow_shift = check_flow_shift(pref("flow_shift"))
        if not sampler:
            raise ValueError("sampler must not be empty")
        if output_format not in OUTPUT_FORMATS:
            raise ValueError(
                f"output_format must be one of {', '.join(OUTPUT_FORMATS)}")
        frames = (self.frames if self.frames is not None else
                  max(1, math.floor(self.duration * fps + 0.5))
                  if self.duration is not None else defaults["frames"])
        if frames < 1:
            raise ValueError("frame count must be positive")
        seed = resolve_seed(self.seed)
        return ResolvedVideo(
            prompt=self.prompt, negative_prompt=negative_prompt,
            width=width, height=height, frame_count=frames, fps=fps,
            steps=steps, sigmas=sigmas,
            guidance_scale=guidance_scale, flow_shift=flow_shift,
            seed=seed,
            output_format=output_format, image=self.image, end_image=self.end_image,
            sampler=sampler, lora_specs=lora_specs_by_role(self.lora_specs),
            explicit_frames=self.frames is not None,
            references=tuple(self.references),
            carrying=self.carrying,
            chain_role=self.chain_role,
            optimizations=tuple(pref("optimizations")),
        )

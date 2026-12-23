"""The chain hand-off: what one clip leaves for the clip that continues it.

A continuation conditions on two things its parent leaves it: the chain's
*anchor* — the frame the whole chain started from, through the VAE once, and
the identity every link is pulled back to — and the parent's tail latents as
the sampler left them, the motion the next clip goes on from. The hand-off
file is those latents plus the facts the next link must agree with: the canvas
and tempo of the clip it came from, the model that made it, the prompt that
made it. The route that reads them is each model's own
(:meth:`VideoModel.carry_plan`); everything here is the model-agnostic half.

The audio slot is designed in and no model fills it yet: a container proven only
on silent models is a format change waiting to happen.
"""
from __future__ import annotations

import json
import math
import struct
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import load as load_tensors, save

CHAIN_VERSION = 2

LATENT_KEY = "latents"
ANCHOR_KEY = "anchor"
AUDIO_KEY = "audio"
META_SECTION = "chain"

#: The hand-off rides beside the clip it describes, under this suffix on the
#: clip's stem — the one address both the writer and the queue's pruning agree on.
CHAIN_SUFFIX = ".chain.safetensors"


def chain_path(render_output: Path) -> Path:
    """Where a render's hand-off belongs, given where the render went."""
    return render_output.with_name(render_output.stem + CHAIN_SUFFIX)


@dataclass(frozen=True)
class ChainState:
    """One clip's sampled latents, and what the next link must agree with.

    The canvas is the one the DiT *sampled*, not the one the file delivered: a
    continuation continues the generation, and a latent cannot be resized.
    """

    #: ``[1, C, T, H, W]``, the canonical latent as the run left it.
    latents: torch.Tensor
    #: ``[1, C, 1, H, W]``: the anchor frame of this clip's conditioning — for the
    #: first link, the user's picture through the VAE; for every link after,
    #: untouched since. The route reads it as given; the tail latents are never
    #: re-encoded, so the anchor is the only lossy door and it is walked once.
    anchor: Optional[torch.Tensor] = None
    #: The paired sound latent, when the model has one.
    audio: Optional[torch.Tensor] = None
    model: str = ""
    #: The variant name the model recorded, for provenance; two variants share a
    #: model name and the route check, not this, keeps them apart.
    variant: Optional[str] = None
    width: int = 0
    height: int = 0
    #: Pixel frames of the sampled canvas.
    frames: int = 0
    fps: int = 0
    seed: int = 0
    prompt: str = ""
    #: The role the clip was asked to play: ``single``, ``first``, ``mid``,
    #: ``last``. Provenance; the grammar that refuses mismatched requests is the
    #: spec's.
    role: str = ""
    #: The model's tail-drop when this link was written. Recorded rather than
    #: re-derived: a child slices its parent's tail by this number, not by a
    #: plan that may have changed under a model update mid-chain.
    tail_drop: int = 0


def dump_chain(state: ChainState) -> bytes:
    tensors = {LATENT_KEY: state.latents.to(torch.float32).contiguous()}
    if state.anchor is not None:
        tensors[ANCHOR_KEY] = state.anchor.to(torch.float32).contiguous()
    if state.audio is not None:
        tensors[AUDIO_KEY] = state.audio.contiguous()
    meta = {
        "v": str(CHAIN_VERSION),
        "model": state.model,
        "variant": "" if state.variant is None else state.variant,
        "width": str(state.width), "height": str(state.height),
        "frames": str(state.frames), "fps": str(state.fps),
        "seed": str(state.seed), "prompt": state.prompt,
        "role": state.role, "tail_drop": str(state.tail_drop),
    }
    return save(tensors, metadata={META_SECTION: json.dumps(meta)})


def load_chain(data: bytes) -> ChainState:
    """Read a hand-off back, refusing anything this build does not understand."""
    try:
        # The header is a little-endian length and its JSON, read directly:
        # this build's safetensors hands back bytes-tensors but not their metadata.
        (length,) = struct.unpack("<Q", data[:8])
        raw = (json.loads(data[8:8 + length]).get("__metadata__") or {}).get(META_SECTION)
    except Exception as error:
        raise ValueError(f"not a chain state file: {error}") from error
    if not raw:
        raise ValueError("chain state file carries no chain metadata")
    meta = json.loads(raw)
    if meta.get("v") != str(CHAIN_VERSION):
        raise ValueError(f"chain state version {meta.get('v')!r}; "
                         f"this build reads version {CHAIN_VERSION}")
    tensors = load_tensors(data)
    if LATENT_KEY not in tensors:
        raise ValueError("chain state file holds no clip latent")
    latents = tensors[LATENT_KEY]
    if latents.ndim != 5:
        raise ValueError(f"chain state latent is {latents.ndim}-dimensional, "
                         "expected a clip latent of [1, C, T, H, W]")
    return ChainState(
        latents=latents.float(),
        anchor=tensors.get(ANCHOR_KEY),
        audio=tensors.get(AUDIO_KEY),
        model=str(meta.get("model", "")),
        variant=meta.get("variant") or None,
        width=int(meta.get("width", 0)), height=int(meta.get("height", 0)),
        frames=int(meta.get("frames", 0)), fps=int(meta.get("fps", 0)),
        seed=int(meta.get("seed", 0)), prompt=str(meta.get("prompt", "")),
        role=str(meta.get("role", "")), tail_drop=int(meta.get("tail_drop", 0)),
    )


@dataclass(frozen=True)
class CarryPlan:
    """What a carried head means on one model's codec, in its own units.

    ``temporal`` is the causal codec's stride: latent frame 0 covers one pixel
    frame and every frame after it covers ``temporal``. A head of ``n`` latent
    frames therefore decodes to ``temporal * (n - 1) + 1`` pixel frames, and a
    requested window snaps up to a whole number of latent frames — carrying more
    context than asked for is safe, carrying a torn frame is not.
    """

    temporal: int
    #: The head to carry when the request did not say: unvalidated until a chain
    #: of this model has been watched, and every model watches its own.
    default_head: int
    #: Pixel frames cut from the tail of a delivered clip that hands the chain on
    #: (its ``first`` and ``mid`` links): models wind motion down as a clip ends,
    #: and the next link continues from before that. Zero until a chain of this
    #: model has been watched — the number is the model's, never the wire's.
    tail_drop: int = 0
    #: Audio latents per pixel frame of a carried sound window, for a model that
    #: pairs sound with picture; zero means this model has no sound to carry.
    sound_rescale: float = 0.0
    #: Audio latents to carry when the request did not say, the window ending at
    #: the join. Zero is no sound, which is every model that has none.
    default_sound_t: int = 0

    def head_pixels(self, head_t: int) -> int:
        return self.temporal * (max(1, head_t) - 1) + 1

    def latents_for(self, pixels: int) -> int:
        if pixels < 1:
            raise ValueError("a carried window must cover at least one frame")
        return (pixels - 2 + self.temporal) // self.temporal + 1

    def clip_latent_frames(self, frames: int) -> int:
        """How many latent frames a clip of ``frames`` pixel frames occupies."""
        return (frames - 1) // self.temporal + 1

    def sound_latents_for(self, pixels: int) -> int:
        """Whole audio latents covering a requested sound window, snapped up: a
        window that ends between the steps the model is filling is no window.
        A model with no sound refuses to size one.
        """
        if self.sound_rescale <= 0:
            raise ValueError("this model carries no sound: carry_sound describes"
                             " nothing")
        if pixels < 1:
            raise ValueError("a carried sound window must cover at least one frame")
        return math.ceil(pixels * self.sound_rescale)


@dataclass(frozen=True)
class CycleCarryPlan(CarryPlan):
    """What a carried head means on a codec whose latent frames decode unevenly on
    a repeating schedule — the frame schedule of H3's five-frame, seventeen-pixel
    decode plan — rather than opening once and running a uniform stride.

    The window rungs are the schedule's running sums; windows snap up to a rung
    exactly as they do on the uniform plan. ``temporal`` carries no meaning here
    beyond the stride within the cycle: the schedule answers for the rest.
    """

    #: Pixel frames each latent frame decodes, repeating: latent frame ``k``
    #: covers ``schedule[k % len(schedule)]``. Required, because a default would
    #: be one codec's numbers living in the generic container.
    schedule: Sequence[int] = ()

    def __post_init__(self):
        if len(self.schedule) < 2 or min(self.schedule) < 1:
            raise ValueError("a cycled carry plan needs the codec's frame"
                             " schedule: the pixel frames each latent frame"
                             " decodes, repeating")

    def pixel_frames(self, latent_t: int) -> int:
        whole, rest = divmod(latent_t, len(self.schedule))
        return whole * sum(self.schedule) + sum(self.schedule[:rest])

    def head_pixels(self, head_t: int) -> int:
        return self.pixel_frames(max(1, head_t))

    def latents_for(self, pixels: int) -> int:
        if pixels < 1:
            raise ValueError("a carried window must cover at least one frame")
        cycle = sum(self.schedule)
        whole, rem = divmod(pixels - 1, cycle)
        rung = [0]
        for span in self.schedule:
            rung.append(rung[-1] + span)
        return whole * len(self.schedule) + bisect_left(rung, rem + 1)

    def clip_latent_frames(self, frames: int) -> int:
        return self.latents_for(frames)


__all__ = ["CHAIN_SUFFIX", "CHAIN_VERSION", "CarryPlan", "ChainState",
           "CycleCarryPlan", "chain_path", "dump_chain", "load_chain"]

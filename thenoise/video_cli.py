"""CLI video: one model, one clip — what ``generate`` is to a still image."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .one_shot import check_solver, container_of, render_one
from .utils.lora_roles import DEFAULT_LORA_ROLE
from .utils.media import read_media

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _lora_specs(args) -> dict[str, list[str]] | None:
    """LoRAs by role; a role the model has no component for is refused by the request
    check."""
    specs = {DEFAULT_LORA_ROLE: args.lora, "dit_low": args.lora_low}
    return {role: list(values) for role, values in specs.items() if values} or None


def _summary(resolved) -> str:
    summary = (f"{resolved.width}x{resolved.height}, {resolved.frame_count} frames at "
               f"{resolved.fps} FPS, {resolved.steps} {resolved.sampler} steps, "
               f"seed {resolved.seed}")
    if resolved.carry is not None:
        summary += f", continuing a clip behind a {resolved.carry_head}-latent head"
    return summary


def one_reference(value: str) -> tuple[str, Optional[int]]:
    """``PATH`` or ``PATH@FRAME``: what the clip should resemble, and where it belongs.

    Without a frame the picture is a reference the clip is asked to look like. With one --
    negative counted from the clip's end -- it is anchored at that frame instead. A
    trailing ``@`` that is not a number stays part of the path, since paths may hold one.
    """
    path, sep, tail = value.rpartition("@")
    if sep and (tail.lstrip("-").isdigit() and tail != "-"):
        return path, int(tail)
    return value, None


def run_video(args) -> None:
    """Load one model, resolve one request against it, render one clip."""
    from pydantic import ValidationError

    from .video.spec import OUTPUT_FORMATS, Continuation, Guide, VideoSpec

    # The spec refuses these pairs too, but only on its way to the model's defaults.
    if args.end_image and not args.image and not args.continue_from:
        raise SystemExit("video: --end-image needs --image"
                         ": a clip cannot end before it starts")
    if args.continue_from and args.image:
        raise SystemExit("video: --continue-from carries the clip's first frames as"
                         " another clip's latents: it takes no --image")
    if args.continue_from and args.end_image and args.chain != "last":
        raise SystemExit("video: --end-image closes a clip, and a link that hands"
                         " the chain on trims its last frame cycle: --chain last")
    continue_from = None
    if args.continue_from:
        try:
            continue_from = Path(args.continue_from).read_bytes()
        except OSError as error:
            raise SystemExit(f"video: --continue-from: {error}") from error

    check_solver(args.sampler, "video")
    try:
        spec = VideoSpec(
            prompt=args.prompt, negative_prompt=args.negative_prompt,
            width=args.width, height=args.height,
            frames=args.frames, duration=args.duration, fps=args.fps,
            steps=args.steps, sigmas=args.sigmas,
            guidance_scale=args.guidance_scale,
            upscale=args.upscale, refine_steps=args.refine_steps,
            refine_denoise=args.refine_denoise, refine_sigmas=args.refine_sigmas,
            flow_shift=args.flow_shift, sampler=args.sampler,
            seed=args.seed, optimizations=args.optimizations,
            output_format=container_of(args.out, args.output_format, OUTPUT_FORMATS),
            image=read_media(args.image, "video") if args.image else None,
            end_image=(read_media(args.end_image, "video", "--end-image")
                       if args.end_image else None),
            references=[Guide(media=read_media(path, "video", "--reference"),
                              frame=frame)
                        for path, frame in map(one_reference, args.reference)],
            continuation=(None if not (continue_from or args.carry_frames
                                       or args.carry_sound
                                       or (args.chain and args.chain != "single"))
                          else Continuation(
                              from_=continue_from,
                              role=None if args.chain in (None, "single")
                              else args.chain,
                              frames=args.carry_frames,
                              sound=args.carry_sound)),
            lora_specs=_lora_specs(args),
        )
    except ValidationError as e:
        raise SystemExit("video: " + "; ".join(err["msg"] for err in e.errors())) from e

    render_one(spec, args, medium="video", command="video", noun="clip",
               summary=_summary)

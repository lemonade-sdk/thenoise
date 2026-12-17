"""CLI generation: load one model, run one generation, save one PNG.
Thin wrappers over the same paths the HTTP API uses, seed resolved here so it is reported.
"""
from __future__ import annotations

import logging
import os
import random
import sys

from .postprocess.options import flat_options
from .utils.png import save_output

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _check_dim(name: str, value) -> None:
    """Reject a non-positive dimension; only an omitted flag means "auto"."""
    if value is not None and value < 1:
        print(f"error: {name} must be at least 1 (got {value}).", file=sys.stderr)
        sys.exit(1)


def _check_sampler(name) -> None:
    """Refuse a solver this build has none of, before a load that takes minutes.

    An unset flag is the model's to answer for.
    """
    if name is None:
        return
    from .samplers import check_sampler
    try:
        check_sampler(name)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


def _build_runtime(args, command: str):
    """Load the model and split a one-shot --pixel-upscaler into dir+name."""
    from .cli import require_model
    from .runtime import Settings, Runtime
    from .store.manager import model_of

    require_model(args, command)
    # store_dir too: the pools default to it, LoRAs among them.
    settings = Settings(device=args.device, devices=args.devices,
                        placement=args.place, lora_dir=args.lora_dir,
                        recipe_dir=tuple(args.recipe_dir), store_dir=args.store_dir)

    upscaler_dir = ""
    pixel_upscaler = None
    if args.pixel_upscaler:
        # ``or "."`` keeps a bare filename (no directory) usable: it then
        # resolves against the current working directory.
        upscaler_dir = os.path.dirname(args.pixel_upscaler) or "."
        pixel_upscaler = os.path.basename(args.pixel_upscaler)
        if pixel_upscaler.endswith(".safetensors"):
            pixel_upscaler = pixel_upscaler[: -len(".safetensors")]
        settings.upscaler_dir = upscaler_dir

    runtime = Runtime(settings)
    try:
        paths, recipe = model_of(args)
    except ValueError as problem:
        raise SystemExit(f"error: {problem}") from None
    runtime.load(paths, recipe)
    return runtime, pixel_upscaler


def run_generate(args) -> None:
    _check_dim("width", args.width)
    _check_dim("height", args.height)
    _check_sampler(args.sampler)

    from .models.config import GenerateRequest
    runtime, pixel_upscaler = _build_runtime(args, "generate")

    seed = args.seed if args.seed is not None else random.randint(0, 2**32 - 1)
    request = GenerateRequest(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        sigmas=args.sigmas,
        flow_shift=args.flow_shift,
        guidance_scale=args.guidance_scale,
        seed=seed,
        upscale=args.upscale,
        refine_steps=args.refine_steps,
        refine_denoise=args.refine_denoise,
        refine_sigmas=args.refine_sigmas,
        sampler=args.sampler,
        **flat_options(args),
        lora_specs=args.lora or None,
        pixel_upscaler=pixel_upscaler,
        kv_cache=args.kv_cache,
        ref_method=args.ref_method,
        optimizations=args.optimizations,
    )

    image = runtime.run(lambda pipeline: pipeline.generate(request))

    out_path = save_output(image, args.out, args.output_format)
    logger.info("saved %s (model=%s, seed=%s)", out_path, runtime.model_name, seed)


def run_edit(args) -> None:
    """One-shot instruction-based edit: load the model, edit one image, save a PNG."""
    _check_dim("width", args.width)
    _check_dim("height", args.height)
    _check_sampler(args.sampler)

    from .models.config import GenerateRequest
    runtime, pixel_upscaler = _build_runtime(args, "edit")

    seed = args.seed if args.seed is not None else random.randint(0, 2**32 - 1)
    request = GenerateRequest(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        sigmas=args.sigmas,
        flow_shift=args.flow_shift,
        guidance_scale=args.guidance_scale,
        seed=seed,
        upscale=args.upscale,
        refine_steps=args.refine_steps,
        refine_denoise=args.refine_denoise,
        refine_sigmas=args.refine_sigmas,
        sampler=args.sampler,
        **flat_options(args),
        lora_specs=args.lora or None,
        pixel_upscaler=pixel_upscaler,
        kv_cache=args.kv_cache,
        ref_method=args.ref_method,
        optimizations=args.optimizations,
    )

    from thenoise.utils.image_tensor import load_image

    # ``--image`` is repeatable; the first one sets the output size. Opened
    # without flattening: an alpha is the model's call.
    request.image = [load_image(p) for p in args.image]
    image = runtime.run(lambda pipeline: pipeline.edit(request))

    out_path = save_output(image, args.out, args.output_format)
    logger.info("saved %s (model=%s, seed=%s)", out_path, runtime.model_name, seed)

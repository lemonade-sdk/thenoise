"""PNG metadata helpers for the images the engine writes.

Controllers attach a :class:`PngInfo` to their result; the writers here keep it on disk.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, List, Optional

from PIL.PngImagePlugin import PngInfo, iTXt

from thenoise.postprocess.options import PostprocessOptions
from thenoise.utils.options import option_values
from thenoise.utils.paths import ensure_png_extension

if TYPE_CHECKING:  # pragma: no cover - only for annotations
    from thenoise.upscale import UpscalePlan


def _provenance(image, keyword: str, data: dict) -> PngInfo:
    """A :class:`PngInfo` of ``image``'s own text chunks plus ``data`` under ``keyword``.
    The chunk about to be written is dropped, so repeated operations replace it.
    """
    pnginfo = PngInfo()
    for key, value in getattr(image, "info", {}).items():
        if not isinstance(key, str) or key == keyword:
            continue
        if isinstance(value, str) or isinstance(value, iTXt):
            pnginfo.add_text(key, value)
    pnginfo.add_text(keyword, json.dumps(data))
    return pnginfo


def build_pnginfo(
    *,
    model: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    seed: int,
    upscale: UpscalePlan,
    sampler: str,
    postprocess: PostprocessOptions,
    lora_specs: Optional[List[str]],
    sigmas: Optional[List[float]] = None,
    flow_shift: Optional[float] = None,
    ref_method: Optional[str] = None,
    kv_cache: Optional[bool] = None,
    source: Optional["PIL.Image.Image"] = None,
) -> PngInfo:
    """A ``generation_data`` JSON chunk of every resolved parameter, plus a
    human-readable ``parameters`` chunk (A1111-compatible: prompt lines then pairs).
    """
    record = {
        "model": model,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "seed": seed,
        "upscale": upscale.describe(),
        "sampler": sampler,
        # Every post-decode knob, flat and by its declared name.
        **option_values(postprocess),
        "lora_specs": lora_specs,
        "sigmas": sigmas,
        # Both answers to what ladder, since a grid says nothing about the other one.
        "flow_shift": flow_shift,
        "ref_method": ref_method,
        "kv_cache": kv_cache,
    }
    if source is not None:
        return _provenance(source, "edit_data", record)

    pnginfo = PngInfo()
    pnginfo.add_text("generation_data", json.dumps(record))

    # Human-readable "parameters" text (A1111-compatible): prompt lines, optional
    # "Negative prompt: " line, then one line of comma-separated "Key: value" pairs.
    parts: list[str] = [prompt]
    if negative_prompt:
        parts.append(f"Negative prompt: {negative_prompt}")

    meta_parts = [
        f"Model: {model}",
        f"Steps: {steps}",
        f"Sampler: {sampler}",
        f"Cfg scale: {guidance_scale}",
        f"Seed: {seed}",
    ]
    if upscale.upscaled:
        meta_parts.append("Upscale: "
                          + ", ".join(f"{p.name} {p.scale}x" for p in upscale.passes))
        meta_parts.append("Delivered: {}x{}".format(*upscale.delivered))
    if lora_specs:
        meta_parts.append(f"LoRA: {'; '.join(lora_specs)}")
    if sigmas:
        meta_parts.append(f"Sigmas: {'/'.join(f'{s:g}' for s in sigmas)}")
    if flow_shift is not None:
        meta_parts.append(f"Flow shift: {flow_shift:g}")
    parts.append(", ".join(meta_parts))
    pnginfo.add_text("parameters", "\n".join(parts))

    return pnginfo


def pnginfo_of(image) -> Optional[PngInfo]:
    """The provenance a controller attached to ``image``, or ``None`` if it attached none."""
    return getattr(image, "_pnginfo", None)


def save_output(image, path: str) -> str:
    """Write a controller's image, keeping the chunks it attached; a name with no
    extension becomes ``.png``, and the path written comes back for the caller to log.
    """
    path = ensure_png_extension(path)
    image.save(path, pnginfo=pnginfo_of(image))
    return path


def build_upscale_pnginfo(
    image: "PIL.Image.Image",
    upscaler_model: str,
    upscale_factor: float,
) -> PngInfo:
    """The source image's chunks plus this upscale's ``upscale_data`` record."""
    return _provenance(image, "upscale_data", {
        "upscaler_model": upscaler_model,
        "upscale_factor": upscale_factor,
    })


def build_controlmap_pnginfo(
    source: "PIL.Image.Image",
    control_type: str,
    model: str,
    options: dict,
) -> PngInfo:
    """The source's chunks plus this extraction's ``controlmap_data`` record. The map
    is its input's size, so the PNG header already states the geometry.
    """
    return _provenance(source, "controlmap_data", {
        "type": control_type,
        "model": model,
        "options": options,
    })

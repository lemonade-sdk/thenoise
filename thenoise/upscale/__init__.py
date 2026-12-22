"""Latent- and pixel-domain upscalers.

*latent-domain* — ``base.LatentUpscaler`` is the interface the pipeline drives: a
canonical latent goes in, the canonical latent at ``scale`` times the resolution
comes out. An adapter names one through ``spec.UpscalerSpec`` rather than building it.

*pixel-domain* — ``pixel.PixelUpscalerManager`` loads and runs postprocessing
upscalers on decoded pixels. It needs no diffusion model and is configured
server-wide via ``--upscaler-dir``.

*recipe* — ``recipe.Refine`` is what follows a latent transform: the sigmas to clean
the grown latent over, and how many steps walk them.

The exports resolve on first attribute access. The CLI imports this package
before eager-versus-compiled is settled, and ``torch.compile`` reads that
decision where it is applied: an eager re-export of a decorated net here
would compile it no matter what the launcher picks.
"""
from __future__ import annotations

import importlib

#: Where each exported name lives.
_OWNERS = {
    "LatentFormatAdaptor": "inference_adaptors", "make_flux": "inference_adaptors",
    "make_flux2": "inference_adaptors", "make_sdxl": "inference_adaptors",
    "make_wan21": "inference_adaptors",
    "UPSCALER_ROLE": "base", "LatentUpscaler": "base",
    "run_pass": "driver",
    "MiniMaxH3LatentResizer2D": "h3_net", "load_h3_latent_resizer": "h3_net",
    "LATENT": "plan", "PIXEL": "plan", "Pass": "plan", "UpscalePlan": "plan",
    "plan_upscale": "plan",
    "DEFAULT_REFINE": "recipe", "Refine": "recipe",
    "SesquiLSRUpscaler": "sesqui", "_UPSCALER_FORMATS": "sesqui",
    "VAEPixelUpscaler": "vae_pixel",
    "Qwen21TranscodeUpscaler": "qwen21_transcode",
    "SesquiLSRNet": "sesqui_net",
    "STRATEGIES": "spec", "Strategy": "spec", "UpscalerSpec": "spec",
    "LatentTranscodeNet": "transcode_net",
    "load_esrgan": "esrgan", "detect_esrgan_scale": "esrgan",
    "detect_esrgan_scheme": "esrgan",
}


def __getattr__(name: str):
    try:
        owner = _OWNERS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(f".{owner}", __name__), name)
    globals()[name] = value  # subsequent lookups skip __getattr__
    return value


def __dir__():
    return sorted(set(globals()) | set(_OWNERS))


def load_pixel_upscaler(path: str, device: str) -> tuple:
    """Load a pixel-domain upscaler from a safetensors file; returns ``(model, scale)``."""
    from .esrgan import load_esrgan
    return load_esrgan(path, device=device)


def detect_pixel_upscaler_scale(path: str) -> int:
    """Detect a pixel upscaler's upscale scale (2 or 4) from its header."""
    from .esrgan import detect_esrgan_scale
    return detect_esrgan_scale(path)


__all__ = [
    "LatentUpscaler",
    "UPSCALER_ROLE",
    "run_pass",
    "MiniMaxH3LatentResizer2D",
    "load_h3_latent_resizer",
    "DEFAULT_REFINE",
    "Refine",
    "STRATEGIES",
    "Strategy",
    "UpscalerSpec",
    "LATENT",
    "PIXEL",
    "Pass",
    "UpscalePlan",
    "plan_upscale",
    "LatentFormatAdaptor",
    "SesquiLSRUpscaler",
    "VAEPixelUpscaler",
    "Qwen21TranscodeUpscaler",
    "SesquiLSRNet",
    "LatentTranscodeNet",
    "make_flux",
    "make_flux2",
    "make_sdxl",
    "make_wan21",
    "load_esrgan",
    "detect_esrgan_scale",
    "load_pixel_upscaler",
    "detect_pixel_upscaler_scale",
]

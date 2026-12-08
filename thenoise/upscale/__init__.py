"""Latent- and pixel-domain upscalers.

*latent-domain* — ``base.LatentUpscaler`` is the interface the pipeline drives: a
canonical latent goes in, the canonical latent at ``scale`` times the resolution
comes out. An adapter names one through ``spec.UpscalerSpec`` rather than building it.

*pixel-domain* — ``pixel.PixelUpscalerManager`` loads and runs postprocessing
upscalers on decoded pixels. It needs no diffusion model and is configured
server-wide via ``--upscaler-dir``.

*recipe* — ``recipe.Refine`` is what follows a latent transform: the sigmas to clean
the grown latent over, and how many steps walk them.
"""
from __future__ import annotations

from .inference_adaptors import (
    LatentFormatAdaptor,
    make_flux,
    make_flux2,
    make_ideogram4,
    make_sdxl,
    make_wan21,
)
from .base import UPSCALER_ROLE, LatentUpscaler
from .driver import run_pass
from .h3_net import MiniMaxH3LatentResizer2D, load_h3_latent_resizer
from .plan import LATENT, PIXEL, Pass, UpscalePlan, plan_upscale
from .recipe import DEFAULT_REFINE, Refine
from .sesqui import SesquiLSRUpscaler, _UPSCALER_FORMATS
from .vae_pixel import VAEPixelUpscaler
from .qwen21_transcode import Qwen21TranscodeUpscaler
from .sesqui_net import SesquiLSRNet
from .spec import STRATEGIES, Strategy, UpscalerSpec
from .transcode_net import LatentTranscodeNet

from .esrgan import load_esrgan, detect_esrgan_scale, detect_esrgan_scheme


def load_pixel_upscaler(path: str, device: str) -> tuple:
    """Load a pixel-domain upscaler from a safetensors file; returns ``(model, scale)``."""
    return load_esrgan(path, device=device)


def detect_pixel_upscaler_scale(path: str) -> int:
    """Detect a pixel upscaler's upscale scale (2 or 4) from its header."""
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
    "make_ideogram4",
    "make_sdxl",
    "make_wan21",
    "load_esrgan",
    "detect_esrgan_scale",
    "load_pixel_upscaler",
    "detect_pixel_upscaler_scale",
]

#!/usr/bin/env python
"""Fit the C2S spatial power-law spectrum on one of this engine's models.

Encodes a corpus of images through the model's own VAE, lifts them into the
frame the coarse transition resamples (``c2s_fit_frame``), regresses radial DCT
power on log frequency (paper Sec. B.1), and prints the ``Spectrum`` the
model's ``c2s_support`` should state. Pool ring samples across sizes and
corpora: frequency is measured in whole cycles per grid, so a 512x512 and a
1536x1532 image contribute to one law.

The DiT and text encoder are never loaded — the spectrum is a property of the
VAE's latents and the model's frame transform, so only ``--vae`` is needed.
The fit corpus should be the model's own generations (or the same VAE family's)
plus real photos; the paper's preset measured a foreign latent frame and only
``beta`` transferred from it.

Usage:
    scripts/c2s_fit_spectrum.py DIR [DIR ...] --model NAME --vae PATH
        [--max-images 400] [--max-pixels 2300000] [--seed 0]
"""
from __future__ import annotations

import argparse
import importlib
import math
import random
import sys
from pathlib import Path

import torch
from PIL import Image, ImageFile

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

from thenoise.utils import c2s

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif"}

#: Which adapter class and VAE loader each name uses. Keep in sync with the
#: ``self.vae = load_*`` line of each model's ``__init__``.
MODELS = {
    "flux_klein": ("thenoise.models.flux_klein", "FluxKleinModel", "load_flux2_vae"),
    "flux3": ("thenoise.models.flux3", "Flux3Model", "load_flux2_vae"),
    "fibo2": ("thenoise.models.fibo2", "Fibo2Model", "load_flux2_vae"),
    "moss_image": ("thenoise.models.moss_image", "MossImageModel", "load_flux2_vae"),
    "ideogram46": ("thenoise.models.ideogram46", "Ideogram46Model", "load_flux2_vae"),
    "anima": ("thenoise.models.anima", "AnimaModel", "load_qwen_vae"),
    "krea2": ("thenoise.models.krea2", "Krea2Model", "load_qwen_vae"),
    "qwen_image": ("thenoise.models.qwen_image", "QwenImageModel", "load_qwen_vae"),
    "qwen_image21": ("thenoise.models.qwen_image21", "QwenImage21Model",
                     "load_wan22_vae"),
    "zimage": ("thenoise.models.zimage", "ZImageModel", "load_flux_vae"),
    "ming_image": ("thenoise.models.ming_image", "MingImageModel", "load_ming_vae"),
    "h3_image": ("thenoise.models.h3_image", "H3ImageModel", "load_h3_image_vae"),
}


def collect(paths: list[str], limit: int, seed: int) -> list[Path]:
    files = [p for root in paths for p in Path(root).rglob("*")
             if p.suffix.lower() in EXTENSIONS and p.is_file()]
    if not files:
        raise SystemExit("no images found")
    random.Random(seed).shuffle(files)
    return files[:limit]


def load_pixels(path: Path, max_pixels: int, multiple: int) -> torch.Tensor | None:
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w * h < 320 * 320:
            return None
        if w * h > max_pixels:
            scale = math.sqrt(max_pixels / (w * h))
            w, h = int(w * scale), int(h * scale)
        w -= w % multiple
        h -= h % multiple
        if w < 32 or h < 32:
            return None
        im = im.resize((w, h), Image.LANCZOS)
    x = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
    return x.view(h, w, 3).permute(2, 0, 1).float().div_(127.5).sub_(1.0)


def ring_samples(latent: torch.Tensor) -> list[tuple[float, float]]:
    """Log-frequency rings of mean DCT power for one frame latent."""
    # Float32: ROCm cuFFT refuses non-power-of-two half-precision transforms,
    # and a power-law fit wants the mantissa anyway.
    x = latent.float()
    x = x - x.mean(dim=(-2, -1), keepdim=True)
    _, _, h, w = x.shape
    spec = torch.fft.fft2(x[0], norm="ortho")
    power = (spec.real**2 + spec.imag**2).mean(dim=0)
    fy = torch.fft.fftfreq(h, d=1.0 / h, device=x.device)
    fx = torch.fft.fftfreq(w, d=1.0 / w, device=x.device)
    radial = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    return c2s._radial_samples(radial, power, min(h, w) // 2)


def report_fit(samples: list[tuple[float, float]], label: str) -> tuple[float, float]:
    a, beta = c2s._fit(samples)
    resid = [abs(math.log(p / (a * f ** -beta))) for f, p in samples]
    resid.sort()
    r2 = 1.0 - (sum(r * r for r in resid) / max(1, len(resid))) / max(
        1e-12, sum((math.log(p) - sum(math.log(p) for _, p in samples) / len(samples)) ** 2
                   for _, p in samples) / max(1, len(samples)))
    print(f"{label}: A_sp={a:.2f} beta_sp={beta:.3f}  "
          f"(n_rings={len(samples)}, median|log resid|={resid[len(resid)//2]:.3f}, "
          f"pseudo-R2={r2:.3f})")
    return a, beta


def unique(items: list[tuple]) -> list[tuple]:
    out = []
    for item in items:
        if not out or out[-1] != item:
            out.append(item)
    return out


def preview(a: float, beta: float, steps: int, grid: tuple[int, int],
            align: int) -> None:
    """What plan the fitted law yields on the largest grid measured. The uniform
    ladder stands in for the model's own shift; the stage shapes are the point."""
    sigmas = [1.0 - i / steps for i in range(steps + 1)]
    grids = c2s.coarse_grids(sigmas, grid, c2s.Spectrum(a, beta), 3e-4,
                             min_spatial_scale=0.5, spatial_align=align)
    print(f"plan at {grid[0]}x{grid[1]} latent cells "
          f"(uniform {steps}-step ladder, delta=3e-4): "
          + " -> ".join(repr(g) for g in unique(grids)))


def main() -> None:
    ap = argparse.ArgumentParser(__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="image files or directories")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--vae", required=True, metavar="PATH")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-images", type=int, default=400)
    ap.add_argument("--max-pixels", type=int, default=2_300_000,
                    help="downscale larger images to this area (keep it VAE-safe)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview-steps", type=int, default=12)
    ap.add_argument("--preview-align", type=int, default=2)
    args = ap.parse_args()

    module_name, cls_name, loader_name = MODELS[args.model]
    fit_frame = getattr(importlib.import_module(module_name), cls_name).c2s_fit_frame

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = getattr(importlib.import_module("thenoise.vae"), loader_name)(
        args.vae, device=device)
    if not hasattr(vae, "encode_pixels_to_latents"):
        raise SystemExit(
            f"{args.model}'s VAE ({type(vae).__name__}) is decode-only — the "
            "engine never encodes pixels for it. Fit needs an encoder-side "
            "route (e.g. diffusers AutoencoderKL from the same file with the "
            "class's shift/scale factors applied).")
    stride = int(getattr(vae, "spatial_compression", 8))
    rgba = int(getattr(vae, "input_channels", 3)) == 4
    print(f"model: {args.model} ({loader_name}, stride {stride}"
          + (", RGBA encoder" if rgba else "") + ")")

    pooled: list[tuple[float, float]] = []
    largest: tuple[int, int] = (0, 0)
    used = skipped = 0
    for path in collect(args.paths, args.max_images, args.seed):
        pixels = load_pixels(path, args.max_pixels, 2 * stride)
        if pixels is None:
            skipped += 1
            continue
        with torch.no_grad():
            pixels4 = pixels.unsqueeze(0).to(device)
            if rgba:   # the ming codec encodes RGBA; opaque is the identity
                pixels4 = torch.cat([pixels4,
                                     torch.ones_like(pixels4[:, :1])], dim=1)
            frame = fit_frame(None, vae.encode_pixels_to_latents(pixels4))
        if frame.dim() == 5:
            frame = frame.squeeze(2)   # an image through the video codec
        if frame.dim() != 4:
            raise SystemExit(f"c2s_fit_frame produced {frame.dim()}D; the fit "
                             "frame must be a [B, C, H, W] field")
        if frame.shape[-2] * frame.shape[-1] > largest[0] * largest[1]:
            largest = (frame.shape[-2], frame.shape[-1])
        pooled.extend(ring_samples(frame))
        used += 1
        if used % 25 == 0:
            print(f"  {used} images encoded...", file=sys.stderr)
    if not pooled:
        raise SystemExit("every image was skipped; lower --max-pixels or check inputs")
    print(f"encoded {used} images ({skipped} skipped) in the {args.model} fit frame")
    if used < 100:
        print("warning: a thin corpus — A_sp is sensitive to content mix; "
              "pool a broader set before shipping this preset.")
    a, beta = report_fit(pooled, "pooled fit")
    print(f"proposed: Spectrum(A_sp={a:.2f}, beta_sp={beta:.3f})")
    if largest[0] >= 32:
        preview(a, beta, args.preview_steps, largest, args.preview_align)


if __name__ == "__main__":
    main()

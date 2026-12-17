#!/usr/bin/env python
"""Fit the C2S spatial power-law spectrum on one of this engine's models.

Encodes a corpus of images through the model's own VAE, lifts them into the
frame the coarse transition resamples (``c2s_fit_frame`` — the frame
``prepare_latent`` hands the walk, latent values only), regresses radial DCT
power on log frequency (paper Sec. B.1), and prints the ``Spectrum`` that the
model's ``c2s_support`` should state. Pool ring samples across sizes: frequency
is measured in whole cycles per grid, so a 512x512 and a 1536x1532 image
contribute to one law.

The model is named exactly as ``generate`` names it — ``--recipe`` or explicit
checkpoint flags — and is loaded whole (text encoder included) because the VAE
and frame come from it. Images only: video spectra need a video corpus and a
temporal law, which is video-wave work.

Usage:
    scripts/c2s_fit_spectrum.py DIR [DIR ...] --recipe NAME
        [--max-images 400] [--max-pixels 2300000] [--seed 0]

    The generate-side flags ``--dit/--vae/--text-encoder/--store-dir/
    --recipe-dir/--device`` work as they do there.
"""
from __future__ import annotations

import argparse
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


def collect(paths: list[str], limit: int, seed: int) -> list[Path]:
    files = [p for root in paths for p in Path(root).rglob("*")
             if p.suffix.lower() in EXTENSIONS and p.is_file()]
    if not files:
        raise SystemExit("no images found")
    random.Random(seed).shuffle(files)
    return files[:limit]


def load_pixels(path: Path, max_pixels: int, snap) -> torch.Tensor | None:
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w * h < 320 * 320:
            return None
        if w * h > max_pixels:
            scale = math.sqrt(max_pixels / (w * h))
            w, h = int(w * scale), int(h * scale)
        w, h = snap(w, h)
        if w < 32 or h < 32:
            return None
        im = im.resize((w, h), Image.LANCZOS)
    x = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
    return x.view(h, w, 3).permute(2, 0, 1).float().div_(127.5).sub_(1.0)


def ring_samples(latent: torch.Tensor) -> list[tuple[float, float]]:
    """Log-frequency rings of mean DCT power for one frame latent."""
    x = latent - latent.mean(dim=(-2, -1), keepdim=True)
    if x.dim() != 4:
        raise SystemExit(f"c2s_fit_frame returned a {x.dim()}D tensor; the frame "
                         "must be a [B, C, H, W] field — override the hook with "
                         "the grid view the transition resamples")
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
    ap.add_argument("--dit", default="", metavar="PATH")
    ap.add_argument("--vae", default="", metavar="PATH")
    ap.add_argument("--text-encoder", default="", metavar="PATH")
    ap.add_argument("--recipe", default="", metavar="NAME")
    ap.add_argument("--recipe-dir", action="append", default=[], metavar="DIR")
    ap.add_argument("--store-dir", default="", metavar="PATH")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-images", type=int, default=400)
    ap.add_argument("--max-pixels", type=int, default=2_300_000,
                    help="downscale larger images to this area (keep it VAE-safe)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview-steps", type=int, default=12)
    ap.add_argument("--preview-align", type=int, default=2)
    args = ap.parse_args()
    if not (args.dit or args.recipe):
        raise SystemExit("needs --dit, or --recipe with a name")

    from thenoise.runtime import Runtime, Settings
    from thenoise.store.manager import model_of

    paths, recipe = model_of(args)
    runtime = Runtime(Settings(device=args.device, recipe_dir=tuple(args.recipe_dir),
                               store_dir=args.store_dir))
    runtime.load(paths, recipe)
    model = runtime.model
    print(f"model: {model.name}")

    stride = int(getattr(model.vae, "spatial_compression", 8))

    def snap(w: int, h: int) -> tuple[int, int]:
        if hasattr(model, "resolve_size"):
            return model.resolve_size(w, h)
        m = 2 * stride
        return w - w % m, h - h % m

    pooled: list[tuple[float, float]] = []
    largest: tuple[int, int] = (0, 0)
    used = skipped = 0
    for path in collect(args.paths, args.max_images, args.seed):
        pixels = load_pixels(path, args.max_pixels, snap)
        if pixels is None:
            skipped += 1
            continue
        with torch.no_grad():
            frame = model.c2s_fit_frame(
                model.vae.encode_pixels_to_latents(
                    pixels.unsqueeze(0).to(model.device)))
        if frame.shape[-2] * frame.shape[-1] > largest[0] * largest[1]:
            largest = (frame.shape[-2], frame.shape[-1])
        pooled.extend(ring_samples(frame))
        used += 1
        if used % 25 == 0:
            print(f"  {used} images encoded...", file=sys.stderr)
    if not pooled:
        raise SystemExit("every image was skipped; lower --max-pixels or check inputs")
    print(f"encoded {used} images ({skipped} skipped) in the "
          f"{model.name} fit frame")
    a, beta = report_fit(pooled, "pooled fit")
    print(f"proposed: Spectrum(A_sp={a:.2f}, beta_sp={beta:.3f})")
    if largest[0] >= 32:
        preview(a, beta, args.preview_steps, largest, args.preview_align)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Fit the C2S spatial power-law spectrum on this engine's own latents.

Encodes a corpus of images with the Flux.2 VAE the model ships, lifts them into
the DiT frame the walk lives in, regresses radial DCT power on log frequency
(Sec. B.1), and prints the ``Spectrum`` a model's ``c2s_support`` should state.
Pool ring samples across sizes: frequency is measured in whole cycles per grid,
so a 512x512 and a 1536x1532 image contribute to one law.

Usage:
    scripts/c2s_fit_spectrum.py DIR [DIR ...] [--max-images 400] [--max-pixels 2300000]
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

from thenoise.dit.ideogram46.latent import to_dit
from thenoise.utils import c2s
from thenoise.vae import load_flux2_vae

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif"}
LATENT_MULTIPLE = 16  # 8x AE downsample, then 2x2 packing


def resolve_vae(explicit: str | None) -> str:
    if explicit:
        return explicit
    from huggingface_hub import try_to_load_from_cache
    cached = try_to_load_from_cache("Comfy-Org/Fibo-2.0", "vae/flux2-vae.safetensors")
    if isinstance(cached, str):
        return cached
    raise SystemExit("flux2-vae.safetensors is not in the HF cache; pass --vae PATH")


def collect(paths: list[str], limit: int, seed: int) -> list[Path]:
    files = [p for root in paths for p in Path(root).rglob("*")
             if p.suffix.lower() in EXTENSIONS and p.is_file()]
    if not files:
        raise SystemExit("no images found")
    random.Random(seed).shuffle(files)
    return files[:limit]


def load_pixels(path: Path, max_pixels: int) -> torch.Tensor | None:
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w * h < 320 * 320:
            return None
        if w * h > max_pixels:
            scale = math.sqrt(max_pixels / (w * h))
            w, h = int(w * scale), int(h * scale)
        w -= w % LATENT_MULTIPLE
        h -= h % LATENT_MULTIPLE
        if w < 32 or h < 32:
            return None
        im = im.resize((w, h), Image.LANCZOS)
    x = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
    return x.view(h, w, 3).permute(2, 0, 1).float().div_(127.5).sub_(1.0)


def ring_samples(latent: torch.Tensor) -> list[tuple[float, float]]:
    """Log-frequency rings of mean DCT power for one DiT-frame latent."""
    x = latent - latent.mean(dim=(-2, -1), keepdim=True)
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


def main() -> None:
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("paths", nargs="+", help="image files or directories")
    ap.add_argument("--vae", default=None)
    ap.add_argument("--max-images", type=int, default=400)
    ap.add_argument("--max-pixels", type=int, default=2_300_000,
                    help="downscale larger images to this area (keep it VAE-safe)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = load_flux2_vae(resolve_vae(args.vae), device=device)

    pooled: list[tuple[float, float]] = []
    used = skipped = 0
    for path in collect(args.paths, args.max_images, args.seed):
        pixels = load_pixels(path, args.max_pixels)
        if pixels is None:
            skipped += 1
            continue
        with torch.no_grad():
            canonical = vae.encode_pixels_to_latents(pixels.unsqueeze(0))
            latent = to_dit(canonical)
        pooled.extend(ring_samples(latent))
        used += 1
        if used % 25 == 0:
            print(f"  {used} images encoded...", file=sys.stderr)
    if not pooled:
        raise SystemExit("every image was skipped; lower --max-pixels or check inputs")
    print(f"encoded {used} images ({skipped} skipped)")
    a, beta = report_fit(pooled, "pooled fit")

    print(f"preset in c2s_support(): A_sp=698.33 beta_sp=1.48")
    print(f"proposed: Spectrum(A_sp={a:.2f}, beta_sp={beta:.3f})")

    # What the 4MP ladder would then look like, next to the preset's.
    from thenoise.dit.ideogram46.sampling import get_schedule
    sigmas = get_schedule(12, 2512, 1680)
    for name, spec in (("preset", c2s.Spectrum(698.33, 1.48)),
                       ("fitted", c2s.Spectrum(a, beta))):
        grids = c2s.coarse_grids(sigmas, (157, 105), spec, 3e-4,
                                 min_spatial_scale=0.5, spatial_align=2)
        print(f"4MP ladder ({name}): "
              + " -> ".join(repr(g) for g in unique(grids)))


if __name__ == "__main__":
    main()

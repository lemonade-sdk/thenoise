#!/usr/bin/env python
"""Fit the C2S spatial power-law spectrum on one of this engine's models.

Encodes a corpus of images — and clips, for the video codecs — through the
model's own VAE, lifts them into the frame the coarse transition resamples
(``c2s_fit_frame``), regresses radial DCT power on log frequency (paper Sec.
B.1), and prints the ``Spectrum`` the model's ``c2s_support`` should state.
Pool ring samples across sizes and corpora: frequency is measured in whole
cycles per grid, so a 512x512 and a 1536x1532 image contribute to one law.

A clip contributes one ring sample per latent frame: the transition walks the
spatial axes only, and the temporal codec speaks through those frames.

The DiT and text encoder are never loaded — the spectrum is a property of the
VAE's latents and the model's frame transform, so only ``--vae`` is needed.
The fit corpus should be the model's own generations (or the same VAE family's)
plus real photos; the paper's preset measured a foreign latent frame and only
``beta`` transferred from it.

Usage:
    scripts/c2s_fit_spectrum.py DIR [DIR ...] --model NAME --vae PATH
        [--max-images 400] [--max-clips 40] [--clip-frames 25]
        [--max-pixels 2300000] [--seed 0]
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
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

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
    "h3_video": ("thenoise.models.h3_video", "H3VideoModel",
                 "load_h3_video_family_vae"),
    "wan_video": ("thenoise.models.wan_video", "Wan22Model", "load_wan_video_vae"),
}


def collect(paths: list[str], seed: int) -> tuple[list[Path], list[Path]]:
    """Still and moving media under ``paths``, each list shuffled by ``seed``."""
    found = [p for root in paths for p in Path(root).rglob("*")
             if p.is_file() and p.suffix.lower() in EXTENSIONS | VIDEO_EXTENSIONS]
    if not found:
        raise SystemExit("no images or clips found")
    images = [p for p in found if p.suffix.lower() in EXTENSIONS]
    clips = [p for p in found if p.suffix.lower() in VIDEO_EXTENSIONS]
    shuffle = random.Random(seed)
    shuffle.shuffle(images)
    shuffle.shuffle(clips)
    return images, clips


def fit_size(w: int, h: int, max_pixels: int, multiple: int) -> tuple[int, int] | None:
    """The canvas a frame of this area fits, or ``None`` if nothing would."""
    if w * h < 320 * 320:
        return None
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
        w, h = int(w * scale), int(h * scale)
    w -= w % multiple
    h -= h % multiple
    if w < 32 or h < 32:
        return None
    return w, h


def snap_window(n: int, ratio: int) -> int:
    """The longest run of ``n`` or fewer frames the temporal codec accepts."""
    return 1 + ((n - 1) // ratio) * ratio if ratio > 1 else n


def load_pixels(path: Path, max_pixels: int, multiple: int) -> torch.Tensor | None:
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(path) as im:
        im = im.convert("RGB")
        size = fit_size(im.size[0], im.size[1], max_pixels, multiple)
        if size is None:
            return None
        w, h = size
        if im.size != (w, h):
            im = im.resize((w, h), Image.LANCZOS)
    x = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
    return x.view(h, w, 3).permute(2, 0, 1).float().div_(127.5).sub_(1.0)


def load_clip(path: Path, max_pixels: int, multiple: int, cap_frames: int,
              ratio: int, rng: random.Random) -> torch.Tensor | None:
    """A contiguous window of the clip as ``[1, 3, F, H, W]`` in ``[-1, 1]``.

    A temporal codec needs whole clips, so the window is contiguous, snapped
    to ``1 mod ratio``, and cut from a random point.
    """
    import av
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                return None
            stream = container.streams.video[0]
            total = stream.frames or 0
            n = snap_window(min(cap_frames, total) if total else cap_frames, ratio)
            if n < 2:
                return None
            start = rng.randrange(total - n + 1) if total > n else 0
            w = h = None
            frames: list[torch.Tensor] = []
            for i, frame in enumerate(container.decode(video=0)):
                if i < start:
                    continue
                if len(frames) >= n:
                    break
                im = Image.fromarray(frame.to_ndarray(format="rgb24"))
                if w is None:
                    size = fit_size(im.size[0], im.size[1], max_pixels, multiple)
                    if size is None:
                        return None
                    w, h = size
                if im.size != (w, h):
                    im = im.resize((w, h), Image.LANCZOS)
                frames.append(torch.frombuffer(bytearray(im.tobytes()),
                                               dtype=torch.uint8)
                              .view(h, w, 3).permute(2, 0, 1).float())
    except (av.FFmpegError, OSError):
        return None
    if snap_window(len(frames), ratio) < 2 or not frames:
        return None
    x = torch.stack(frames[:snap_window(len(frames), ratio)])
    return x.permute(1, 0, 2, 3).unsqueeze(0).div_(127.5).sub_(1.0)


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


def bootstrap(groups: list[list[tuple[float, float]]], draws: int,
              seed: int) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Percentile CIs on (A_sp, beta) by resampling whole sources with replacement.

    The ring count is not the sample size: a clip's frames and an image's rings
    share one content draw, so a single detailed source can tilt the pooled slope.
    Resampling sources — not rings — is what measures that, and it is the number to
    weigh before a fitted slope is allowed to change a shipped plan.
    """
    if len(groups) < 4:
        return None
    rng = random.Random(seed)
    n = len(groups)
    betas, amps = [], []
    for _ in range(draws):
        merged: list[tuple[float, float]] = []
        for _ in range(n):
            merged.extend(groups[rng.randrange(n)])
        a, b = c2s._fit(merged)
        betas.append(b)
        amps.append(a)
    betas.sort()
    amps.sort()
    lo, hi = int(0.025 * draws), int(0.975 * draws) - 1
    return (amps[lo], amps[hi]), (betas[lo], betas[hi])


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
    ap.add_argument("paths", nargs="+", help="images, clips or directories")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--vae", required=True, metavar="PATH")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-images", type=int, default=400)
    ap.add_argument("--max-clips", type=int, default=40,
                    help="video files to draw, each one windowed to --clip-frames")
    ap.add_argument("--clip-frames", type=int, default=25,
                    help="pixel frames per clip window (snapped down to the codec)")
    ap.add_argument("--max-pixels", type=int, default=2_300_000,
                    help="downscale larger frames to this area (keep it VAE-safe)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview-steps", type=int, default=12)
    ap.add_argument("--preview-align", type=int, default=2)
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="source-resample draws for a beta CI; 0 to skip")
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
    stride = int(getattr(vae, "spatial_compression", 0)
                 or getattr(vae, "spatial_compression_ratio", 8))
    rgba = int(getattr(vae, "input_channels", 3)) == 4
    print(f"model: {args.model} ({loader_name}, stride {stride}"
          + (", RGBA encoder" if rgba else "") + ")")

    pooled: list[tuple[float, float]] = []
    per_source: dict[str, list[tuple[float, float]]] = {}
    largest: tuple[int, int] = (0, 0)
    used = skipped = clips_used = clips_skipped = frames_used = 0
    rng = random.Random(args.seed)
    ratio = int(getattr(vae, "temporal_compression", 0)
                or getattr(vae, "temporal_compression_ratio", 4))
    images, clips = collect(args.paths, args.seed)

    def observe(latent: torch.Tensor, source: str) -> None:
        nonlocal pooled, largest, frames_used
        if latent.shape[-2] * latent.shape[-1] > largest[0] * largest[1]:
            largest = (latent.shape[-2], latent.shape[-1])
        rings = ring_samples(latent)
        pooled.extend(rings)
        per_source.setdefault(source, []).extend(rings)
        frames_used += 1

    for path in images[:args.max_images]:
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
        observe(frame, str(path))
        used += 1
        if used % 25 == 0:
            print(f"  {used} images encoded...", file=sys.stderr)

    for path in clips[:args.max_clips]:
        pixels = load_clip(path, args.max_pixels, 2 * stride, args.clip_frames,
                           ratio, rng)
        if pixels is None:
            clips_skipped += 1
            continue
        try:
            with torch.no_grad():
                clip = fit_frame(None, vae.encode_pixels_to_latents(
                    pixels.to(device)))
        except (RuntimeError, ValueError):
            clips_skipped += 1
            continue
        if clip.dim() != 5 or clip.shape[0] != 1:
            raise SystemExit("a clip must encode to [1, C, T, H, W]")
        for k in range(clip.shape[2]):
            observe(clip[:, :, k], str(path))
        clips_used += 1
        print(f"  clip {clips_used}: {clip.shape[2]} latent frames "
              f"({pixels.shape[2]} pixel)", file=sys.stderr)

    if not pooled:
        raise SystemExit("every input was skipped; lower --max-pixels or check inputs")
    print(f"encoded {used} images + {clips_used} clips ({frames_used} latent "
          f"frames measured; {skipped} images, {clips_skipped} clips skipped) "
          f"in the {args.model} fit frame")
    if frames_used < 100:
        print("warning: a thin corpus — A_sp is sensitive to content mix; "
              "pool a broader set before shipping this preset.")
    a, beta = report_fit(pooled, "pooled fit")
    print(f"proposed: Spectrum(A_sp={a:.2f}, beta_sp={beta:.3f})")
    if args.bootstrap:
        cis = bootstrap(list(per_source.values()), args.bootstrap, args.seed)
        if cis is None:
            print(f"bootstrap skipped: {len(per_source)} sources is too few to "
                  "resample; a slope from few sources is a content verdict, "
                  "not a codec one")
        else:
            (alo, ahi), (blo, bhi) = cis
            print(f"bootstrap over {len(per_source)} sources "
                  f"({args.bootstrap} draws): "
                  f"A_sp 95% CI [{alo:.1f}, {ahi:.1f}], "
                  f"beta 95% CI [{blo:.3f}, {bhi:.3f}]")
    if largest[0] >= 32:
        preview(a, beta, args.preview_steps, largest, args.preview_align)


if __name__ == "__main__":
    main()

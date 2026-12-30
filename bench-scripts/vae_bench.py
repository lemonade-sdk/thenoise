#!/usr/bin/env python
"""Photograph the runtime cost of every VAE codec in the repo.

This is a *camera*, not a lab: it measures what the codecs in the working tree do right
now, prints a table and writes a JSON snapshot. There are deliberately no A/B switches —
nothing here patches a codec, swaps a conv backend or toggles compilation. Snapshot
before a change, snapshot after it, and a regression is a row: ``diff_bench.py`` is that
diff, and it is the only way to read a snapshot.

What gets photographed
----------------------
One case per ``(codec, op, resolution)``:

* **codec** — every VAE the engine ships, at its production width, with random (seeded)
  weights, plus the two audio rows — the H3 audio codec and LTX's vocoder — which carry
  their length in ``--frames`` at the video's 24 fps and price themselves per stereo
  megasample instead of per megapixel. No checkpoints, no server: what is under test is
  the module tree and the shapes that go through it, both read off the classes the loaders
  build (each fixture says where its knobs come from, and the two families are built from
  the loader's own architecture constants so this cannot drift from them).
* **op** — ``encode`` (``encode_pixels_to_latents``, the editing input path), ``decode``
  (``decode_to_pixels``, the last step of every generation) and ``features``
  (``decode_features``, the early-exit decode the Qwen-Image 2.1 transcoder conditions
  on). All three are called exactly as the models call them, latent normalisation
  included, so a row is what a request pays rather than what a conv stack costs.
  ``flux`` is decode-only because the engine ships no encoder for the Flux AE;
  ``features`` exists only on the Wan 2.2 family, which is the only decoder that can
  stop early.
* **resolution** — the pixel ladder from ``--res``: 1024x1024, 1536x2048 and 2048x2048
  by default, i.e. the three rungs a real request lands on. Both sides snap up to the
  codec's own compression, so every rung is a shape a model could actually ask for.
* **frames** — ``--frames``, default ``1``, an axis only the temporal codecs have: a
  clip codec runs one case per rung per count, and a still codec ignores the axis, so a
  default run is exactly the table it always printed. A count off the codec's own clip
  ladder snaps upward and says so. Pixels are counted across the temporal axis, so
  ``Mpx/s`` and ``GiB/Mpx`` read the same for a clip and for a still.

Out on purpose: SesquiLSR and the pixel upscalers. Their cost is a network *around* a
codec, and one row that is really two models makes a regression impossible to attribute.

Measurement protocol
--------------------
Fixed, and recorded in the JSON: numbers are only comparable between runs of the same
protocol *and* environment, which the JSON records next to them.

* batch 1, ``torch.inference_mode()`` — the mode the engine renders in, so that a kernel or a
  cache which only works outside it fails here rather than in a job — each codec's own
  forward, eager except for the ``@torch.compile`` regions a codec ships: H3's blocks
  compile the pointwise halves around an eager attention call, as they do in the engine.
  ``torch._dynamo.config.recompile_limit`` is raised for the ladder the way ``block_bench``
  does it, because every rung and frame count is a new shape guard and the default limit
  would silently run later rungs eager.
* dtype ``auto``: each codec in the ``compute_dtype`` it declares, recorded per case, as a
  model runs it. ``--dtype bf16`` pins one dtype to price them against each other.
* weights are seeded from the codec's name (so a codec gets identical weights at every
  rung and op), activations from the case key. Pixels are drawn in fp32 then cast, and
  latents are a unit-normal draw, which is what a denoised canonical latent looks like.
* one untimed first call, then ``--warmup`` calls, then ``--repeats`` groups of
  ``--iters`` timed calls. ``ms`` is the
  median of the groups, ``±%`` their coefficient of variation; read it before believing
  a small delta. A VAE pass is long enough that ``--iters 1`` costs nothing in launch
  noise, and the scatter across groups is what exposes drift. The raw groups go into the
  JSON, so a comparison can judge a delta against the two runs' own spread.
* ``GiB`` is the allocator's peak *allocated* for that case alone (stats reset after each
  case's warmup) and ``resv`` the peak it had *reserved*: at 2048x2048 a decoder's
  activations are gigabytes wide and the gap between those two columns is fragmentation,
  which is what actually bites on unified memory. ``act`` is ``GiB`` minus the codec's own
  resident bytes, which is the part the op actually moved: a big codec on a small rung
  otherwise looks dear per megapixel because its weights are in the numerator. ``Mpx/s`` is
  the throughput a user feels; ``GiB/Mpx`` is the scale-free one. No FLOP column: PyTorch's
  flop counter cannot see ``comfy_kitchen::*``, so it would quote a conv codec at a fraction
  of its work.
* ``1st`` is the untimed first call: MIOpen picks a conv algorithm per shape there, so
  it is the cold-shape tax a server pays and never a measured number.
* a case that raises — a 16 GB card will lose the top rung of the ladder — is reported
  and skipped, so one broken codec still leaves a snapshot of everything else (the exit
  code is 1).
* at the end, a *watchlist*: cases over ``±1%``, and codec ops that end the ladder
  costing more per megapixel than they did anywhere on it. Memory is what a codec pays in
  direct proportion to pixels — once the row-strip walk is tiling, a rung should cost the
  same per megapixel as the one below it — so growth along the ladder is the shape of a
  regression: strip tiling in ``vae.fused`` or ``utils.attention`` dropping out above a
  threshold, or the allocator thrashing. Rows that get *cheaper* per megapixel along the
  ladder are only counted, never listed: fixed weights spread over more pixels is the
  normal shape of that column.

A cold ``MIOPEN_USER_DB_PATH`` costs find time in ``1st``, never measured time.

Usage
-----
    .venv/bin/python bench-scripts/vae_bench.py --list
    .venv/bin/python bench-scripts/vae_bench.py                      # everything
    .venv/bin/python bench-scripts/vae_bench.py --models flux2,qwen_image21
    .venv/bin/python bench-scripts/vae_bench.py --ops decode --res 2048x2048
    .venv/bin/python bench-scripts/vae_bench.py --ops encode,decode --models qwen_image
    .venv/bin/python bench-scripts/vae_bench.py --models qwen          # both qwen codecs
    .venv/bin/python bench-scripts/vae_bench.py --out bench-scripts/snapshots/head.json
    .venv/bin/python bench-scripts/diff_bench.py before.json after.json   # what moved
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass
from typing import Callable, Optional

import torch

SCHEMA = 1
DEFAULT_RES = "1024x1024,1536x2048,2048x2048"
ENCODE, DECODE, FEATURES = "encode", "decode", "features"
BOTH = (ENCODE, DECODE)
FEATURED = (ENCODE, DECODE, FEATURES)      # decoders that can stop early
OPS = (ENCODE, DECODE, FEATURES)
DTYPES = {"auto": None, "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
DTYPE_SLUG = {v: k for k, v in DTYPES.items() if v is not None}

# Environment that silently changes which kernels get measured. Convs are what a VAE is,
# so the MIOpen find mode and the allocator are as much part of the protocol here as the
# attention backend is in block_bench. Recorded so two snapshots that disagree can still
# be told apart from a real change.
BENCH_VARS = ("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "MIOPEN_FIND_MODE",
              "MIOPEN_FIND_MAX_FINDS_PER_SEARCH", "TORCH_BLAS_PREFER_HIPBLASLT",
              "HSA_OVERRIDE_GFX_VERSION", "TORCH_COMPILE_DISABLE",
              "TORCH_CUDNN_V8_API_DISABLED", "PYTORCH_CUDA_ALLOC_CONF",
              "TRITON_DEFAULT_FP_FUSION")


# ------------------------------------------------------------------------ cases
@dataclass
class Case:
    """One codec's production op at one shape, plus what it is worth per second."""

    run: Callable[[], object]
    mpx: float             # pixels this op moves, for the Mpx/s column
    dtype: torch.dtype     # what the codec turned out to be built in, under ``auto``
    latent: str = ""       # the canonical latent it produces or consumes
    detail: str = ""       # free-form: who loads this codec, what the op stops at
    weights_gib: float = 0.0   # the module's own bytes: the floor under the peak


@dataclass(frozen=True)
class Fixture:
    model: str
    ops: tuple[str, ...]
    build: Callable[...]
    temporal: bool = False   # the op moves a clip, so ``--frames`` is an axis for it
    spatial: bool = True     # False: a spectrogram, for whom the rung means nothing


FIXTURES: list[Fixture] = []


def register(model: str, ops: tuple[str, ...], build, temporal: bool = False,
             spatial: bool = True) -> None:
    FIXTURES.append(Fixture(model, ops, build, temporal, spatial))


def fixture(model: str, ops: tuple[str, ...], temporal: bool = False, spatial: bool = True):
    def deco(fn):
        register(model, ops, fn, temporal, spatial)
        return fn
    return deco


@dataclass
class Ctx:
    device: str
    warmup: int = 1
    iters: int = 1
    repeats: int = 3
    dtype: torch.dtype | None = None    # None: each codec's own compute_dtype

    @property
    def tdev(self) -> torch.device:
        return torch.device(self.device)

    @property
    def cuda(self) -> bool:
        return self.device == "cuda" and torch.cuda.is_available()


@dataclass(frozen=True)
class Res:
    """A pixel resolution the codec is asked to move, width x height."""

    w: int
    h: int

    @staticmethod
    def parse(text: str) -> "Res":
        """``1536x2048`` (or a bare ``1024`` for a square)."""
        parts = text.lower().replace(" ", "").split("x")
        if len(parts) == 1:
            parts = parts * 2
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise SystemExit(f"--res wants WxH (or N), got {text!r}")
        w, h = int(parts[0]), int(parts[1])
        if w < 16 or h < 16:
            raise SystemExit(f"--res {text!r} is smaller than any codec can hold")
        return Res(w, h)

    def align(self, comp: int) -> "Res":
        """Both sides up to the codec's compression: below it there are no latents."""
        from thenoise.utils.math import round_up

        w, h = round_up(self.w, comp), round_up(self.h, comp)
        if (w, h) != (self.w, self.h):
            print(f"  ({self} snapped to {w}x{h} for a {comp}x codec)", file=sys.stderr)
        return Res(w, h)

    @property
    def mpx(self) -> float:
        return self.w * self.h / 1e6

    def __str__(self) -> str:
        return f"{self.w}x{self.h}"


# ---------------------------------------------------------------------- helpers
def seed_of(key: str) -> int:
    return zlib.crc32(key.encode()) & 0x7FFF_FFFF


def new_vae(ctx: Ctx, name: str, cls, *args, dtype=None, **kwargs):
    """Seeded random weights, on device, in the codec's own dtype, eval — as loaded.

    ``compute_dtype`` is a class attribute on most codecs and an instance property on the
    ones configured by an object; ``dtype`` overrides both where a codec has no single
    answer, since the point of ``auto`` is the width a load would leave it in.
    """
    torch.manual_seed(seed_of(name))
    with torch.device(ctx.device):
        vae = cls(*args, **kwargs)
        vae.to(dtype or ctx.dtype or vae.compute_dtype).eval()
    vae.requires_grad_(False)
    return vae


def seed_inputs(name: str, op: str, res: Res, frames: int = 1) -> None:
    torch.manual_seed(seed_of(f"{name}/{op}@{res}" + (f"@{frames}f" if frames > 1 else "")))


def randn(ctx: Ctx, dtype: torch.dtype, *shape) -> torch.Tensor:
    """Seeded values drawn in fp32 then cast, so they are dtype-independent."""
    return torch.randn(*shape, device=ctx.tdev, dtype=torch.float32).to(dtype)


def rand_pixels(ctx: Ctx, dtype: torch.dtype, res: Res, channels: int,
                frames: Optional[int] = None) -> torch.Tensor:
    """Uniform [-1, 1] noise: what a decoded image is bounded by, both ways.

    ``frames`` adds the temporal axis; left out, the tensor is a still, which is what
    every still codec is fed.
    """
    shape = (1, channels, *((frames,) if frames else ()), res.h, res.w)
    x = torch.rand(*shape, device=ctx.tdev, dtype=torch.float32)
    return (x * 2.0 - 1.0).to(dtype)


def weight_gib(vae) -> float:
    """What the module tree occupies on the device: the floor under every peak column.

    The scale-free ``GiB/Mpx`` divides that floor by the pixels too, so a big codec at a
    small rung looks expensive per megapixel for no reason; the ``act`` column subtracts
    this back out. Parameters and buffers alike, in a plain tree — quantized storage is
    counted at its logical width, and no fixture here is quantized.
    """
    total = sum(p.numel() * p.element_size() for p in vae.parameters())
    total += sum(b.numel() * b.element_size() for b in vae.buffers())
    return total / 2**30


def vae_case(ctx: Ctx, vae, name: str, res: Res, op: str, note: str = "") -> Case:
    """Wire one op of ``vae`` up at ``res``, exactly as a model calls it.

    Every codec states its own geometry (``z_dim``, ``spatial_compression``,
    ``pixel_channels``), so the latent and pixel tensors here are built the way the
    pipeline builds them rather than being hardcoded per codec.
    """
    comp = vae.spatial_compression
    res = res.align(comp)
    lh, lw = res.h // comp, res.w // comp
    seed_inputs(name, op, res)
    latent = f"{vae.z_dim}x{lh}x{lw}"

    if op == ENCODE:
        x = rand_pixels(ctx, vae.dtype, res, vae.pixel_channels)

        def run():
            return vae.encode_pixels_to_latents(x)
    elif op in (DECODE, FEATURES):
        x = randn(ctx, vae.dtype, 1, vae.z_dim, lh, lw)
        # ``decode_features`` is a decode that stops after its first upsample stage, so
        # it is fed the same canonical latent the full decode is.
        step = vae.decode_to_pixels if op == DECODE else vae.decode_features

        def run():
            return step(x)
    else:
        raise ValueError(f"unknown op {op!r}")

    detail = f"{vae.pixel_channels}ch px {res}; {note}"
    if op == FEATURES:
        detail += f", stops after upsample 1/{len(vae.decoder.upsamples)}"
    return Case(run, res.mpx, vae.dtype, latent, detail, weight_gib(vae))


def vae_video_case(ctx: Ctx, vae, name: str, res: Res, frames: int, op: str,
                   note: str = "") -> Case:
    """Wire one op of a temporal codec up at ``res`` and ``frames``, as a run calls it.

    Both tensors carry the temporal axis and the latent length comes from the codec's own
    :class:`~thenoise.vae.h3.TemporalPlan`. A clip opens with one frame and advances
    ``ratio_t`` at a time, so most counts are reachable and one that is not is snapped
    upward the way an unaligned resolution is — upward rather than refused, because which
    reachable length a *request* becomes is the adapter's policy, not this tool's.

    Pixels are counted across the temporal axis, so ``Mpx/s`` and ``GiB/Mpx`` stay
    per-megapixel-of-video and a clip row reads against a still row on one scale.
    """
    from thenoise.vae.h3 import TemporalPlan, snap_frames

    comp = vae.spatial_compression
    res = res.align(comp)
    wanted = frames
    try:
        plan = TemporalPlan.of_frames(frames, vae.clip_length, vae.token_drop,
                                      ratio_t=vae.patch_size_t)
    except ValueError:
        frames = snap_frames(frames, upward=True, clip_length=vae.clip_length,
                             token_drop=vae.token_drop, ratio_t=vae.patch_size_t)
        print(f"  ({wanted} frames is not on this codec's clip ladder: running {frames})",
              file=sys.stderr)
        plan = TemporalPlan.of_frames(frames, vae.clip_length, vae.token_drop,
                                      ratio_t=vae.patch_size_t)
    frames = plan.frames
    lh, lw = res.h // comp, res.w // comp
    seed_inputs(name, op, res, frames)
    latent = f"{vae.z_dim}x{plan.latent_t}x{lh}x{lw}"

    if op == ENCODE:
        x = rand_pixels(ctx, vae.dtype, res, vae.pixel_channels, frames)

        def run():
            return vae.encode_pixels_to_latents(x)
    elif op == DECODE:
        x = randn(ctx, vae.dtype, 1, vae.z_dim, plan.latent_t, lh, lw)

        def run():
            return vae.decode_to_pixels(x)
    else:
        raise ValueError(f"unknown op {op!r} for a temporal codec")

    detail = f"{vae.pixel_channels}ch px {res}x{frames}f; {note}"
    if op == DECODE and plan.latent_t == 1:
        # Not a still: the codec decodes a lone latent as a clip of copies and keeps the
        # frame it stands for, so this row costs a clip's worth of decode.
        detail += ", lone latent decoded as a clip of copies"
    return Case(run, res.mpx * frames, vae.dtype, latent, detail, weight_gib(vae))


def clip_case(ctx: Ctx, vae, name: str, res: Res, frames: int, op: str, note: str, *,
              comp: int, ratio_t: int, z_dim: int, pixels: int,
              encode_dtype: torch.dtype | None = None) -> Case:
    """One op of a causal-conv clip codec, whose temporal ladder is ``1 + ratio_t * k``.

    :func:`vae_video_case` is H3's, where a clip length and a token drop decide the ladder;
    these codecs have no such state, so a count off the ladder is snapped upward the way an
    unaligned resolution is. The ratios are arguments rather than attributes because the two
    codecs that need this spell them differently — ``spatial_compression`` and
    ``spatial_compression_ratio`` — and neither is renamed for a bench script. So is
    ``encode_dtype``, for the codec whose two halves run at different widths: each op records
    its own.
    """
    res = res.align(comp)
    steps = max(0, -(-(frames - 1) // ratio_t))
    frames, latent_t = 1 + ratio_t * steps, 1 + steps
    lh, lw = res.h // comp, res.w // comp
    seed_inputs(name, op, res, frames)

    if op == ENCODE:
        x = rand_pixels(ctx, vae.dtype, res, pixels, frames)

        def run():
            return vae.encode_pixels_to_latents(x)
    elif op == DECODE:
        x = randn(ctx, vae.dtype, 1, z_dim, latent_t, lh, lw)

        def run():
            return vae.decode_to_pixels(x)
    else:
        raise ValueError(f"unknown op {op!r} for a clip codec")
    dtype = encode_dtype if op == ENCODE and encode_dtype else vae.dtype
    return Case(run, res.mpx * frames, dtype, f"{z_dim}x{latent_t}x{lh}x{lw}",
                f"{pixels}ch px {res}x{frames}f; {note}", weight_gib(vae))


# --------------------------------------------------------------------- fixtures
# The knobs below are the ones the loaders pass, not measurements of the checkpoints:
# ``_WAN21_FAMILY_ARCH`` is that loader's own constant, and the Wan 2.2 family numbers
# are what ``_infer_arch`` recovers from the shipped files.
@fixture("qwen_image", BOTH)
def qwen_image_vae(ctx: Ctx, res: Res, op: str) -> Case:
    """The Qwen-Image codec (Wan 2.1 family): 16ch latent at 8x, RGB."""
    from thenoise.vae import AutoencoderKLQwenImage
    from thenoise.vae.qwen_image import _WAN21_FAMILY_ARCH

    vae = new_vae(ctx, "qwen_image", AutoencoderKLQwenImage, **_WAN21_FAMILY_ARCH)
    return vae_case(ctx, vae, "qwen_image", res, op, "16ch/8x rgb; anima+krea2 too")


@fixture("ming_image", BOTH)
def ming_image_vae(ctx: Ctx, res: Res, op: str) -> Case:
    """The Ming-Image codec: the same tree, RGBA pixels and a scalar-scaled latent."""
    from thenoise.vae import AutoencoderKLQwenImage
    from thenoise.vae.qwen_image import (
        MING_IMAGE_SCALE_FACTOR,
        MING_IMAGE_SHIFT_FACTOR,
        _WAN21_FAMILY_ARCH,
    )

    vae = new_vae(ctx, "ming_image", AutoencoderKLQwenImage,
                  input_channels=4, scale_factor=MING_IMAGE_SCALE_FACTOR,
                  shift_factor=MING_IMAGE_SHIFT_FACTOR, **_WAN21_FAMILY_ARCH)
    return vae_case(ctx, vae, "ming_image", res, op, "16ch/8x rgba, scalar scale")


# Qwen-Image 2.1: the 64ch/16x RGBA member of the Wan 2.2 family, five stages so the
# stages alone make 16x and patchify is 1 (``qwen_image_2.1_vae``, via _infer_arch).
QI21_ARCH = dict(dim=96, dec_dim=144, z_dim=64, dim_mult=[1, 2, 4, 8, 8],
                 num_res_blocks=2, temperal_downsample=[False, True, True, True],
                 image_channels=4, patch_size=1)


@fixture("qwen_image21", FEATURED)
def qwen_image21_vae(ctx: Ctx, res: Res, op: str) -> Case:
    """The Qwen-Image 2.1 codec: 64ch latent at 16x, RGBA, row-strip convs."""
    from thenoise.vae import AutoencoderKLWan22

    vae = new_vae(ctx, "qwen_image21", AutoencoderKLWan22, **QI21_ARCH)
    return vae_case(ctx, vae, "qwen_image21", res, op, "64ch/16x rgba")


@fixture("wan21", BOTH, temporal=True)
def wan21_video_vae(ctx: Ctx, res: Res, op: str, frames: int) -> Case:
    """The Wan 2.1 video codec: 16ch latent at 8x spatial and 4x temporal, RGB.

    Its decoder caches and streams a latent frame at a time, so the peak is a clip's tail
    rather than a clip. Where comfy_kitchen serves its convs, the encoder and the decoder run
    channels-last on them end to end (``thenoise.vae.wan_video_cl``): swapped in conv by conv,
    the kernel wins every block and the layout walk between them loses more, which is what
    ``vae_probe.py wan21 --blocks eager,fused`` still shows.
    """
    from thenoise.vae.wan_video import AutoencoderKLWanVideo, _comfy_vae_config, _wan21_vae_config

    vae = new_vae(ctx, "wan21", AutoencoderKLWanVideo, _comfy_vae_config(_wan21_vae_config()))
    return clip_case(ctx, vae, "wan21", res, frames, op, "16ch/8x4 rgb, streaming decoder",
                     comp=vae.spatial_compression, ratio_t=vae.temporal_compression,
                     z_dim=vae.z_dim, pixels=vae.pixel_channels)


@fixture("wan22_video", BOTH, temporal=True)
def wan22_video_vae(ctx: Ctx, res: Res, op: str, frames: int) -> Case:
    """The Wan 2.2 video codec: 48ch latent at 16x spatial (patchify 2) and 4x temporal.

    The same module tree as ``wan21`` with the residual shortcuts on and a 1024-wide
    decoder, in BF16 where the 16ch codec runs FP16.
    """
    from thenoise.vae.wan_video import AutoencoderKLWanVideo, _comfy_vae_config

    vae = new_vae(ctx, "wan22_video", AutoencoderKLWanVideo, _comfy_vae_config())
    return clip_case(ctx, vae, "wan22_video", res, frames, op, "48ch/16x4 rgb, streaming decoder",
                     comp=vae.spatial_compression, ratio_t=vae.temporal_compression,
                     z_dim=vae.z_dim, pixels=vae.pixel_channels)


@fixture("ltx_video", BOTH, temporal=True)
def ltx_video_vae(ctx: Ctx, res: Res, op: str, frames: int) -> Case:
    """The LTX 2.x video codec: 128ch latent at 32x spatial and 8x temporal, RGB.

    Read at the checkpoint's BF16 and then split: the decoder takes FP16 where the fused conv
    exists, which is also the accuracy win, and the encoder keeps BF16 because its activations
    do not fit in less. Each op therefore records its own width — decode reads fp16 on a box
    with the kernels and bf16 without them, encode always bf16.
    """
    from thenoise.vae.ltx_video import LTXVideoVAE, use_fused_decode

    vae = new_vae(ctx, "ltx_video", LTXVideoVAE)
    use_fused_decode(vae, ctx.tdev)
    return clip_case(ctx, vae, "ltx_video", res, frames, op, "128ch/32x8 rgb, whole clip",
                     comp=vae.spatial_compression_ratio, ratio_t=vae.temporal_compression_ratio,
                     z_dim=vae.latent_channels, pixels=3, encode_dtype=vae.encode_dtype)


@fixture("ltx_audio", BOTH, temporal=True, spatial=False)
def ltx_audio_vae(ctx: Ctx, res: Res, op: str, frames: int) -> Case:
    """The LTX audio codec: 8ch latent, fourfold in mel and in time, sized off a clip.

    No constructor arguments, because the class defaults and ``make_audio_vae``'s config are the
    same numbers. Length arrives in video frames because that is how the stream asks for audio —
    25 tokens a second at the pipeline's 24 fps — and ``--res`` asks nothing of a spectrogram, so
    the throughput column counts megamel for this row rather than pixels. Loaded BF16 as every
    component is; the fused 3D conv wants FP16, which makes this a dtype decision as much as a
    kernel one, and its ``_PixelNorm`` squares in the storage width.
    """
    from thenoise.vae.ltx_audio import LATENT_TOKENS_PER_SECOND, LTXAudioVAE

    vae = new_vae(ctx, "ltx_audio", LTXAudioVAE, dtype=torch.bfloat16)
    tokens = max(1, round(frames / 24 * LATENT_TOKENS_PER_SECOND))
    bins, mel_bins = vae.latent_bins, 64      # mel_bins // 2**(len(ch_mult) - 1) == latent_bins
    seed_inputs("ltx_audio", op, res, frames)
    mel = 4 * tokens                          # the codec compresses time fourfold too
    megamel = 2 * mel_bins * mel / 1e6
    if op == DECODE:
        x = randn(ctx, vae.dtype, 1, vae.latent_channels, tokens, bins)

        def run():
            return vae.decode(x)
    elif op == ENCODE:
        x = randn(ctx, vae.dtype, 1, 2, mel, mel_bins)

        def run():
            return vae.encoder(x)
    else:
        raise ValueError(f"unknown op {op!r} for the audio codec")
    return Case(run, megamel, vae.dtype, f"{vae.latent_channels}x{tokens}x{bins}",
                f"2ch x {mel}x{mel_bins} mel (throughput is megamel)", weight_gib(vae))


@fixture("ltx_vocoder", (DECODE,), temporal=True, spatial=False)
def ltx_vocoder_vae(ctx: Ctx, res: Res, op: str, frames: int) -> Case:
    """The LTX vocoder and its bandwidth extender: mel to 48 kHz stereo.

    The same BigVGAN anti-aliased Snake walk as ``h3_audio`` — every ``_AntiAliasAct1d``
    is a 12-tap up, a log-domain ``_SnakeBeta`` and a 12-tap down — at 1536 hidden and
    twice the instances, so it is benched beside its sibling. No constructor arguments:
    the class defaults are ``make_vocoder``'s config, and it is BF16 because every LTX
    component is. Mel length arrives off the same token grid as the ``ltx_audio`` row
    (four mel per latent token), and one row carries the whole of ``decode_audio``'s
    vocoder step: the 16 kHz BigVGAN, the STFT into BWE's mel, the BWE and the Hann
    resampler walk. Throughput counts stereo megasamples of the 48 kHz answer.
    """
    from thenoise.dit.ltx_video.vocoder import LTXVocoderWithBWE
    from thenoise.vae.ltx_audio import LATENT_TOKENS_PER_SECOND

    vae = new_vae(ctx, "ltx_vocoder", LTXVocoderWithBWE, dtype=torch.bfloat16)
    mel = 4 * max(1, round(frames / 24 * LATENT_TOKENS_PER_SECOND))
    bins = vae.mel_stft.mel_basis.shape[0]
    seed_inputs("ltx_vocoder", op, res, frames)
    x = randn(ctx, vae.dtype, 1, 2, mel, bins)

    def run():
        return vae(x)
    # The output clock is the answer's: mel frames arrive at 100 a second and leave as
    # 48 kHz samples, 480 of them per frame.
    return Case(run, 2 * mel * 480 / 1e6, vae.dtype, f"2x{mel}x{bins} mel",
                f"mel {mel}x{bins} -> 48 kHz stereo (throughput is stereo megasamples)",
                weight_gib(vae))


@fixture("h3_audio", BOTH, temporal=True, spatial=False)
def h3_audio_vae(ctx: Ctx, res: Res, op: str, frames: int) -> Case:
    """The H3 audio codec: a 32ch stereo latent at 40 frames a second, in FP32.

    No constructor arguments, because the class defaults are the release geometry — the
    same constants ``_audio_geometry`` falls back to — and ``auto`` leaves it in the FP32
    a load leaves it in: the width ComfyUI restricts this codec to, where Snake's ``1e-9``
    and the sinc filters live. Length arrives in video frames at the video's 24 fps, the
    way ``h3_video`` asks (a latent frame is 800 samples), and throughput counts stereo
    megasamples rather than pixels.

    The Snake parameters and the attention biases are ``torch.empty`` until a load fills
    them, and Snake feeds them to an ``exp`` — unfilled they are garbage, not small wrong
    numbers, so they are zeroed as the ``h3_image`` row does. Zeroed Snake is the identity
    plus a unit-scale sine, which is a valid activation to walk.
    """
    from thenoise.vae.h3_audio import (AutoencoderKLH3Audio, CausalAttention, Snake1d,
                                       SnakeBeta)

    vae = new_vae(ctx, "h3_audio", AutoencoderKLH3Audio)
    with torch.inference_mode():
        for child in vae.modules():
            if isinstance(child, (SnakeBeta, Snake1d)):
                child.alpha.zero_()
                if isinstance(child, SnakeBeta):
                    child.beta.zero_()
            elif isinstance(child, CausalAttention):
                child.q_bias.zero_()
                child.v_bias.zero_()
                child.zero_k_bias.zero_()

    latent_t = max(1, round(frames / 24 * vae.latents_per_second))
    samples = latent_t * vae.samples_per_latent
    seed_inputs("h3_audio", op, res, frames)
    latent = f"{vae.z_dim}x{vae.stereo_lanes}x{latent_t}"
    if op == DECODE:
        x = randn(ctx, vae.dtype, 1, vae.z_dim, vae.stereo_lanes, latent_t)

        def run():
            return vae.decode_to_pcm(x)
    elif op == ENCODE:
        # The waveform the encoder reads, as the media path hands it over: numpy float32
        # in [-1, 1], channels outermost. The rate matches the codec's, so it arrives
        # unmoved and the draw is worth timing.
        x = (torch.rand(vae.stereo_lanes, samples, device=ctx.tdev, dtype=torch.float32)
             * 2 - 1).cpu().numpy()

        def run():
            return vae.encode_to_latents(x, vae.sample_rate)
    else:
        raise ValueError(f"unknown op {op!r} for the audio codec")
    return Case(run, 2 * samples / 1e6, vae.dtype, latent,
                f"{latent} @ {vae.sample_rate // 1000} kHz "
                f"(throughput is stereo megasamples)", weight_gib(vae))


@fixture("wan22", FEATURED)
def wan22_vae(ctx: Ctx, res: Res, op: str) -> Case:
    """The stock Wan 2.2 codec (48ch at 16x, RGB) the same module serves.

    No shipped adapter loads a 48ch file, so this row is the family's other shape —
    the one ``AutoencoderKLWan22``'s own defaults describe, and the baseline the
    Qwen-Image 2.1 variant above is a deviation from.
    """
    from thenoise.vae import AutoencoderKLWan22

    vae = new_vae(ctx, "wan22", AutoencoderKLWan22)
    return vae_case(ctx, vae, "wan22", res, op, "48ch/16x rgb, patchify 2")


@fixture("flux", (DECODE,))
def flux_vae(ctx: Ctx, res: Res, op: str) -> Case:
    """The Flux AE, decode only: 16ch at 8x, and no encoder in the engine at all."""
    from thenoise.vae import AutoencoderKLFlux

    vae = new_vae(ctx, "flux", AutoencoderKLFlux)
    return vae_case(ctx, vae, "flux", res, op, "16ch/8x rgb, decoder only")


@fixture("flux2", BOTH)
def flux2_vae(ctx: Ctx, res: Res, op: str) -> Case:
    """The Flux.2 codec: 32ch at 8x packed 2x2 into a 128ch/16x BatchNorm'd latent."""
    from thenoise.vae import AutoencoderKLFlux2

    vae = new_vae(ctx, "flux2", AutoencoderKLFlux2)
    return vae_case(ctx, vae, "flux2", res, op, "128ch/16x packed, bn normalised")


@fixture("mage_flow", BOTH)
def mage_flow_vae(ctx: Ctx, res: Res, op: str) -> Case:
    """Mage-VAE: a one-step flow codec, so both directions are a small DiT."""
    from thenoise.vae import AutoencoderKLMageFlow

    vae = new_vae(ctx, "mage_flow", AutoencoderKLMageFlow)
    return vae_case(ctx, vae, "mage_flow", res, op, "128ch/16x, one-step denoiser")


@fixture("h3_image", BOTH)
def h3_image_vae(ctx: Ctx, res: Res, op: str) -> Case:
    """The H3-Image codec: a conv encoder and a ViT decoder, both run in 256 px tiles.

    ``register_tokens`` and the blocks' layer scales are ``torch.empty`` until a load
    fills them, and uninitialized ones can hold NaN — which would time the NaN rather
    than the codec.
    """
    from thenoise.vae import AutoencoderKLH3Image

    vae = new_vae(ctx, "h3_image", AutoencoderKLH3Image)
    with torch.inference_mode():
        vae.decoder.register_tokens.zero_()
        for block in vae.decoder.transformer_blocks:
            block.scale1.fill_(0.5)
            block.scale2.fill_(0.5)
    return vae_case(ctx, vae, "h3_image", res, op, "24ch/16x rgb, tiled 256px")


@fixture("h3_video", BOTH, temporal=True)
def h3_video_vae(ctx: Ctx, res: Res, op: str, frames: int) -> Case:
    """The H3 clip codec: a causal conv encoder and a ViT decoder, decoded clip by clip.

    The frame count is the axis worth walking here: each clip re-reads its predecessor's
    tail and cross-fades it, so a clip's own pixels are what the peak is made of, and the
    per-megapixel cost at 124 frames is not the 29-frame number times four.

    The same guard as the image codec — ``register_tokens`` and the layer scales are
    ``torch.empty`` until a load fills them.
    """
    from thenoise.vae import AutoencoderKLH3Video

    vae = new_vae(ctx, "h3_video", AutoencoderKLH3Video)
    with torch.inference_mode():
        vae.decoder.register_tokens.zero_()
        for block in vae.decoder.transformer_blocks:
            block.scale1.fill_(0.5)
            block.scale2.fill_(0.5)
    return vae_video_case(ctx, vae, "h3_video", res, frames, op,
                          f"{vae.clip_length}-frame clips, tiled {vae.tile_size}px")


@fixture("h3_sol_video", BOTH, temporal=True)
def h3_sol_video_vae(ctx: Ctx, res: Res, op: str, frames: int) -> Case:
    """The pruned clip codec: the same conv encoder, a windowed ViT decoder that takes the
    whole clip in one pass.

    Walked beside ``h3_video`` rather than instead of it. It has no spatial tiling and no
    temporal overlap, so its cost per frame is the released codec's minus the recompute,
    while its peak is the whole clip's residual rather than one clip's — the two rows say
    what that trade is worth at each rung. Built at the released geometry, so this needs no
    checkpoint; a real run gets whichever decoder the file carries.
    """
    from thenoise.vae import AutoencoderKLH3SolVideo

    # 24 layers is what the released pruned decoder ships with; a loaded file states its own
    # depth off its tensors, and this fixture has no file to state it from.
    vae = new_vae(ctx, "h3_sol_video", AutoencoderKLH3SolVideo, num_layers=24)
    with torch.inference_mode():
        vae.decoder.register_tokens.zero_()
        for block in vae.decoder.blocks:
            block.scale1.fill_(0.5)
            block.scale2.fill_(0.5)
    return vae_video_case(ctx, vae, "h3_sol_video", res, frames, op,
                          f"whole clip, {vae.decoder.window}px windows, "
                          f"{vae.decoder.block}-frame blocks")


# ------------------------------------------------------------------ measurement
@dataclass
class Timing:
    """What one case cost. ``groups`` is the raw evidence behind ``ms`` and ``cov_pct``."""

    ms: float
    cov_pct: float
    groups: list[float]
    peak_gib: float
    peak_res_gib: float
    first_s: float


def measure(run, ctx: Ctx) -> Timing:
    """One untimed call (MIOpen searches a conv algorithm per shape there), ``warmup``
    more, then ``repeats`` x ``iters`` timed."""
    sync = torch.cuda.synchronize if ctx.cuda else (lambda: None)
    with torch.inference_mode():
        t0 = time.perf_counter()
        run()
        sync()
        first_s = time.perf_counter() - t0
        for _ in range(ctx.warmup):
            run()
        sync()
        if ctx.cuda:
            torch.cuda.reset_peak_memory_stats()
        groups = []
        for _ in range(ctx.repeats):
            t0 = time.perf_counter()
            for _ in range(ctx.iters):
                run()
            sync()
            groups.append((time.perf_counter() - t0) * 1000 / ctx.iters)
    groups.sort()
    mean = sum(groups) / len(groups)
    var = sum((g - mean) ** 2 for g in groups) / len(groups)
    peak = torch.cuda.max_memory_allocated() / 2**30 if ctx.cuda else 0.0
    peak_res = torch.cuda.max_memory_reserved() / 2**30 if ctx.cuda else 0.0
    return Timing(groups[len(groups) // 2], 100 * math.sqrt(var) / mean,
                  [round(g, 4) for g in groups], peak, peak_res, first_s)


def watchlist(results: list[dict], cov_warn: float = 1.0, grow_pct: float = 25.0,
              show: int = 5) -> None:
    """Rows worth a second look inside *this* snapshot: an unstable case, and a codec op
    that got dearer per megapixel along its ladder (which needs two rungs to say anything).
    """
    ok = [r for r in results if r["status"] == "ok"]
    noisy = sorted((r for r in ok if r["cov_pct"] > cov_warn), key=lambda r: -r["cov_pct"])
    series: dict[str, list[dict]] = {}
    for r in ok:
        # Frame counts are separate series: cost per megapixel is not flat in frames, so
        # reading 29f into 124f would report the clip ladder as a regression.
        frames = r.get("frames", 1)
        label = f"{r['model']}/{r['op']}" + (f"@{frames}f" if frames > 1 else "")
        series.setdefault(label, []).append(r)
    growing, cheapening = [], 0
    for key, rows in series.items():
        if len(rows) < 2:
            continue
        rows.sort(key=lambda r: r["pixels"])
        over = 100 * (rows[-1]["gib_per_mpx"] / min(r["gib_per_mpx"] for r in rows) - 1)
        if over > grow_pct:
            growing.append((over, key, rows))
        elif 100 * (1 - rows[-1]["gib_per_mpx"]
                    / max(r["gib_per_mpx"] for r in rows)) > grow_pct:
            cheapening += 1
    if not growing and not noisy:
        print(f"\nwatchlist: clean (no codec op ending the ladder over +{grow_pct:.0f}% per Mpx, "
              f"every case under ±{cov_warn}%)")
        return
    print("\nwatchlist")
    for over, key, rows in sorted(growing, key=lambda d: -d[0]):
        track = "  ".join(f"{r['resolution']}:{r['gib_per_mpx']:.2f}" for r in rows)
        print(f"  {key:26s} ends the ladder +{over:3.0f}% per Mpx  {track} GiB/Mpx")
    if cheapening:
        print(f"  {'':26s} ({cheapening} codec op(s) get {grow_pct:.0f}% cheaper per Mpx along "
              f"the ladder instead — normal, fixed weights over more pixels)")
    for r in noisy[:show]:
        print(f"  {'/'.join((r['model'], r['op'])):26s} "
              f"unstable: ±{r['cov_pct']:.1f}% at {r['resolution']}")
    if len(noisy) > show:
        print(f"  {'':26s} (+{len(noisy) - show} more over ±{cov_warn}%)")


def git_info() -> dict:
    def git(*cmd) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True,
                                  timeout=10).stdout.strip()
        except Exception:                                       # noqa: BLE001
            return ""

    return {"sha": git("git", "rev-parse", "HEAD"),
            "describe": git("git", "describe", "--always", "--dirty"),
            "dirty": bool(git("git", "status", "--porcelain"))}


def env_info(device: str) -> dict:
    info = {"python": sys.version.split()[0],
            "torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
            "device": device}
    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["arch"] = getattr(props, "gcnArchName", "") or ""
        info["total_gib"] = round(props.total_memory / 2**30, 1)
    info["vars"] = {k: os.environ[k] for k in BENCH_VARS if k in os.environ}
    return info


def device_slug(info: dict) -> str:
    slug = (info.get("arch") or info.get("gpu") or info["device"]).split("(")[0].strip()
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", slug) or "device"


# -------------------------------------------------------------------------- CLI
def select(models: str) -> list[Fixture]:
    """The fixtures named by the comma-separated filter, matched exactly: a codec name
    that is also another codec's prefix would otherwise decide how many rows a comparison
    has, and silently."""
    wanted = {w.strip() for w in models.split(",") if w.strip()}
    keep = [f for f in FIXTURES if f.model in wanted]
    if not keep:
        raise SystemExit(f"no codec matches {models}\nknown: "
                         f"{', '.join(f.model for f in FIXTURES)}")
    return keep


def case_list(fixtures: list[Fixture], ladder: list[Res], ops: tuple[str, ...],
              frames: tuple[int, ...] = (1,)):
    """Canonical order: every codec at one rung, then the next rung, encode first.

    Rungs go up by pixel count, so the ladder reads as one machine getting hotter rather
    than as three unrelated tables. The frame axis is inner, so a codec's frames sit
    together within a rung; and it is an axis only where a codec moves a clip, which is
    why a still codec appears once per rung however many frames were asked for. A codec with no
    spatial axis at all appears once, at the lowest rung, since every rung is the same case.
    """
    return [(f, res, op, n) for res in ladder for f in fixtures
            if f.spatial or res == ladder[0] for op in f.ops
            if op in ops for n in (frames if f.temporal else (1,))]


def main() -> None:
    # The ladder hands H3's compiled regions a new shape guard per rung and frame
    # count; past the default limit Dynamo would fall back to eager mid-snapshot
    # without the row saying so (block_bench raises it for the same reason).
    torch._dynamo.config.recompile_limit = 256
    ap = argparse.ArgumentParser(
        description="Snapshot the cost of every VAE codec.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="codecs: " + ", ".join(f.model for f in FIXTURES))
    ap.add_argument("--models", help="comma-separated codec filter, matched exactly, "
                                     "e.g. flux2,qwen_image21")
    ap.add_argument("--res", default=DEFAULT_RES,
                    help="pixel ladder as WxH (bare N = square), default %(default)s")
    ap.add_argument("--frames", default="1",
                    help="frame counts for the temporal codecs, crossed with the ladder "
                         "(default %(default)s)")
    ap.add_argument("--ops", default=",".join(OPS),
                    help="comma-separated subset of encode,decode,features")
    ap.add_argument("--dtype", default="auto", choices=sorted(DTYPES),
                    help="compute dtype; auto leaves each codec in its own "
                         "(default %(default)s)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iters", type=int, default=1, help="timed calls per group")
    ap.add_argument("--repeats", type=int, default=3, help="groups per case (median reported)")
    ap.add_argument("--warmup", type=int, default=1, help="calls after the untimed one")
    ap.add_argument("--out", help="JSON snapshot path (default bench-scripts/snapshots/"
                                  "vae-<device>-<timestamp>.json)")
    ap.add_argument("--list", action="store_true", help="print the case matrix and exit")
    args = ap.parse_args()

    ladder = sorted((Res.parse(r) for r in args.res.split(",") if r.strip()),
                    key=lambda r: (r.mpx, r.w, r.h))
    ops = tuple(o.strip() for o in args.ops.split(",") if o.strip())
    try:
        counts = tuple(int(n) for n in args.frames.split(",") if n.strip())
    except ValueError:
        raise SystemExit(f"--frames wants frame counts, got {args.frames!r}")
    if not ladder or not counts or any(n < 1 for n in counts) \
            or any(o not in OPS for o in ops) or args.repeats < 1 or args.iters < 1:
        raise SystemExit(f"--res must not be empty, --frames must hold positive counts "
                         f"and --ops must be from {','.join(OPS)}")
    fixtures = select(args.models) if args.models else list(FIXTURES)
    cases = case_list(fixtures, ladder, ops, counts)
    if args.list:
        print("\n".join(f"{f.model}/{op}@{res}" + (f"@{n}f" if n > 1 else "")
                        for f, res, op, n in cases))
        print(f"\n{len(cases)} cases: {len(fixtures)} codecs x {len(ladder)} rungs "
              f"x ops {','.join(ops)}, frame counts {args.frames} on the temporal codecs")
        return
    if not cases:
        raise SystemExit("nothing selected: no listed codec runs the ops you asked for")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no cuda/rocm device visible — run this on the GPU box")
    ctx = Ctx(device=args.device, warmup=args.warmup, iters=args.iters,
              repeats=args.repeats, dtype=DTYPES[args.dtype])

    # Codecs with trunk-style attention (H3) consult the per-device kernel answers a
    # server load writes eagerly (models/base.py), and the read is trace-time: a
    # compiled region that finds the device unanswered keeps the exact path for the
    # life of its graph. Ask once, here, so the cases measure the availability the
    # server would have had.
    from thenoise.utils.attention import resolve_attention_kernels
    from thenoise.utils.optimizations import INT8_ATTENTION, set_run
    # The snapshot policy, pinned so no drift in the engine's default list can move
    # these numbers: quantized attention on, nothing else.
    set_run((INT8_ATTENTION,))
    resolve_attention_kernels(args.device)

    env = env_info(args.device)
    print(f"{env.get('gpu', args.device)} | torch {torch.__version__} | hip {env.get('hip')}")
    asked = "auto (each codec's own compute_dtype)" if args.dtype == "auto" else args.dtype
    print(f"{asked} | batch 1 | ladder {', '.join(map(str, ladder))} | frames "
          f"{', '.join(map(str, counts))} | ops "
          f"{','.join(ops)} | warmup {ctx.warmup} + {ctx.repeats}x{ctx.iters} timed "
          f"| {len(cases)} cases")

    results, failed, last_res, case = [], 0, None, None
    started = time.perf_counter()
    for f, res, op, n in cases:
        if (res, n) != last_res:
            print(f"\n=== {res}" + (f" · {n}f" if n > 1 else "")
                  + f" ({res.mpx * n:.1f} Mpx) ===")
            print(f"  {'codec/op':26s} {'dt':>4s} {'latent':>13s} {'ms':>9s} {'±%':>5s} "
                  f"{'Mpx/s':>7s} {'GiB/Mpx':>7s} {'GiB':>6s} {'act':>6s} {'resv':>6s} {'1st':>6s}")
            last_res = (res, n)
        label = f"{f.model}/{op}"
        entry = {"key": f"{label}@{res}" + (f"@{n}f" if n > 1 else ""),
                 "model": f.model, "op": op, "frames": n,
                 "resolution": str(res), "width": res.w, "height": res.h,
                 "pixels": res.w * res.h}
        # The first call of a case is untimed but slow (MIOpen searches a conv
        # algorithm per shape): print the row label first so a long search is visibly
        # progress rather than a hang.
        print(f"  {label:26s}", end="", flush=True)
        try:
            case = (f.build(ctx, res, op, frames=n) if f.temporal
                    else f.build(ctx, res, op))
            tim = measure(case.run, ctx)
            mpx = case.mpx / (tim.ms / 1000)
            gib_mpx = tim.peak_gib / case.mpx
            print(f" {DTYPE_SLUG[case.dtype]:>4s} {case.latent:>13s} {tim.ms:9.1f} "
                  f"{tim.cov_pct:5.1f} {mpx:7.2f} {gib_mpx:7.2f} "
                  f"{tim.peak_gib:6.2f} {max(tim.peak_gib - case.weights_gib, 0.0):6.2f} "
                  f"{tim.peak_res_gib:6.2f} {tim.first_s:6.1f}",
                  flush=True)
            entry.update({"status": "ok", "latent": case.latent,
                          "dtype": DTYPE_SLUG[case.dtype],
                          "ms": round(tim.ms, 4), "cov_pct": round(tim.cov_pct, 3),
                          "groups": tim.groups, "first_s": round(tim.first_s, 2),
                          "mpx_per_s": round(mpx, 4),
                          "gib_per_mpx": round(gib_mpx, 4),
                          "peak_gib": round(tim.peak_gib, 3),
                          "weights_gib": round(case.weights_gib, 3),
                          "act_gib": round(max(tim.peak_gib - case.weights_gib, 0.0), 3),
                          "peak_reserved_gib": round(tim.peak_res_gib, 3),
                          "detail": case.detail})
        except Exception as exc:                                # noqa: BLE001
            print(f" {'-':>4s} {'FAILED':>13s}  {type(exc).__name__}: {str(exc)[:100]}",
                  flush=True)
            entry.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            failed += 1
        entry["t_s"] = round(time.perf_counter() - started, 1)   # drift is not a shape
        results.append(entry)
        case = None
        gc.collect()
        if ctx.cuda:
            torch.cuda.empty_cache()

    watchlist(results)

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots",
                                   f"vae-{device_slug(env)}-{time.strftime('%Y%m%d-%H%M')}.json")
    snapshot = {
        "tool": "vae_bench",
        "schema": SCHEMA,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - started, 1),
        "git": git_info(),
        "env": env,
        "protocol": {"dtype": args.dtype, "batch": 1, "grad": False,
                     "compile": "per codec: h3 ships @torch.compile(fullgraph=True) "
                                "regions, the rest eager; recompile_limit 256",
                     "resolutions": [str(r) for r in ladder], "ops": list(ops),
                    "frames": list(counts),
                     "warmup": ctx.warmup, "iters": ctx.iters, "repeats": ctx.repeats,
                     "order": "pixel count ascending, codecs in registry order, "
                              "encode before decode"},
        "cases": results,
    }
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(snapshot, fh, indent=2)
        fh.write("\n")
    print(f"\nwrote {out}  ({len(results) - failed}/{len(results)} cases ok, "
          f"{time.perf_counter() - started:.0f} s)")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

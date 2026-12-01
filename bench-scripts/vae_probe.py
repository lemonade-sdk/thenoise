#!/usr/bin/env python
"""Arms on the two 3D video codecs: what a fused conv is worth inside a real block.

``vae_bench.py`` is the camera and has no row for either of these codecs; this is the lab, in
the sense of ``block_probe.py``. One codec, several arms, timed on the codec's own module tree
with its norms, shortcuts, rearranges, attention and driver loops attached. Nothing here times
a convolution on its own: at the shapes a video codec runs -- a few frames wide, thousands of
pixels tall, a cache handed from one call to the next -- an isolated op has measured nothing
like the block containing it.

An arm is a patch over the codec's convolution class, so the block under test is the shipped
one. The fused ops are reached through the backend the registry picks for their shape rather
than through the public wrapper, and the run ends by saying which backend that was: kitchen
declines a call it does not want and runs torch, whose ``fp16_conv3d`` is a conv plus a layout
copy, so a silent fallback measures neither the kernel nor the codec. Read that line before
believing any gain or loss in the table above it.

Both codecs normalize per pixel across channels, which is not what kitchen's GroupNorm epilogue
computes, so no kernel that exists today folds their norm: an arm gets the fused pad and the
conv, and the norm stays eager. For LTX the norm's own reduction is done in FP32 by every arm,
because squaring in FP16 overflows at the decoder's finest level and turns activations into
silent zeros -- a broken codec is not a baseline.

    MIOPEN_FIND_MODE=FAST .venv/bin/python bench-scripts/vae_probe.py wan21 \\
        --res 480x832 --frames 17
    MIOPEN_FIND_MODE=FAST .venv/bin/python bench-scripts/vae_probe.py ltx \\
        --res 512x768 --frames 33 --dtype fp16

``--blocks`` attributes one run to the codec's own blocks and prints the shape each one
receives, which is how a driver loop's real call sizes get known rather than assumed;
``--ranges`` prints the largest |value| leaving each block against FP16's 65 504.
``--op encode`` walks the other direction, ``--input smooth`` feeds it a 1/f field instead of
white noise, and ``--checkpoint`` loads real weights instead of seeded ones. The two codecs
stream differently -- Wan emits one pixel frame per latent frame, LTX takes the whole clip at
once -- so peak memory is a result here rather than a knob.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable

import torch
from comfy_kitchen.registry import registry
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thenoise.vae.fused import kernel_weight  # noqa: E402
from vae_bench import Ctx, Res, env_info, measure  # noqa: E402

FP16_MAX = 65504.0
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


# ------------------------------------------------------------------------------- builders

def build_wan21(device: str, dtype, checkpoint):
    """The 16-channel Wan 2.1 codec: ``wan_video.py``'s 3D tree, FP16 by its own config."""
    from thenoise.vae.wan_video import (AutoencoderKLWanVideo, _comfy_vae_config,
                                        _wan21_vae_config, load_wan_video_vae)

    if checkpoint:
        return load_wan_video_vae(checkpoint, device, dtype)
    config = _comfy_vae_config(_wan21_vae_config())
    torch.manual_seed(0)
    with torch.device(device):
        vae = AutoencoderKLWanVideo(config).to(dtype or config.compute_dtype).eval()
    return vae.requires_grad_(False)


def build_flux2d(device: str, dtype, checkpoint):
    """The Flux.2 codec at its own defaults, fused the way the engine builds it."""
    from thenoise.vae import AutoencoderKLFlux2

    torch.manual_seed(0)
    with torch.device(device):
        vae = AutoencoderKLFlux2(fused=True).to(dtype or torch.float16).eval()
    return vae.requires_grad_(False)


def build_ltx(device: str, dtype, checkpoint):
    """The released LTX video geometry, which is ``LTXVideoVAE``'s own defaults.

    A checkpoint is read for the codec's tensors alone -- the transformer shipped beside them
    is 20 GB nobody needs here. Both layouts the files come in are accepted: inside a full
    checkpoint the keys carry a ``vae.`` prefix and the engine's splitter finds them, and a
    standalone VAE file starts at ``encoder.``/``decoder.``, which is the same remap without
    the prefix.
    """
    from thenoise.dit.ltx_video.keys import map_component, split_ltx_key
    from thenoise.vae.ltx_video import LTXVideoVAE

    torch.manual_seed(0)
    vae = LTXVideoVAE().to(device=device, dtype=dtype or torch.bfloat16).eval()
    if checkpoint:
        from safetensors import safe_open

        state = {}
        with safe_open(checkpoint, framework="pt") as handle:
            for raw in handle.keys():
                part = split_ltx_key(raw)
                target = None
                if part and part[0] == "vae":
                    target = map_component("vae", part[1])
                elif raw.startswith(("encoder.", "decoder.", "per_channel_statistics.")):
                    target = map_component("vae", raw)
                if target:
                    state[target] = handle.get_tensor(raw)
        result = vae.load_state_dict({k: v.to(vae.dtype) for k, v in state.items()},
                                     strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise SystemExit(
                f"LTX VAE load mismatch: {len(result.missing_keys)} missing "
                f"{result.missing_keys[:3]}, {len(result.unexpected_keys)} unexpected "
                f"{result.unexpected_keys[:3]}")
    return vae.requires_grad_(False)


@dataclass(frozen=True)
class Codec:
    name: str
    build: Callable
    block_classes: tuple[str, ...]      # the classes worth attributing per block
    spatial: Callable                   # pixels per latent cell, off the codec itself
    latent: Callable                    # (vae, res, frames) -> what a decode is given
    ops: tuple[str, str]                # encode, decode
    temporal: int                       # pixel frames per latent frame
    note: str
    pixel_channels: int = 3


CODECS = {
    "wan21": Codec(
        "wan21", build_wan21,
        # _RMSNorm is hooked inside _ResidualBlock on purpose: whether the norm is cheap is a
        # property of the layout the previous conv left behind, and only a nested hook sees both.
        ("_ResidualBlock", "_Resample", "_AttentionBlock", "_RMSNorm", "_DupUp3D", "_MidBlock"),
        lambda vae: vae.spatial_compression,
        lambda vae, res, frames: torch.randn(
            (1, vae.z_dim, 1 + (frames - 1) // vae.temporal_compression,
             res.h // vae.spatial_compression, res.w // vae.spatial_compression),
            device=next(vae.parameters()).device, dtype=torch.float32).to(vae.dtype),
        ("encode_pixels_to_latents", "decode_to_pixels"), 4,
        "Wan 2.1 16ch, causal, one pixel frame per latent frame"),
    "flux2d": Codec(
        "flux2d", build_flux2d, ("_ResnetBlock", "_AttnBlock"),
        lambda vae: vae.spatial_compression,
        lambda vae, res, frames: torch.randn(
            (1, vae.z_dim, res.h // vae.spatial_compression,
             res.w // vae.spatial_compression),
            device=next(vae.parameters()).device, dtype=torch.float32).to(vae.dtype),
        ("encode_pixels_to_latents", "decode_to_pixels"), 1,
        "control: the 2D codec the engine ships fused, kitchen conv and all"),
    "ltx": Codec(
        "ltx", build_ltx, ("_Resnet", "_Downsample", "_Upsample"),
        lambda vae: vae.spatial_compression_ratio,
        lambda vae, res, frames: torch.randn(
            (1, vae.latent_channels, 1 + (frames - 1) // vae.temporal_compression_ratio,
             res.h // vae.spatial_compression_ratio,
             res.w // vae.spatial_compression_ratio),
            device=next(vae.parameters()).device, dtype=torch.float32).to(vae.dtype),
        ("encode_pixels_to_latents", "decode_to_pixels"), 8,
        "LTX 2.5, non-causal decoder, whole clip in one call"),
}


# ----------------------------------------------------------------------------------- arms

#: Backend per (op, shape). Kitchen declines a call it does not want and runs torch instead,
#: and torch's ``fp16_conv3d`` is a conv plus a layout copy, so a run that fell back quietly
#: measures neither the kernel nor the codec. Asking every call would answer that exactly at
#: the cost of a constraint scan per convolution, so a shape is asked once and remembered.
implementations: dict = {}
declined: dict = {}


def _backend(op: str, key, kwargs) -> str:
    """``hip`` when the fused kernel takes this op at this shape, ``torch`` when it declines."""
    impl = implementations.get((op, key))
    if impl is None:
        impl = registry.get_implementation(op, kwargs=kwargs)
        implementations[(op, key)] = impl
        name = "hip" if impl.__module__.endswith(".hip") else "torch"
        if name != "hip":
            declined.setdefault((op, name), []).append(key)
        return name
    return "hip" if impl.__module__.endswith(".hip") else "torch"


def backend_report() -> str:
    if shipped:
        return "  ".join(f"{name} {n}" for name, n in sorted(shipped.items()))  # calls
    if not implementations:
        return "no fused op ran"
    shapes: dict = {}
    # Keyed by shape, so the count is shapes the kernel was asked about, not calls.
    for (op, key), impl in implementations.items():
        short = ("pad" if op.startswith("group") else "conv")
        shapes.setdefault(short, Counter())[
            "hip" if impl.__module__.endswith(".hip") else "torch"] += 1
    note = "  ".join(f"{short} shapes " + "/".join(f"{b} {n}" for b, n in sorted(back.items(),
                                 key=lambda bn: bn[0] != "hip"))
                     for short, back in sorted(shapes.items()))
    for (op, name), keys in sorted(declined.items()):
        note += (f"\n  {op} fell to {name} at {len(keys)} shape(s), e.g. {keys[0]}"
                 " -- that part of the run measured torch")
    return note


def _kernel_args(conv):
    """This conv's weight and bias in the form the kitchen conv requires, weight remembered.

    Its constraints are FP16 tensors and nothing else, so a BF16 codec's bias would move the
    call to the eager backend unnoticed.
    """
    key = (conv.weight.dtype, conv.weight.device)
    weight = getattr(conv, "_probe_weight", None)
    if getattr(conv, "_probe_key", None) != key:
        weight = conv.weight.to(torch.float16).contiguous(
            memory_format=torch.channels_last_3d)
        conv._probe_weight, conv._probe_key = weight, key
    bias = None if conv.bias is None else conv.bias.to(torch.float16)
    return weight, bias


def _conv5(x, weight_or_conv, stride, bias=None, residual=None):
    """The kitchen conv over a pre-padded tensor, given a module or a ready 5D weight."""
    if isinstance(weight_or_conv, torch.Tensor):
        weight = weight_or_conv
    else:
        weight, bias = _kernel_args(weight_or_conv)
    stride = tuple(stride)
    key = (tuple(x.shape), tuple(weight.shape), stride, residual is not None)
    if _backend("fp16_conv3d", key, {"x": x, "weight": kernel_weight(weight), "bias": bias,
                                     "residual": residual, "stride": list(stride)}) == "hip":
        return implementations[("fp16_conv3d", key)](x, kernel_weight(weight), bias,
                                                     residual, list(stride))
    out = F.conv3d(x, weight, bias, stride=stride)
    return out if residual is None else out + residual


def _pad(x, pad, zero):
    """Pad and nothing else: the fused epilogue's ``weight=None`` mode, which emits
    channels-last, so the conv that follows needs no transpose."""
    pad = tuple(pad)
    key = (tuple(x.shape), pad, zero)
    kwargs = {"x": x, "weight": None, "bias": None, "num_groups": 1, "eps": 0.0,
              "pad": pad, "silu": False, "zero_pad": zero, "out": None, "stats": None}
    if _backend("group_norm_silu_pad3d", key, kwargs) == "hip":
        return implementations[("group_norm_silu_pad3d", key)](**kwargs)
    return F.pad(x, (*pad[:4], pad[4], 0))


def wan_arms():
    def cached_front(self, x, cache_x):
        pad = list(self._causal_padding)
        if cache_x is not None and pad[4]:
            x = torch.cat((cache_x.to(x.device), x), dim=2)
            pad[4] -= cache_x.shape[2]
        return x, pad

    def eager(self, x, cache_x=None):
        x, pad = cached_front(self, x, cache_x)
        return F.conv3d(F.pad(x, pad), self.weight, self.bias, self.stride)

    def fused(self, x, cache_x=None):
        x, pad = cached_front(self, x, cache_x)
        if any(pad):
            x = _pad(x.to(torch.float16), pad[:5], True)
        return _conv5(x, self, self.stride)

    def fused_local(self, x, cache_x=None):
        """The fused conv, handed back in NCHW so nothing downstream notices.

        The block sweep says the kernel wins at every level and every temporal extent, while the
        whole decode loses -- and the difference is what the layout does to the ops in between.
        ``_Resample`` reshapes a permuted video into ``b*t`` frames, ``_DupUp3D`` scatters into
        a strided view and ``unpatchify`` permutes again: each of those copies a channels-last
        tensor it would have read as a view. This arm keeps the win and pays for the layout on
        the way out, so its gap to ``fused`` is what a channels-last port of the codec would
        be worth, and its gap to ``eager`` says whether there is anything to port toward.
        """
        x, pad = cached_front(self, x, cache_x)
        if any(pad):
            x = _pad(x.to(torch.float16), pad[:5], True)
        return _conv5(x, self, self.stride).contiguous()

    def conv_only(self, x, cache_x=None):
        """The fused conv on torch's own pad: which half of the pair is the one that pays.

        A channels-last MIOpen conv costs about three times the same conv in NCHW, so this is
        not the two halves added up -- it says what the kernel is worth when the layout it
        wants is handed to it for free.
        """
        x, pad = cached_front(self, x, cache_x)
        x = F.pad(x, pad).contiguous(memory_format=torch.channels_last_3d)
        return _conv5(x, self, self.stride)

    def pad_only(self, x, cache_x=None):
        """The fused pad with MIOpen's conv, which prices the layout, not the pad.

        The pad emits channels-last and MIOpen takes a channels-last conv at about three times
        the same conv in NCHW, so a loss here is the one-way door rather than a verdict on the
        kernel. It is the control that says a fused pad is only worth taking with the conv.
        """
        x, pad = cached_front(self, x, cache_x)
        if any(pad):
            x = _pad(x, pad[:5], True)
        return F.conv3d(x, self.weight, self.bias, self.stride)

    def fused_taps(self, x, cache_x=None):
        """One temporal kernel as its taps, each a per-frame conv the kernel is shaped for.

        ``conv3d`` with a ``3x3x3`` weight is the sum of three ``1x3x3`` convolutions over
        sliding frame slices, exactly and at the same MAC count, and ``1x3x3`` is the problem
        :mod:`thenoise.vae.fused` already hands this kernel -- every conv the 2D codecs run goes
        through it with a ``[K,C,1,3,3]`` weight. So if this wins where ``fused`` loses, the
        temporal axis of the weight is the thing the WMMA tile does not want, and the answer is
        decomposition rather than a slower codec. It costs two extra reads and writes of the
        accumulator, which is what the residual argument pays for.
        """
        x, pad = cached_front(self, x, cache_x)
        if any(pad):
            x = _pad(x.to(torch.float16), pad[:5], True)
        taps, stride_t = self.weight.shape[2], self.stride[0]
        key = (self.weight.dtype, self.weight.device)
        weight = getattr(self, "_probe_taps", None)
        if weight is None or getattr(self, "_probe_key", None) != key:
            weight = [self.weight[:, :, t:t + 1].contiguous(
                memory_format=torch.channels_last_3d) for t in range(taps)]
            self._probe_taps, self._probe_key = weight, key
        bias = None if self.bias is None else self.bias.to(torch.float16)
        frames = (x.shape[2] - taps) // stride_t + 1
        acc = None
        for t in range(taps):
            # The decimation is the slice's job, so the conv that follows strides space only.
            tap = x[:, :, t::stride_t][:, :, :frames]
            acc = _conv5(tap, weight[t], (1, *self.stride[1:]),
                         bias=bias if t == 0 else None, residual=acc)
        return acc

    return {"eager": {"_CausalConv3D": eager}, "fused": {"_CausalConv3D": fused},
            "fused_local": {"_CausalConv3D": fused_local},
            "fused_taps": {"_CausalConv3D": fused_taps},
            "conv_only": {"_CausalConv3D": conv_only},
            "pad_only": {"_CausalConv3D": pad_only}}


def ltx_arms():
    def norm_fp32(self, x):
        """The pixel RMS reduction in FP32, the division still in the codec's dtype.

        Every arm carries it: ``x.square()`` in FP16 overflows once a channel value passes
        ~256, which the released decoder does at its finest level, and the quotient becomes a
        silent zero. Without it an FP16 arm measures a broken codec.
        """
        scale = x.float().square().mean(dim=1, keepdim=True).add_(1e-8).sqrt_().to(x.dtype)
        return x / scale

    def prep(self, x, causal):
        """The codec's own temporal padding: repeat the end frame(s), which is not zeros."""
        n = self.kernel_size[0] - 1
        if causal:
            return torch.cat((x[:, :, :1].expand(-1, -1, n, -1, -1), x), dim=2)
        r = n // 2
        return torch.cat((x[:, :, :1].expand(-1, -1, r, -1, -1), x,
                          x[:, :, -1:].expand(-1, -1, r, -1, -1)), dim=2)

    def eager(self, x, *, causal=True):
        return self.conv(prep(self, x, causal))

    def cl_torch(self, x, *, causal=True):
        """Control: same conv, same math, channels-last storage on the way in."""
        return self.conv(prep(self, x, causal).contiguous(
            memory_format=torch.channels_last_3d))

    def fused(self, x, *, causal=True):
        want = x.dtype
        y = _pad(prep(self, x, causal).to(torch.float16), (1, 1, 1, 1, 0), True)
        return _conv5(y, self.conv, self.conv.stride).to(want)

    def conv_only(self, x, *, causal=True):
        want = x.dtype
        y = F.pad(prep(self, x, causal), (1, 1, 1, 1, 0, 0)).contiguous(
            memory_format=torch.channels_last_3d).to(torch.float16)
        return _conv5(y, self.conv, self.conv.stride).to(want)

    def pad_only(self, x, *, causal=True):
        # No self.conv here: it pads, and the fused pad already did, so it would pad twice.
        return F.conv3d(_pad(prep(self, x, causal), (1, 1, 1, 1, 0), True),
                        self.conv.weight, self.conv.bias, tuple(self.conv.stride))

    return {"eager": {"_Conv3d": eager, "_PixelNorm": norm_fp32},
            "cl_torch": {"_Conv3d": cl_torch, "_PixelNorm": norm_fp32},
            "fused": {"_Conv3d": fused, "_PixelNorm": norm_fp32},
            "conv_only": {"_Conv3d": conv_only, "_PixelNorm": norm_fp32},
            "pad_only": {"_Conv3d": pad_only, "_PixelNorm": norm_fp32}}


def flux2d_arms():
    """The 2D codec the engine already ships fused, as the control on the kernel itself.

    ``flux`` and ``flux2`` walk :func:`thenoise.vae.fused.strip_conv`, which hands the same
    ``fp16_conv3d`` a ``[K,C,1,3,3]`` weight and lets it write a row strip with ``out=``. Wan
    2.1 is that architecture with a real temporal kernel, so this arm pair says whether a loss
    belongs to the kernel at all or to the third axis of the weight. Declining
    ``_conv_weight`` is the codec's own switch -- it is what a non-ROCm build does -- so the
    comparison is the shipped walk with one kernel replaced, not a reimplementation.
    """
    from thenoise.vae import fused

    def counted_fused(weight, x):
        out = counted_fused.real(weight, x)
        shipped["kitchen conv" if out.ndim == 5 else "MIOpen conv"] += 1
        return out

    counted_fused.real = fused._conv_weight

    def miopen_conv(weight, x):
        shipped["MIOpen conv"] += 1
        return weight

    return {"fused": {"thenoise.vae.fused:_conv_weight": counted_fused},
            "miopen_conv": {"thenoise.vae.fused:_conv_weight": miopen_conv}}


#: Convs the codec's own walk sent to each backend, for the arms that patch nothing of theirs.
shipped: Counter = Counter()

ARM_SETS = {"wan21": ("thenoise.vae.wan_video", wan_arms),
            "ltx": ("thenoise.vae.ltx_video", ltx_arms),
            "flux2d": ("thenoise.vae.flux2", flux2d_arms)}


@contextlib.contextmanager
def arm(codec: Codec, name: str):
    """Install an arm. A key is a class in the codec's module, or ``module:attribute`` for a
    function the codec's own walk calls -- which is how a shipped fused path gets switched off
    from the inside rather than reimplemented here."""
    module_name, builder = ARM_SETS[codec.name]
    chosen = builder()[name]
    module = importlib.import_module(module_name)
    originals: dict = {}
    for key, function in chosen.items():
        if ":" in key:
            holder_name, _, attribute = key.partition(":")
            holder: object = importlib.import_module(holder_name)
        else:
            holder, attribute = getattr(module, key), "forward"
        originals[key] = (holder, attribute, getattr(holder, attribute))
        setattr(holder, attribute, function)
    try:
        yield
    finally:
        for holder, attribute, original in originals.values():
            setattr(holder, attribute, original)


# --------------------------------------------------------------------- block attribution

@dataclass
class Blocks:
    """One pass of hooks over the codec's own block classes: time in, or dynamic range out."""

    mode: str                                   # "time" or "range"
    peak: dict = field(default_factory=dict)
    times: dict = field(default_factory=dict)
    calls: dict = field(default_factory=dict)
    live: list = field(default_factory=list)
    handles: list = field(default_factory=list)
    collecting: bool = False

    @classmethod
    def attach(cls, vae, block_classes, mode: str):
        """Hooks on the codec's own blocks. The two modes cannot share a pass.

        Time needs a pair of events, and a forward hook alone is useless for it: by the time
        it runs the block's work is already enqueued, so two events recorded there measure the
        gap between recording them. Hence the pre hook, and the pairing -- which assumes the
        hooked blocks do not nest, which they do not: the classes are the level below the
        stage, not the stage.
        """
        self = cls(mode=mode)
        labels = {id(m): name for name, m in vae.named_modules()}
        starts: dict = {}

        def pre(module, args):
            if self.collecting and mode == "time":
                event = torch.cuda.Event(True)
                event.record()
                starts[id(module)] = event

        def post(module, inputs, output):
            if not self.collecting or not isinstance(output, torch.Tensor):
                return
            key = (labels.get(id(module), "?"), tuple(output.shape))
            if mode == "range":
                self.peak[key] = max(self.peak.get(key, 0.0),
                                     output.abs().amax().float().item())
            else:
                start = starts.pop(id(module), None)
                if start is not None:
                    stop = torch.cuda.Event(True)
                    stop.record()
                    self.live.append((key, start, stop))

        for name, module in vae.named_modules():
            if type(module).__name__ in block_classes:
                self.handles.append(module.register_forward_pre_hook(pre))
                self.handles.append(module.register_forward_hook(post))
        return self

    def __enter__(self):
        self.collecting = True
        return self

    def __exit__(self, *exc):
        self.collecting = False
        torch.cuda.synchronize()
        for key, start, stop in self.live:
            self.times[key] = self.times.get(key, 0.0) + start.elapsed_time(stop)
            self.calls[key] = self.calls.get(key, 0) + 1
        self.live.clear()
        for handle in self.handles:
            handle.remove()
        return False


def measure_arms(run, ctx: Ctx, names: list[str], codec: Codec) -> dict:
    """Time the arms alternately, one group each per repeat, and answer in pairs.

    An arm timed to completion and then another is timed on a warmer GPU and a pool the first
    left behind, and on a unified-memory APU that is worth several percent: two runs of one arm
    have disagreed by 4% while each run's own spread was 1%. Alternating gives every arm the
    same drift, and the paired difference — this arm against the first arm in the same repeat —
    is the only number that drift cancels out of. The groups are printed as well, because a
    paired gain inside a spread as wide as itself is not a gain.
    """
    sync = torch.cuda.synchronize if ctx.cuda else (lambda: None)
    groups: dict = {name: [] for name in names}
    peaks: dict = {name: 0.0 for name in names}
    dropped = {name: False for name in names}
    with torch.no_grad():
        for name in names:                       # MIOpen finds its algorithm per shape here
            with arm(codec, name):
                run()
            if ctx.cuda:
                sync()
                torch.cuda.empty_cache()
        for _ in range(max(1, ctx.repeats)):
            for name in list(names):
                if ctx.cuda:
                    torch.cuda.reset_peak_memory_stats()
                try:
                    with arm(codec, name):
                        t0 = perf_counter()
                        run()
                        sync()
                except torch.cuda.OutOfMemoryError:
                    dropped[name] = True
                    names.remove(name)
                    continue
                groups[name].append((perf_counter() - t0) * 1000)
                if ctx.cuda:
                    peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated() / 2**30)
            if ctx.cuda:
                torch.cuda.empty_cache()

    out: dict = {}
    for name in names:
        got = sorted(groups[name])
        mean = sum(got) / len(got)
        cov = 100 * (sum((g - mean) ** 2 for g in got) / len(got)) ** 0.5 / mean
        pair = [100 * (1 - a / b) for a, b in zip(groups[name], groups[names[0]])]
        pm = sum(pair) / len(pair)
        out[name] = dict(median=got[len(got) // 2], lo=got[0], hi=got[-1], cov=cov,
                         peak=peaks[name], paired=pm, dev=(max(pair) - min(pair)) / 2,
                         dropped=dropped[name])
    for name in names:
        if dropped[name]:
            out[name].update(median=0.0, lo=0.0, hi=0.0, cov=0.0, peak=0.0, paired=0.0, dev=0.0)
    return out


def report_blocks(passes: dict, results: dict) -> None:
    """The codec's blocks, every timed arm side by side. A conv win that does not appear here
    has been paid for somewhere between the convs, and that is where to look next.
    """
    named = list(passes)
    keys = sorted({k for b in passes.values() for k in b.times},
                  key=lambda k: -max(b.times.get(k, 0.0) for b in passes.values()))
    print(f"\n  {'block':<38} {'out':>20} " + " ".join(f"{n:>16}" for n in named))
    print("  attributed " + "   ".join(
        f"{n}: {sum(b.times.values()):.0f} ms of {results[n]['median']:.0f} wall"
        for n, b in passes.items() if n in results))
    for label, shape in keys[:26]:
        cells = []
        for n in named:
            ms = passes[n].times.get((label, shape))
            if ms is None:
                cells.append(f"{'-':>16}")
                continue
            other = passes[named[0]].times.get((label, shape), ms)
            gain = 100 * (1 - ms / other) if other else 0.0
            cells.append(f"{ms:7.1f} {gain:+7.1f}%" if n != named[0] else f"{ms:7.1f} ms")
        print(f"  {label:<38} {str(shape):>20} " + " ".join(cells))


def report_ranges(blocks: Blocks) -> None:
    print(f"\nrange leaving each block (FP16 saturates at {FP16_MAX:g})")
    print(f"  {'block':<40} {'out':>20} {'max|x|':>10} {'x to FP16 max':>14}")
    for (label, shape), peak in sorted(blocks.peak.items(), key=lambda kv: -kv[1])[:20]:
        headroom = "inf" if peak == 0 else f"{FP16_MAX / peak:.0f}x"
        print(f"  {label:<40} {str(shape):>20} {peak:10.2f} {headroom:>14}")


def sweep(codec: Codec, ctx: Ctx, args, res: Res, wanted: list[str]) -> None:
    """The codec's own residual block, at its own levels, against temporal extent.

    Widths come from the same expression ``_Decoder3D`` builds itself and spatial follows the
    stage upsampling. Only the block runs, because the question is not what the driver costs
    but whether the kernel wants a third axis at all -- and if it does not even here, no amount
    of batching in the engine makes it so.
    """
    if codec.name == "ltx":
        return sweep_ltx(codec, ctx, args, res, wanted)
    if codec.name != "wan21":
        raise SystemExit("--sweep is implemented for wan21 and ltx")
    from thenoise.vae.wan_video import _ResidualBlock, _wan21_vae_config

    config = _wan21_vae_config()
    mult = list(config["dim_mult"])
    dims = [config["decoder_base_dim"] * v for v in [mult[-1], *mult[::-1]]]
    counts = [int(t) for t in args.sweep.split(",")]
    print(f"\nwan21 residual block at {res.w}x{res.h}, one row per arm, ms per block call")
    for level in range(len(mult)):
        cin, cout = dims[level], dims[level + 1]
        h = res.h // 2 ** (len(mult) - 1 - level)
        w = res.w // 2 ** (len(mult) - 1 - level)
        block = _ResidualBlock(cin, cout, 0.0).to(device=args.device,
                                                 dtype=torch.float16)
        block.eval().requires_grad_(False)
        print(f"\n  level {level}: {cin} -> {cout} channels at {h}x{w}")
        best: dict = {}
        for name in wanted:
            cells = []
            for t in counts:
                x = torch.randn((1, cin, t, h, w), device=args.device, dtype=torch.float16)
                with torch.no_grad(), arm(codec, name):
                    ms = measure(lambda: block(x, None, None), ctx).ms
                best.setdefault(t, ms)
                gain = 100 * (1 - ms / best[t])
                cells.append(f"T={t}: {ms:6.1f} ms {gain:+6.1f}%")
            print(f"    {name:<14} " + "   ".join(cells))


def sweep_ltx(codec: Codec, ctx: Ctx, args, res: Res, wanted: list[str]) -> None:
    """LTX's resnet at its decoder levels, against temporal extent.

    The decoder is not causal, so a call carries the whole clip: the temporal extent this codec
    hands the kernel is what Wan's streaming decoder never gets. If the gain grows with T, that
    difference -- not the kernel, not the codec -- is the whole story of the two results.
    """
    from thenoise.vae.ltx_video import _Resnet

    counts = [int(t) for t in args.sweep.split(",")]
    arms = ARM_SETS["ltx"][1]()
    names = [a for a in wanted if a in arms] or [a for a in ("eager", "fused") if a in arms]
    levels = [(1024, 1024, 4), (512, 512, 8), (256, 256, 16), (128, 128, 32)]
    print(f"\nltx _Resnet, one row per arm, ms per block call")
    for cin, cout, divisor in levels:
        h, w = res.h // divisor, res.w // divisor
        block = _Resnet(cin, cout, spatial_padding_mode="zeros").to(
            device=args.device, dtype=torch.float16)
        block.eval().requires_grad_(False)
        print(f"\n  {cin} -> {cout} channels at {h}x{w}")
        best: dict = {}
        for name in names:
            cells = []
            for t in counts:
                x = torch.randn((1, cin, t, h, w), device=args.device, dtype=torch.float16)
                with torch.no_grad(), arm(codec, name):
                    ms = measure(lambda: block(x), ctx).ms
                best.setdefault(t, ms)
                cells.append(f"T={t}: {ms:6.1f} ms {100 * (1 - ms / best[t]):+6.1f}%")
            print(f"    {name:<14} " + "   ".join(cells))


def _wan21_vae_config_for_probe():
    from thenoise.vae.wan_video import _wan21_vae_config

    return _wan21_vae_config()


# ---------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="codecs: " + ", ".join(f"{k} ({c.note})" for k, c in CODECS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("codec", choices=sorted(CODECS))
    ap.add_argument("--res", default="512x512")
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--op", default="decode", choices=("decode", "encode"))
    ap.add_argument("--arms", default="", help="comma list; default is all of them")
    ap.add_argument("--dtype", default="auto", choices=sorted(DTYPES),
                    help="build the codec in this dtype; auto is the codec's own")
    ap.add_argument("--checkpoint", default="", help="real weights instead of seeded ones")
    ap.add_argument("--input", default="noise", choices=("noise", "smooth"),
                    help="pixel input for --op encode: white noise, or a 1/f field whose "
                         "spectrum is nearer a photograph's")
    ap.add_argument("--blocks", default="", metavar="ARM",
                    help="attribute one run of this arm to the codec's blocks")
    ap.add_argument("--ranges", default="", metavar="ARM",
                    help="report the dynamic range leaving each block of this arm")
    ap.add_argument("--sweep", default="", metavar="T,T,...",
                    help="the codec's own residual block at each decoder level, "
                         "timed at the given frame counts. Wan streams one latent frame per "
                         "call, which is the worst shape a 3D kernel can be handed, and "
                         "batching T is engine work in _Resample rather than a switch here -- "
                         "so this says what that work would be worth before anyone scopes it")
    ap.add_argument("--check", action="store_true",
                    help="run each arm once and report its worst difference from eager. An "
                         "arm is a reimplementation of a piece of the codec, so this is what "
                         "says it is still the same convolution -- a wrong arm times a "
                         "different codec and prints a confident number for it")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ctx = Ctx(device=args.device, repeats=args.repeats)
    if not ctx.cuda:
        raise SystemExit("this probe times device kernels")
    codec = CODECS[args.codec]
    dtype = DTYPES[args.dtype] if args.dtype != "auto" else None
    vae = codec.build(args.device, dtype, args.checkpoint or None)

    info = env_info(args.device)
    print(f"{info.get('gpu', args.device)} | torch {torch.__version__} | hip {info.get('hip')}")
    if os.environ.get("MIOPEN_FIND_MODE") != "FAST":
        print("  MIOPEN_FIND_MODE is not FAST: MIOpen may tune inside a timed call",
              file=sys.stderr)

    res = Res.parse(args.res).align(codec.spatial(vae))
    frames = args.frames
    if (frames - 1) % codec.temporal:
        frames = 1 + ((frames - 1 + codec.temporal - 1) // codec.temporal) * codec.temporal
        print(f"  ({args.frames} frames is off this codec's {codec.temporal}x ladder: "
              f"running {frames})", file=sys.stderr)
    torch.manual_seed(7)
    if args.op == "decode":
        x = codec.latent(vae, res, frames)
    else:
        shape = ((1, codec.pixel_channels, frames, res.h // 8, res.w // 8) if codec.temporal > 1
                 else (1, codec.pixel_channels, res.h // 8, res.w // 8))
        base = torch.rand(shape, device=args.device, dtype=torch.float32) * 2 - 1
        if args.input == "smooth":
            scale = (1, 8, 8) if codec.temporal > 1 else (8, 8)
            base = F.interpolate(base, scale_factor=scale, mode="trilinear",
                                 align_corners=False)
        x = base.to(vae.dtype)
    entry = codec.ops[1] if args.op == "decode" else codec.ops[0]
    run = lambda: getattr(vae, entry)(x)  # noqa: E731

    arms = ARM_SETS[codec.name][1]()
    wanted = [a for a in args.arms.split(",") if a] or list(arms)
    unknown = [a for a in wanted if a not in arms]
    if unknown:
        raise SystemExit(f"{codec.name} has no arm {unknown}; has {sorted(arms)}")
    print(f"\n{codec.name} {args.op} @ {res.w}x{res.h} x {frames}f | dtype {vae.dtype} "
          f"| input {tuple(x.shape)} | {entry}()")

    if args.check:
        with arm(codec, "eager"):
            base = run()
        print(f"  {'arm':<12} {'max|diff|':>10} {'rms|diff|':>10}  scale {base.abs().amax().item():.1f}")
        for name in wanted:
            with arm(codec, name):
                got = run().float()
            diff = (got - base.float()).abs()
            del got
            print(f"  {name:<12} {diff.amax().item():10.2e}"
                  f" {diff.pow(2).mean().sqrt().item():10.2e}"
                  + ("   <-- not the same math"
                     if diff.amax().item() > 0.05 * base.abs().amax().item() else ""))

    if args.sweep:
        sweep(codec, ctx, args, res, wanted)
        return

    results = measure_arms(run, ctx, wanted, codec)
    base = wanted[0]
    print(f"\n  {'arm':<12} {'median':>9} {'groups':>15} {'cov':>6} {'peak':>7}  "
          f"{'paired vs ' + base}")
    for name, got in results.items():
        paired = f"{got['paired']:+6.1f}% ±{got['dev']:.1f}" if name != base else ""
        print(f"  {name:<12} {got['median']:8.0f}ms {got['lo']:6.0f}…{got['hi']:<7.0f}"
              f" {got['cov']:5.1f}% {got['peak']:6.2f}G  {paired}"
              + ("   (dropped: OOM)" if got["dropped"] else ""))

    attribution = args.blocks or args.ranges
    if attribution:
        named = [a for a in attribution.split(",") if a]
        unknown = [a for a in named if a not in arms]
        if unknown or (args.ranges and len(named) > 1):
            raise SystemExit(f"--blocks takes arms of {sorted(arms)}, --ranges one")
        if args.ranges:
            blocks = Blocks.attach(vae, codec.block_classes, "range")
            with arm(codec, named[0]), blocks:
                run()
            report_ranges(blocks)
        else:
            passes = {}
            for name in named:
                blocks = Blocks.attach(vae, codec.block_classes, "time")
                with arm(codec, name), blocks:
                    run()
                passes[name] = blocks
            report_blocks(passes, results)
    print(f"\nbackends: {backend_report()}")
    print("the number to read is each arm against eager in this run; a gain carried across"
          " runs, shapes or devices is a different measurement")


if __name__ == "__main__":
    main()

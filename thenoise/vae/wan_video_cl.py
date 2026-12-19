"""Channels-last encode and decode for the Wan video VAE on comfy_kitchen's conv (ROCm).

MIOpen runs this codec's 3x3x3 convs NCDHW; comfy_kitchen's implicit-GEMM conv runs them
NDHWC, in FP16 or BF16 with FP32 accumulation, and faster. So the encoder and the decoder
keep their activations channels-last and build every conv's input themselves: a buffer with the causal
front frames (the cache, or zeros), a zero spatial border, and the frames inside, written
there by whatever produces them. After a norm that is :func:`rms_silu_pad`, one pass that
normalises, activates and stores where the conv reads.

The layout is all or nothing: MIOpen takes a channels-last conv far slower than an NCDHW
one, so the path is taken only where comfy_kitchen says it serves this codec's convs
(:func:`available`), and a conv it declines (a launch too small to fill the device) still
runs, on torch's conv, without a layout change.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:  # comfy_kitchen builds before fp16_conv3d_serves decline deep convs: not taken.
    from comfy_kitchen import fp16_conv3d, fp16_conv3d_serves
except ImportError:  # pragma: no cover - depends on the installed comfy_kitchen
    fp16_conv3d = fp16_conv3d_serves = None

try:  # Triton ships with the CUDA and ROCm torch builds; anything else takes torch's ops.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - a build without Triton
    triton = None

__all__ = ["CL", "available", "conv", "interior", "pad_copy", "pad_tail", "prepare_weights",
           "rms_silu_pad", "upsample_pad"]

CL = torch.channels_last_3d

#: F.normalize's floor on the norm.
NORM_EPS = 1e-12

#: The kernel's unit of channels: a conv's inputs and outputs are padded to it with zeros.
UNIT = 8


def _width(channels: int) -> int:
    return channels + -channels % UNIT


def available(device: torch.device, dtype: torch.dtype, width: int) -> bool:
    """Whether an encoder or decoder ``width`` channels wide at its middle should take this
    path on ``device``.

    Asks comfy_kitchen about its deepest conv (a 3x3x3 at ``width``) on a frame large enough
    to fill the device; one that predates the question answers no.
    """
    if (fp16_conv3d_serves is None or torch.version.hip is None
            or device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16)):
        return False
    probe = torch.empty((), dtype=dtype, device=device)
    x = probe.expand(1, width, 3, 66, 130)
    weight = probe.expand(width, width, 3, 3, 3)
    return bool(fp16_conv3d_serves(x, weight, 1))


def prepare_weights(decoder: torch.nn.Module) -> None:
    """Store the decoder's conv weights channels-last, in place: same values, the layout
    the kernel reads, so no call copies them."""
    for module in decoder.modules():
        weight = getattr(module, "weight", None)
        if isinstance(module, torch.nn.Conv3d):
            weight.data = weight.data.contiguous(memory_format=CL)
        elif isinstance(module, torch.nn.Conv2d):
            weight.data = weight.data.contiguous(memory_format=torch.channels_last)


def interior(buf: torch.Tensor, ph: int, pw: int) -> torch.Tensor:
    """Every frame of ``buf`` without its spatial border."""
    h, w = buf.shape[-2] - 2 * ph, buf.shape[-1] - 2 * pw
    return buf[..., ph:ph + h, pw:pw + w]


def _buffer(x: torch.Tensor, cache: torch.Tensor | None, front: int, ph: int,
            pw: int) -> torch.Tensor:
    """``[N, C, front + T, H + 2ph, W + 2pw]`` channels-last, all but x's frames written:
    the last frames of ``cache`` at the end of the front (zeros before them) and a zero
    border. ``C`` is x's channels padded to the kernel's unit, the padding zeros (a pixel
    input's few channels)."""
    n, c, t, h, w = x.shape
    buf = torch.empty((n, _width(c), front + t, h + 2 * ph, w + 2 * pw), dtype=x.dtype,
                      device=x.device, memory_format=CL)
    if buf.shape[1] != c:
        buf.zero_()  # a buffer this narrow costs nothing to clear whole
    if ph:
        buf[..., :ph, :].zero_()
        buf[..., h + ph:, :].zero_()
    if pw:
        buf[..., ph:h + ph, :pw].zero_()
        buf[..., ph:h + ph, w + pw:].zero_()
    held = 0 if cache is None else min(front, cache.shape[2])
    if front > held:
        interior(buf, ph, pw)[:, :, :front - held].zero_()
    if held:
        interior(buf, ph, pw)[:, :, front - held:front].copy_(cache[:, :, -held:])
    return buf


def pad_copy(x: torch.Tensor, cache: torch.Tensor | None, front: int, ph: int,
             pw: int) -> torch.Tensor:
    """x's frames in a conv buffer (see :func:`_buffer`)."""
    buf = _buffer(x, cache, front, ph, pw)
    interior(buf, ph, pw)[:, :x.shape[1], front:].copy_(x)
    return buf


def pad_tail(x: torch.Tensor) -> torch.Tensor:
    """x with a zero row below and a zero column right of every frame: the input of a
    stride-2 downsample, which pads only those sides."""
    n, c, t, h, w = x.shape
    buf = torch.empty((n, c, t, h + 1, w + 1), dtype=x.dtype, device=x.device,
                      memory_format=CL)
    buf[..., h, :].zero_()
    buf[..., :h, w].zero_()
    buf[..., :h, :w].copy_(x)
    return buf


if triton is not None:

    @triton.jit
    def _rms_silu_kernel(x, gamma, y, P, T, H, W, C,
                         xs_n, xs_c, xs_t, xs_h, xs_w, ys_n, ys_t, ys_h, ys_w,
                         scale, eps, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr):
        p = (tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)).to(tl.int64)
        w = p % W
        rest = p // W
        h = rest % H
        rest = rest // H
        t = rest % T
        n = rest // T
        c = tl.arange(0, BLOCK_C)
        mask = (p < P)[:, None] & (c < C)[None, :]
        src = n * xs_n + t * xs_t + h * xs_h + w * xs_w
        v = tl.load(x + src[:, None] + c[None, :].to(tl.int64) * xs_c, mask=mask,
                    other=0.0).to(tl.float32)
        inv = 1.0 / tl.maximum(tl.sqrt(tl.sum(v * v, axis=1)), eps)
        g = tl.load(gamma + c, mask=c < C, other=0.0).to(tl.float32) * scale
        v = v * inv[:, None] * g[None, :]
        v = v * tl.sigmoid(v)
        dst = n * ys_n + t * ys_t + h * ys_h + w * ys_w
        tl.store(y + dst[:, None] + c[None, :], v.to(y.dtype.element_ty), mask=mask)


def _rms_silu_into(x: torch.Tensor, norm: torch.nn.Module, out: torch.Tensor) -> None:
    """``silu(norm(x))`` into ``out``, a channels-last view of x's shape."""
    n, c, t, h, w = x.shape
    if triton is None or not x.is_cuda or out.stride(1) != 1:
        out.copy_(F.silu(norm(x)))
        return
    block_c = triton.next_power_of_2(c)
    block_p = max(1, 4096 // block_c)
    pixels = n * t * h * w
    xs, ys = x.stride(), out.stride()
    _rms_silu_kernel[(triton.cdiv(pixels, block_p),)](
        x, norm.gamma, out, pixels, t, h, w, c,
        xs[0], xs[1], xs[2], xs[3], xs[4], ys[0], ys[2], ys[3], ys[4],
        float(norm.scale), NORM_EPS, BLOCK_P=block_p, BLOCK_C=block_c,
        num_warps=8 if block_c >= 512 else 4)


def rms_silu_pad(x: torch.Tensor, norm: torch.nn.Module, cache: torch.Tensor | None,
                 front: int, ph: int, pw: int) -> torch.Tensor:
    """``silu(norm(x))``'s frames in a conv buffer, normalised in FP32 and rounded once.

    ``norm`` is the codec's RMS norm over channels (``gamma``, ``scale``); its own forward
    rounds the normalised frames before scaling them, so this differs from it in the last
    bit, not more.
    """
    buf = _buffer(x, cache, front, ph, pw)
    _rms_silu_into(x, norm, interior(buf, ph, pw)[:, :x.shape[1], front:])
    return buf


def upsample_pad(x: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbour 2x of every frame, in a buffer with a zero border of one."""
    n, c, t, h, w = x.shape
    buf = torch.empty((n, c, t, 2 * h + 2, 2 * w + 2), dtype=x.dtype, device=x.device,
                      memory_format=CL)
    buf[..., 0, :].zero_()
    buf[..., -1, :].zero_()
    buf[..., 1:-1, 0].zero_()
    buf[..., 1:-1, -1].zero_()
    for i in (0, 1):
        for j in (0, 1):
            buf[..., 1 + i:1 + 2 * h:2, 1 + j:1 + 2 * w:2].copy_(x)
    return buf


def _kernel_weight(module: torch.nn.Module, channels: int | None = None,
                   last_tap: bool = False) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """The module's weight as a 5D channels-last kernel over ``channels`` inputs, its outputs
    padded to the kernel's unit, with the bias to match and the true output count;
    ``last_tap`` keeps only the kernel's last temporal tap.

    Only a codec's first and last convs are off the unit, and their weights are small: they
    are padded per call rather than held, so a weight loaded in place is never stale. A
    last tap is cut per call too, but only for a clip's first frame.
    """
    weight = module.weight if module.weight.dim() == 5 else module.weight.unsqueeze(2)
    if last_tap:
        weight = weight[:, :, -1:].contiguous(memory_format=CL)
    k = weight.shape[0]
    extra_k = -k % UNIT
    extra_c = 0 if channels is None else channels - weight.shape[1]
    if not (extra_k or extra_c):
        return weight, module.bias, k
    padded = F.pad(weight, (0, 0, 0, 0, 0, 0, 0, extra_c, 0, extra_k))
    bias = None if module.bias is None else F.pad(module.bias, (0, extra_k))
    return padded.contiguous(memory_format=CL), bias, k


def conv(module: torch.nn.Module, buf: torch.Tensor, residual: torch.Tensor | None = None,
         out: torch.Tensor | None = None, last_tap: bool = False) -> torch.Tensor:
    """``module``'s conv over a prepared buffer (no padding of its own), plus ``residual``.

    comfy_kitchen's kernel where it serves, the residual added in its epilogue; torch's
    conv otherwise. The result is channels-last, written into ``out`` when given (the
    kernel writes a frame window of a larger tensor in place). ``last_tap`` convolves with
    the kernel's last temporal tap alone (see :func:`_kernel_weight`).
    """
    weight, bias, k = _kernel_weight(module, buf.shape[1], last_tap)
    stride = tuple(module.stride) if len(module.stride) == 3 else (1, *module.stride)
    if fp16_conv3d is not None and buf.is_cuda and fp16_conv3d_serves(buf, weight, stride):
        if k == weight.shape[0]:
            return fp16_conv3d(buf, weight, bias, residual, stride, out=out)
        result = fp16_conv3d(buf, weight, bias, None, stride)[:, :k]
    else:
        result = F.conv3d(buf, weight[:k], None if bias is None else bias[:k], stride)
    if residual is not None:
        result = result + residual
    return result if out is None else out.copy_(result)

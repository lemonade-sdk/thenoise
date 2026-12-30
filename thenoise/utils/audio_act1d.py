"""BigVGAN's alias-free activation — up ×2, SnakeBeta, down ×2 — as one kernel.

A Snake over a waveform is a source of harmonics, so the vocoder activates on a stream
upsampled twice and downsampled back: a 12-tap polyphase FIR whose transposed pass
carries a ×2 gain, ``SnakeBeta``, and a 12-tap lowpass. Walked eagerly that is a dozen
global passes over an activation twice the length of its input, per activation layer.

One walk of the output replaces them. Lane ``t`` sums its twelve lowpass taps over the
Snake of the twelve upsampled samples they read, addressing the upsampling FIR in its
polyphase form::

    u(m)   = 2 * sum_q up[(m & 1) ^ 1 + 2q] * x[((m + 1) >> 1) + 2 - q]
    out[t] =     sum_d down[d] * snake(u(clamp(2t + d - 5)))

the clamps being the replicate pads of the two filters, and the +2 where the upsample's
crop leaves its operand for a phase-0 tap (``tests/test_audio_act1d.py`` pins the whole
readout against the eager walk, degenerate lengths included). The ×2 gain rides in with
the taps, exact because the ratio is a power of two.

Everything between the operands is fp32: the filters and Snake's log-domain parameters
are read where they live and never cast down to the activation's storage width — so on
a codec whose eager convolutions ran in bf16 the fused answer differs on purpose, on
the side of fp32, and tests hold it to a tolerance rather than to equality.

A lane computes the Snake of every sample its taps read — twelve per output where a
shared-memory kernel would need one — because Triton gives lanes no way to hand samples
to each other. The alternative, staging the 2×-long stream through global memory so
neighbours can share it, is precisely the pass this fusion exists to remove.

The walk is declined — cpu and mps, any other ratio or filter length, a layout the
kernel does not index, an autograd tape — and the caller takes its own eager pair.
"""
from __future__ import annotations

import torch

from .device import compile_supported

try:  # Triton ships with the CUDA and ROCm torch builds; anything else takes the eager pair.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - a build without Triton
    triton = None

__all__ = ["fused_activation1d"]

#: The round trip the codecs here are configured with: up ×2 and down ×2 over 12 taps.
RATIO = 2
FILTER_TAPS = 12

#: Snake's guard on the denominator, as the checkpoints were trained with it.
SNAKE_EPS = 1e-9

#: Output samples per program.
BLOCK = 256


if triton is not None:

    @triton.jit
    def _activation1d_kernel(x_ptr, up_ptr, down_ptr, alpha_ptr, beta_ptr, out_ptr,
                             length, channels,
                             R: tl.constexpr, TAPS: tl.constexpr, EPS: tl.constexpr,
                             BLOCK_T: tl.constexpr):
        tile = tl.program_id(0)
        row = tl.program_id(1).to(tl.int64)
        t = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = t < length
        # A program owns one (batch, channel) row; Snake is per channel.
        a = tl.load(alpha_ptr + row % channels).to(tl.float32).exp()
        inv_beta = 1.0 / (tl.load(beta_ptr + row % channels).to(tl.float32).exp() + EPS)

        # The down pass replicates its left pad off the up pass's crop: tap d reads the
        # upsampled sample at 2t + d - (TAPS // 2 - 1).
        left_pad = TAPS // 2 - 1
        acc = tl.zeros([BLOCK_T], tl.float32)
        for d in tl.static_range(TAPS):
            m = tl.clamp(R * t + d - left_pad, 0, R * length - 1)
            m_even = (m & 1) == 0
            base = ((m + 1) >> 1) + 2
            u = tl.zeros([BLOCK_T], tl.float32)
            for q in tl.static_range(TAPS // R):
                # The tap phase follows m + 1: an even m reads the odd-indexed taps.
                even_m_taps = tl.load(up_ptr + R * q + 1) * R
                odd_m_taps = tl.load(up_ptr + R * q) * R
                j = tl.clamp(base - q, 0, length - 1)
                sample = tl.load(x_ptr + row * length + j, mask=mask, other=0.0)
                u += tl.where(m_even, even_m_taps, odd_m_taps) * sample.to(tl.float32)
            sine = tl.sin(u * a)
            tap = tl.load(down_ptr + d).to(tl.float32)
            acc += tap * (u + sine * sine * inv_beta)
        tl.store(out_ptr + row * length + t, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _declines(x: torch.Tensor, up_filter: torch.Tensor, down_filter: torch.Tensor,
              alpha: torch.Tensor, beta: torch.Tensor, ratio: int) -> bool:
    """Whether anything here says the eager walk has to serve: the device and its
    Triton first, then every operand the kernel indexes as if it were the configured
    round trip."""
    if triton is None or ratio != RATIO:
        return True
    return (not x.is_cuda or not compile_supported(x.device)
            or x.dim() != 3 or not x.is_contiguous() or x.numel() == 0
            or x.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or up_filter.numel() != FILTER_TAPS or not up_filter.is_contiguous()
            or down_filter.numel() != FILTER_TAPS or not down_filter.is_contiguous()
            or alpha.numel() != x.shape[1] or not alpha.is_contiguous()
            or beta.numel() != x.shape[1] or not beta.is_contiguous()
            or (x.requires_grad and torch.is_grad_enabled()))


def fused_activation1d(x: torch.Tensor, up_filter: torch.Tensor,
                       down_filter: torch.Tensor, alpha: torch.Tensor,
                       beta: torch.Tensor, ratio: int) -> torch.Tensor:
    """``downsample(snake(upsample(x)))`` in one kernel, or None where it declines.

    ``x`` is ``[B, C, L]`` with the samples contiguous; ``up_filter`` and
    ``down_filter`` are the 12-tap buffers of the two resamplers, in any storage width;
    ``alpha`` and ``beta`` are Snake's per-channel parameters in the log domain; and
    ``ratio`` is what the caller's resamplers upsample and downsample by — the kernel is
    the ×2, 12-tap round trip and declines anything else.
    """
    if _declines(x, up_filter, down_filter, alpha, beta, ratio):
        return None
    batch, channels, length = x.shape
    out = torch.empty_like(x)
    grid = (triton.cdiv(length, BLOCK), batch * channels)
    with torch.cuda.device(x.device):
        _activation1d_kernel[grid](x, up_filter, down_filter, alpha, beta, out,
                                   length, channels,
                                   R=RATIO, TAPS=FILTER_TAPS, EPS=SNAKE_EPS,
                                   BLOCK_T=BLOCK)
    return out

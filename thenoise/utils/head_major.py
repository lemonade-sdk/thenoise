"""A dense ``[B, H, L, D]`` copy of a head-split projection, walked in the order it is stored.

A projection lays its output out token-major, ``[B, L, H*D]``, and the fused attention
kernels want each head's tokens adjacent, ``[B, H, L, D]``. torch's own copy walks the
*destination* in order, so it reads the source one head-row at a time at a stride of the
projection's full width. On gfx1151 that width is a large power of two for most trunks here
(32x128, 24x128, 40x128 heads), and reads at such a stride queue on the same memory
channels: the copy ran at 23-45 GB/s where an 18x256 trunk's ran at ~120.

Walking the *source* in order instead — the programs that run together cover every head of
one block of tokens, so between them they read whole consecutive rows of the projection —
moves the same bytes at ~200 GB/s whatever the width. Same bytes, same places: the copy is
exact by construction.

Only the eager side needs this. Inside a compiled region Inductor writes the layout itself
and folds it into whichever kernel produced the rows; measured inside the blocks, those
transposes cost well under 1% of a block.
"""
from __future__ import annotations

import torch

from thenoise.utils.layout import LAYOUT_PENALTY

try:  # Triton ships with the CUDA and ROCm torch builds; anything else takes torch's copy.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - a build without Triton
    triton = None

__all__ = ["head_major"]

#: Tokens per program: 16 was the fastest on every shape measured (16, 32, 64 tried).
BLOCK_TOKENS = 16

#: A head wider than this is not a shape any trunk here has; torch's copy takes it.
MAX_HEAD_DIM = 1024


if triton is not None:

    @triton.jit
    def _head_major_kernel(src, dst, H, L, D, s_b, s_h, s_l, d_b, d_h,
                           BLOCK_L: tl.constexpr, BLOCK_D: tl.constexpr):
        pid = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        # Heads fastest: consecutive programs read the same tokens' rows end to end.
        h = (pid % H).to(tl.int64)
        tokens = ((pid // H) * BLOCK_L + tl.arange(0, BLOCK_L)).to(tl.int64)
        lanes = tl.arange(0, BLOCK_D)
        mask = (tokens[:, None] < L) & (lanes[None, :] < D)
        rows = tl.load(src + b * s_b + h * s_h + tokens[:, None] * s_l + lanes[None, :],
                       mask=mask)
        tl.store(dst + b * d_b + h * d_h + tokens[:, None] * D + lanes[None, :], rows,
                 mask=mask)


def _walks_source(t: torch.Tensor) -> bool:
    """Whether ``t`` is the case the kernel is for: a CUDA-device ``[B, H, L, D]`` view whose
    rows are contiguous and whose heads sit inside its tokens, off the autograd tape.

    A trace is answered first, before anything reads a stride it would have to guard on.
    """
    if torch.compiler.is_compiling() or triton is None or not LAYOUT_PENALTY:
        return False
    # A tensor torch already calls contiguous (one token, one head) is handed back as it is.
    return (t.is_cuda and t.dim() == 4 and t.numel() > 0 and not t.is_contiguous()
            and t.stride(-1) == 1 and t.stride(1) < t.stride(2)
            and t.shape[-1] <= MAX_HEAD_DIM
            and not (t.requires_grad and torch.is_grad_enabled()))


def head_major(t: torch.Tensor) -> torch.Tensor:
    """``t.contiguous()``, for a ``[B, H, L, D]`` view of a token-major projection.

    The same tensor torch's copy would return — values, shape and contiguous strides — taken
    in the source's order where that is the faster walk (see the module docstring), and by
    torch's copy everywhere else: another backend, a trace, a layout the kernel is not for.
    """
    if not _walks_source(t):
        return t.contiguous()
    batch, heads, tokens, width = t.shape
    out = torch.empty((batch, heads, tokens, width), dtype=t.dtype, device=t.device)
    grid = (heads * triton.cdiv(tokens, BLOCK_TOKENS), batch)
    with torch.cuda.device(t.device):
        _head_major_kernel[grid](
            t, out, heads, tokens, width, t.stride(0), t.stride(1), t.stride(2),
            out.stride(0), out.stride(1),
            BLOCK_L=BLOCK_TOKENS, BLOCK_D=triton.next_power_of_2(width))
    return out

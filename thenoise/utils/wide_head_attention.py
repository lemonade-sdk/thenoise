"""Exact Triton attention for 256-wide heads.

Uses online softmax with FP32 accumulation, strided inputs,
indexed grouped heads and token-major output to avoid copies.
Tile sizes are tuned for RDNA 3.5.
"""
from __future__ import annotations

from typing import Union

import torch

from .device import compile_supported

try:  # Triton ships with the CUDA and ROCm torch builds; anything else keeps SDPA.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - a build without Triton
    triton = None

__all__ = ["HEAD_DIM", "wide_head_attention", "wide_head_attention_for",
           "wide_head_attention_serves"]

#: The head width this kernel is for. Narrower heads are served at least as fast by SDPA.
HEAD_DIM = 256
#: Query rows per program, keys per step, and the wave count they were tuned with.
BLOCK_M, BLOCK_N, NUM_WARPS = 128, 64, 8

_served: dict[int, bool] = {}


if triton is not None:
    @triton.jit
    def _step(acc, l_i, m_i, q, k_base, v_base, start, keys, s_kl, s_vl, qk_scale, offs_n,
              offs_d, MASK: tl.constexpr):
        """One block of keys folded into the running softmax: scores, rescale, accumulate.

        Addresses are rebuilt from the scalar bases every step: a pointer tile carried across
        the loop is a 64-bit register per element, and at this width that alone spills.
        """
        n = start + offs_n
        k_ptrs = k_base + n[None, :] * s_kl + offs_d[:, None]  # K read as [D, BLOCK_N]
        v_ptrs = v_base + n[:, None] * s_vl + offs_d[None, :]
        if MASK:
            k = tl.load(k_ptrs, mask=n[None, :] < keys, other=0.0)
            v = tl.load(v_ptrs, mask=n[:, None] < keys, other=0.0)
        else:
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
        s = tl.dot(q, k) * qk_scale
        if MASK:
            s = tl.where(n[None, :] < keys, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc)
        return acc, l_i, m_new

    @triton.jit
    def _attention_kernel(Q, K, V, O, qk_scale, heads, group, queries, keys,
                          s_qb, s_qh, s_ql, s_kb, s_kh, s_kl, s_vb, s_vh, s_vl, s_ob, s_ol,
                          D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // heads).to(tl.int64)
        h = (bh % heads).to(tl.int64)
        hk = h // group
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        q = tl.load(Q + b * s_qb + h * s_qh + offs_m[:, None] * s_ql + offs_d[None, :],
                    mask=offs_m[:, None] < queries, other=0.0)
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)
        k_base = K + b * s_kb + hk * s_kh
        v_base = V + b * s_vb + hk * s_vh
        # Whole blocks unmasked, then the ragged tail once.
        whole = (keys // BLOCK_N) * BLOCK_N
        for start in range(0, whole, BLOCK_N):
            acc, l_i, m_i = _step(acc, l_i, m_i, q, k_base, v_base, start, keys, s_kl, s_vl,
                                  qk_scale, offs_n, offs_d, False)
        if whole < keys:
            acc, l_i, m_i = _step(acc, l_i, m_i, q, k_base, v_base, whole, keys, s_kl, s_vl,
                                  qk_scale, offs_n, offs_d, True)
        acc = acc / l_i[:, None]
        # Token-major: row ``m`` of head ``h`` lands at ``[b, m, h * D:(h + 1) * D]``.
        tl.store(O + b * s_ob + offs_m[:, None] * s_ol + h * D + offs_d[None, :],
                 acc.to(O.dtype.element_ty), mask=offs_m[:, None] < queries)


def wide_head_attention_for(device: Union[str, torch.device]) -> bool:
    """Whether the device supports the ROCm Triton path."""
    if triton is None or torch.version.hip is None or not compile_supported(device):
        return False
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda":
        return False
    if device.index is not None:
        index = device.index
    elif torch.cuda.is_available():
        index = torch.cuda.current_device()
    else:
        return False
    if index in _served:
        return _served[index]
    if torch.compiler.is_compiling():
        return False
    _served[index] = torch.cuda.is_available() and index < torch.cuda.device_count()
    return _served[index]


def _within_int32(t: torch.Tensor) -> bool:
    """The kernel indexes inside one ``(batch, head)`` slab, and one output batch, in 32 bits."""
    return t.shape[2] * max(t.stride(2), t.shape[1] * t.shape[3]) < 2 ** 31


def wide_head_attention_serves(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Whether an unmasked, undropped ``[B, H, L, D]`` call is one this kernel takes."""
    if q.dim() != 4 or q.shape[-1] != HEAD_DIM or k.shape[-1] != HEAD_DIM or v.shape[-1] != HEAD_DIM:
        return False
    if (k.shape[-2] == 0 or k.shape[1] == 0
            or q.shape[1] % k.shape[1] or k.shape[1] != v.shape[1]):
        return False
    if q.dtype not in (torch.bfloat16, torch.float16) or not (q.dtype == k.dtype == v.dtype):
        return False
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return False
    if not (_within_int32(q) and _within_int32(k) and _within_int32(v)):
        return False
    return wide_head_attention_for(q.device)


@torch.library.custom_op("thenoise::wide_head_attention", mutates_args=())
def _wide_head_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``[B, H, L, D]`` q, ``[B, Hk, S, D]`` k and v in, ``[B, L, H * D]`` out."""
    q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
    batch, heads, queries, width = q.shape
    keys = k.shape[2]
    out = torch.empty((batch, queries, heads * width), dtype=q.dtype, device=q.device)
    if queries == 0 or batch * heads == 0:
        return out
    grid = (triton.cdiv(queries, BLOCK_M), batch * heads)
    with torch.cuda.device(q.device):
        _attention_kernel[grid](
            q, k, v, out, width ** -0.5 * 1.4426950408889634, heads, heads // k.shape[1],
            queries, keys, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1),
            k.stride(2), v.stride(0), v.stride(1), v.stride(2), out.stride(0), out.stride(1),
            D=width, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=NUM_WARPS, num_stages=1)
    return out


@_wide_head_attention.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    batch, heads, queries, width = q.shape
    return q.new_empty((batch, queries, heads * width))


def wide_head_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact softmax attention, ``[B, L, H * D]``; see :func:`wide_head_attention_serves`."""
    return torch.ops.thenoise.wide_head_attention(q, k, v)

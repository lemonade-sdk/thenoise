"""Qwen-Image 2.1 DiT — single-stream transformer with a *causal* text/reference prefix.

Ported from ComfyUI's ``comfy/ldm/qwen_image21/model.py`` (itself a port of the
diffusers Qwen-Image 2.1 implementation, Apache-2.0) onto this engine's shared
parts. Weight names follow the released checkpoints; the only renames are the QK
norms onto the shared ``QKNorm`` layout (see ``thenoise.dit.qwen_image21.utils``).

The sequence layout is ``[text … references … target]``:

* ``img_in`` maps the VAE's 64 channels straight to the model width — one token is
  one latent cell, no pack/patchify step.
* One modulation drives every block, computed from two timestep rows: the sampled
  ``t`` for the target tokens and ``t = 0`` for the text + reference prefix. That
  prefix modulation is what makes its K/V cacheable.
* Attention is block-causal: a text segment attends causally to what precedes it and
  an image segment reads everything up to its own end, so no prefix token ever sees
  the target. The cached prefix is therefore exact, and the target-only steps after
  the fill need no mask at all.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from thenoise.dit.kvcache import KVBuffers, KVCache, attend, cache_mode
from thenoise.dit.quantized import QuantizedLinear, shared_int8_linear
from thenoise.utils.attention import AttentionParams, eager_attention as eager_sdpa_attention
from thenoise.utils.block_compile import compile_block
from thenoise.utils.positions import broadcast_positions, grid_from_axes
from thenoise.utils.qk_norm import QKNorm
from thenoise.utils.rms_norm import RMSNorm
from thenoise.utils.rope import RopeCache, apply_rope, matrix_rope
from thenoise.utils.timestep import timestep_embedding

#: RoPE theta of the released checkpoints.
ROPE_THETA = 10000.0


def _autocast_input(h: Tensor) -> Tensor:
    """``h`` in the dtype autocast would hand a linear layer, or ``h`` itself.

    Casting before the attention's graph break lets the norm kernel store the narrow
    tensor, instead of FP32 plus a cast pass after the break. Same values.
    """
    device = h.device.type
    if torch.is_autocast_enabled(device) and h.is_floating_point() and h.dtype != torch.float64:
        return h.to(torch.get_autocast_dtype(device))
    return h


@dataclass
class QwenImage21Params:
    """Architecture knobs, read back from the checkpoint by ``detect_params``."""

    in_channels: int = 64
    out_channels: int = 64
    num_layers: int = 32
    attention_head_dim: int = 128
    num_attention_heads: int = 32
    context_in_dim: int = 4096
    mlp_ratio: int = 3
    axes_dims_rope: tuple[int, ...] = (16, 56, 56)
    eps: float = 1e-6
    #: ``img_mlp`` stores ``[gate; up]`` as one ``gate_up`` matrix.
    fused_mlp: bool = True


@dataclass(frozen=True)
class QwenImage21Sequence:
    """One conditioning branch's step-invariant sequence, built once per run.

    The *projected* prefix tokens, the RoPE table for the full sequence, the
    block-causal segments of the fill pass, and the prefix/target split point. The
    target image tokens are the only thing ``forward`` adds.
    """

    prefix: Optional[Tensor]
    pe: Tensor
    segments: tuple[tuple[int, int, Optional[Tensor]], ...] = ()
    prefix_len: int = 0
    target_len: int = 0
    height: int = 0
    width: int = 0


@dataclass(frozen=True)
class AttentionPlan:
    """How the blocks attend on one forward (``bufs`` differs per block).

    ``fill`` / ``off`` run the block-causal segments (text segments carry a causal
    mask, image segments need none); ``read`` attends over the cached prefix plus
    this step's target tokens.
    """

    mode: str
    segments: Sequence[tuple[int, int, Optional[Tensor]]] = ()
    bufs: Optional[KVBuffers] = None

    def run(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Attention for one block; ``q``/``k``/``v`` are ``[B, H, N, D]`` post-RoPE."""
        if self.mode == "read":
            return attend(q, k, v, self.bufs)
        if self.bufs is not None:
            self.bufs.write(k, v)
            k, v = self.bufs.k, self.bufs.v

        def segment(start: int, end: int, mask: Optional[Tensor],
                    out: Optional[Tensor] = None) -> Tensor:
            return eager_sdpa_attention(
                [q[:, :, start:end], k[:, :, :end], v[:, :, :end]],
                attn_params=None if mask is None else AttentionParams(mask), out=out,
            )

        if len(self.segments) == 1:
            return segment(*self.segments[0])
        # Segments write their token rows of one output in place: no concatenation.
        B, H, N, D = q.shape
        out = q.new_empty(B, N, H * D)
        for start, end, mask in self.segments:
            segment(start, end, mask, out[:, start:end])
        return out


class TimestepEmbedding(nn.Module):
    def __init__(self, in_dim: int, dim: int) -> None:
        super().__init__()
        self.linear_1 = QuantizedLinear(in_dim, dim, bias=False)
        self.act = nn.SiLU()
        self.linear_2 = QuantizedLinear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_2(self.act(self.linear_1(x)))


class TimestepProjEmbeddings(nn.Module):
    """Sinusoidal timestep features -> the modulation's input embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.timestep_embedder = TimestepEmbedding(256, dim)

    def forward(self, timestep: Tensor) -> Tensor:
        return self.timestep_embedder(timestep_embedding(timestep, 256))


class TextProjection(nn.Module):
    """Text-encoder hidden states -> DiT width.

    ``text_norm`` is a *zero-centred* RMSNorm in the checkpoint; the loader adds the
    1 back so the shared ``RMSNorm`` can be used unmodified.
    """

    def __init__(self, in_dim: int, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.text_norm = RMSNorm(in_dim, eps=eps)
        self.in_layer = QuantizedLinear(in_dim, dim, bias=False)
        self.out_layer = QuantizedLinear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(F.gelu(self.in_layer(self.text_norm(x)), approximate="tanh"))


class SwiGLUFeedForward(nn.Module):
    """SwiGLU MLP; ``fused`` keeps ``[gate; up]`` in one GEMM."""

    def __init__(self, dim: int, hidden_dim: int, fused: bool = True) -> None:
        super().__init__()
        self.fused = fused
        if fused:
            self.gate_up = QuantizedLinear(dim, 2 * hidden_dim, bias=False)
        else:
            self.proj = QuantizedLinear(dim, hidden_dim, bias=False)
            self.gate_layer = QuantizedLinear(dim, hidden_dim, bias=False)
        self.out = QuantizedLinear(hidden_dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # INT8 on ROCm: one quantization of x, silu-mul in the GEMM epilogue.
        layers = (self.gate_up,) if self.fused else (self.gate_layer, self.proj)
        hidden = shared_int8_linear(x, layers, swiglu=True)
        if hidden is None:
            if self.fused:
                gate, up = self.gate_up(x).chunk(2, dim=-1)
            else:
                gate, up = self.gate_layer(x), self.proj(x)
            hidden = F.silu(gate) * up
        return self.out(hidden)


class Attention(nn.Module):
    """Attention over one joint sequence: separate QKV, QK-norm, RoPE, out proj."""

    def __init__(self, dim: int, num_heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_heads = num_heads
        inner = num_heads * head_dim
        self.to_q = QuantizedLinear(dim, inner, bias=False)
        self.to_k = QuantizedLinear(dim, inner, bias=False)
        self.to_v = QuantizedLinear(dim, inner, bias=False)
        self.qk_norm = QKNorm(head_dim, eps=eps)
        # ``to_out`` is a ModuleList to match the checkpoint's ``to_out.0`` key.
        self.to_out = nn.ModuleList([QuantizedLinear(inner, dim, bias=False)])

    def forward(self, x: Tensor, pe: Tensor, plan: AttentionPlan) -> Tensor:
        B, N, _ = x.shape

        def split(t: Tensor) -> Tensor:
            return t.view(B, N, self.num_heads, -1).transpose(1, 2)

        # INT8 on ROCm: x is quantized once for the three projections, one GEMM launch.
        qkv = shared_int8_linear(x, (self.to_q, self.to_k, self.to_v))
        if qkv is not None:
            q, k, v = (split(t) for t in qkv.chunk(3, dim=-1))
        else:
            q = split(self.to_q(x))
            k = split(self.to_k(x))
            v = split(self.to_v(x))
        q, k = self.qk_norm(q, k)
        q, k = apply_rope(q, k, pe)
        # Autocast leaves q and k FP32 (QK-norm, RoPE) beside a bf16 v. Casting here folds
        # it into the compiled norm/RoPE kernel instead of two eager passes after the graph
        # break. Same rounding; the FP32 bit before it may differ.
        if v.dtype.itemsize < q.dtype.itemsize and k.dtype == q.dtype:
            q, k = q.to(v.dtype), k.to(v.dtype)
        return self.to_out[0](plan.run(q, k, v))


class QwenImage21TransformerBlock(nn.Module):
    """Pre-norm attention + SwiGLU block with per-token AdaLN *scale* (no shift)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        mlp_ratio: int = 3,
        eps: float = 1e-6,
        fused_mlp: bool = True,
    ) -> None:
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Attention(dim, num_heads, head_dim, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = SwiGLUFeedForward(dim, dim * mlp_ratio, fused=fused_mlp)

    @compile_block(breaks=5)
    def forward(
        self,
        x: Tensor,
        scale1: Tensor,
        gate1: Tensor,
        scale2: Tensor,
        gate2: Tensor,
        pe: Tensor,
        plan: AttentionPlan,
        prefix: Optional[Tensor] = None,
    ) -> Tensor:
        def rows(m: Tensor) -> Tensor:
            # With a prefix the modulations are [2, D] tables (sampled t, t = 0), gathered
            # per token where used rather than stored as [N, D] copies before the graph
            # break. A gather reads once (``where`` twice), so Inductor recomputes the
            # mid-block residual instead of storing it.
            return m if prefix is None else m[prefix.view(-1).long()]

        # Under autocast the residual between the two adds stays FP32 and is rounded once,
        # at the output, so a stored copy matches Inductor's recomputed one. Without
        # autocast it stays in x's dtype. Upcasting after the attention call keeps an FP32
        # copy of ``x`` from being written out ahead of the graph break.
        out_dtype = x.dtype
        attn = self.attn(_autocast_input(self.img_norm1(x) * (1.0 + rows(scale1))), pe, plan)
        residual = x.float() if torch.is_autocast_enabled(x.device.type) else x
        x = torch.addcmul(residual, attn, rows(gate1))
        x = torch.addcmul(
            x, self.img_mlp(self.img_norm2(x) * (1.0 + rows(scale2))), rows(gate2)).to(out_dtype)
        if x.dtype == torch.float16:
            x = x.clip(-65504.0, 65504.0)
        return x


class LastLayer(nn.Module):
    """Output AdaLN — scale only, no shift — before ``proj_out``."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.linear = QuantizedLinear(dim, dim, bias=False)

    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        return self.norm(x) * (1.0 + self.linear(F.silu(temb)).unsqueeze(1))


def modulation_rows(rows: Tensor, prefix_len: int, n_tokens: int) -> Tensor:
    """``[2, D]`` (sampled-``t`` row, then the ``t = 0`` row) -> per-token ``[1, N, D]``.

    The prefix modulates from ``t = 0`` and the target from ``t``; with no prefix the
    ``t`` row is returned unsqueezed so it broadcasts instead of being copied.
    """
    if prefix_len:
        target_len = n_tokens - prefix_len
        return torch.cat(
            [rows[1:].expand(prefix_len, -1), rows[:1].expand(target_len, -1)], dim=0
        )[None]
    return rows[:1, None]


class QwenImage21Transformer2DModel(nn.Module):
    """The Qwen-Image 2.1 transformer (text-to-image and reference editing)."""

    def __init__(self, params: Optional[QwenImage21Params] = None) -> None:
        super().__init__()
        params = params or QwenImage21Params()
        self.params = params
        self.in_channels = params.in_channels
        self.out_channels = params.out_channels
        self.num_heads = params.num_attention_heads
        self.head_dim = params.attention_head_dim
        dim = self.num_heads * self.head_dim
        if sum(params.axes_dims_rope) != self.head_dim:
            raise ValueError(
                f"axes_dims_rope {tuple(params.axes_dims_rope)} must sum to the head "
                f"dim {self.head_dim}"
            )
        self.dim = dim

        self.pe_embedder = RopeCache(matrix_rope(list(params.axes_dims_rope), ROPE_THETA))
        self.time_text_embed = TimestepProjEmbeddings(dim)
        self.txt_in = TextProjection(params.context_in_dim, dim, eps=params.eps)
        self.img_in = QuantizedLinear(params.in_channels, dim, bias=False)

        # One modulation shared by every block: scale/gate for the two sub-layers.
        self.modulation = nn.Sequential(
            nn.SiLU(), QuantizedLinear(dim, 4 * dim, bias=False)
        )
        self.transformer_blocks = nn.ModuleList(
            QwenImage21TransformerBlock(
                dim, self.num_heads, self.head_dim,
                mlp_ratio=params.mlp_ratio, eps=params.eps, fused_mlp=params.fused_mlp,
            )
            for _ in range(params.num_layers)
        )
        self.norm_out = LastLayer(dim, eps=params.eps)
        self.proj_out = QuantizedLinear(dim, params.out_channels, bias=False)

    # ------------------------------------------------------------------ sequence
    def build_sequence(
        self,
        x: Tensor,
        context: Tensor,
        ref_latents: Optional[Sequence[Tensor]] = None,
        image_slots: Optional[Sequence[int]] = None,
        *,
        name: str = "seq",
        dtype: Optional[torch.dtype] = None,
    ) -> QwenImage21Sequence:
        """Project text + references + target into one causal sequence, ONCE per run.

        ``image_slots`` is the token index at which each reference image's (removed)
        vision tokens sat in the prompt, so the reference latents land where the
        language model saw the picture.

        ``name`` keys the computed RoPE table in ``pe_embedder``.
        """
        x = x.to(device=self.device)
        refs = [r.to(device=x.device) for r in (ref_latents or [])]
        H, W = x.shape[-2:]
        dev = x.device

        txt = self.txt_in(context.to(device=dev, dtype=self._dtype))
        txt_len = txt.shape[1]
        slots = list(image_slots or []) + [txt_len] * len(refs)

        parts: list[Tensor] = []
        ids: list[Tensor] = []
        segments: list[tuple[int, int, Optional[Tensor]]] = []
        pos = length = cursor = 0

        def push_text(end: int) -> None:
            """Text up to ``end``, attending causally to everything before itself."""
            nonlocal pos, length, cursor
            n = end - cursor
            if n > 0:
                parts.append(txt[:, cursor:end])
                ids.append(broadcast_positions(n, 3, offset=pos, device=dev))
                # Causal bool mask over the accumulated sequence (True = attend).
                mask = torch.ones(n, length + n, dtype=torch.bool, device=dev).tril(length)
                segments.append((length, length + n, mask[None, None]))
                pos += n
                length += n
            cursor = end

        def push_image(img: Tensor) -> int:
            """One latent grid -> tokens, centred on the target grid; returns its length."""
            nonlocal pos, length
            h, w = img.shape[-2:]
            parts.append(self.img_in(img.to(dtype=self._dtype).flatten(2).transpose(1, 2)))
            # Reference grids are offset by half a token when their parity differs
            # from the target's, which keeps them centred on it.
            hh = torch.arange(h, device=dev, dtype=torch.float32) - (h - h // 2) + 0.5 * (h % 2 - H % 2)
            ww = torch.arange(w, device=dev, dtype=torch.float32) - (w - w // 2) + 0.5 * (w % 2 - W % 2)
            ids.append(grid_from_axes(
                [torch.full((1,), float(pos), device=dev, dtype=torch.float32), hh, ww]
            ))
            # An image segment reads everything up to its own end — no mask needed.
            segments.append((length, length + h * w, None))
            pos += max(h, w)
            length += h * w
            return h * w

        for i, ref in enumerate(refs):
            push_text(slots[i])
            push_image(ref)
        push_text(txt_len)
        target_len = push_image(x)

        tokens = torch.cat(parts, dim=1)
        pe = self.pe_embedder.store(name, torch.cat(ids, dim=0)[None], dtype=dtype)
        prefix_len = tokens.shape[1] - target_len
        return QwenImage21Sequence(
            prefix=tokens[:, :prefix_len] if prefix_len else None,
            pe=pe,
            segments=tuple(segments),
            prefix_len=prefix_len,
            target_len=target_len,
            height=H,
            width=W,
        )

    # -------------------------------------------------------------------- forward
    def forward(
        self,
        x: Tensor,
        timesteps: Tensor,
        seq: QwenImage21Sequence,
        kv: Optional[KVCache] = None,
    ) -> Tensor:
        """One forward on the target latents ``[B, C, H, W]`` -> velocity, same shape."""
        B, _, H, W = x.shape
        target = self.img_in(x.flatten(2).transpose(1, 2))

        mode = cache_mode(kv, seq.prefix is not None)
        if mode == "read":
            hidden, pe, prefix_len = target, seq.pe[:, seq.prefix_len:], 0
        else:
            hidden = target if seq.prefix is None else torch.cat([seq.prefix, target], dim=1)
            pe, prefix_len = seq.pe, seq.prefix_len
        n_tokens = hidden.shape[1]

        # Two modulation rows: the sampled timestep for the target, t = 0 for the
        # prefix. (The reference rounds ``t * 1000`` to the compute dtype.)
        t = timesteps.reshape(-1)[:1].to(device=hidden.device, dtype=hidden.dtype)
        temb = self.time_text_embed(torch.cat([t, t * 0]))
        scale1, gate1, scale2, gate2 = self.modulation(temb).chunk(4, dim=-1)

        mods = (scale1, gate1.tanh(), scale2, gate2.tanh())
        prefix = None
        if prefix_len:
            # The blocks gather each token's modulation row by this mask: no [N, D] copies.
            prefix = (torch.arange(n_tokens, device=hidden.device) < prefix_len).view(1, -1, 1)
        else:
            mods = tuple(modulation_rows(r, 0, n_tokens) for r in mods)

        plan = AttentionPlan(mode=mode, segments=seq.segments)
        cached = mode in ("fill", "read")
        for i, block in enumerate(self.transformer_blocks):
            bufs = None
            if cached:
                bufs = kv.buffers(
                    ("block", i), mode,
                    (B, self.num_heads, n_tokens, self.head_dim),
                    hidden.dtype, hidden.device,
                )
            hidden = block(hidden, *mods, pe, replace(plan, bufs=bufs), prefix)
        if cached and mode == "fill":
            kv.set_filled()

        out = self.proj_out(self.norm_out(hidden[:, prefix_len:], temb[:1]))
        return out.transpose(1, 2).reshape(B, self.out_channels, H, W)

    @property
    def _dtype(self) -> torch.dtype:
        return self.img_in.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.img_in.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype


__all__ = [
    "AttentionPlan",
    "QwenImage21Params",
    "QwenImage21Sequence",
    "QwenImage21Transformer2DModel",
    "modulation_rows",
]

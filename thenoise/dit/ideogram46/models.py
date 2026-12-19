"""Ideogram 4.6 DiT — one stream, one modulation, one wide conditioning vector."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from thenoise.dit.lumina.models import FeedForward
from thenoise.dit.quantized import QuantizedLinear
from thenoise.utils.attention import attention as sdpa_attention
from thenoise.utils.dynamo import mark_token_axis
from thenoise.utils.positions import broadcast_positions, grid_positions
from thenoise.utils.qk_norm import QKNorm
from thenoise.utils.rope import RopeCache, apply_rope_split_half
from thenoise.utils.rms_norm import RMSNorm
from thenoise.utils.sol_attention import OrderCache, SolAttention, sol_attention

#: Every norm inside a block, QK norms included.
NORM_EPS = 1e-5

#: The two norms outside the blocks: the conditioner's input RMS, the head's LayerNorm.
COND_NORM_EPS = 1e-6

#: Where the target grid starts on every rope axis.
IMAGE_POSITION_OFFSET = 65536

#: ``<|im_start|>assistant\n``, what the prompt template ends with. A reference continues
#: the user turn, so these tokens leave the sequence when there is one; the encoder is
#: causal, so what remains is the conditioning of the prompt written without them.
ASSISTANT_PROMPT_TOKENS = 3

#: Latent cells along one side of a reference token, and of the patch a target token's
#: channels are ordered by.
PATCH_SIZE = 2


@dataclass
class Ideogram46Params:
    """Architecture knobs, which ``detect_params`` reads off the checkpoint except
    ``rope_theta``, ``mrope_section`` and ``norm_eps`` — the exports carry no config.
    """

    num_heads: int = 18
    head_dim: int = 256
    num_layers: int = 34
    mlp_dim: int = 12288
    in_channels: int = 128  # Flux.2 packed latent channels
    adaln_dim: int = 512
    context_in_dim: int = 53248  # 13 Qwen3-VL-8B taps x 4096
    ref_in_channels: int = 512  # 2x2 latent cells; an Ideogram 4 file has no such module
    rope_theta: float = 5000000.0
    mrope_section: Tuple[int, int, int] = (24, 20, 20)
    norm_eps: float = NORM_EPS

    @property
    def emb_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def out_channels(self) -> int:
        return self.in_channels


class Attention(nn.Module):
    """Fused QKV, per-head QK-RMSNorm, MRoPE, SDPA — or the routed kernel on a plan."""

    def __init__(self, emb_dim: int, num_heads: int, eps: float = NORM_EPS) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = QuantizedLinear(emb_dim, 3 * emb_dim, bias=False)
        self.o = QuantizedLinear(emb_dim, emb_dim, bias=False)
        self.qk_norm = QKNorm(emb_dim // num_heads, eps=eps)
        #: This layer's Spark grouping, reused across steps; the plan sets the cadence.
        self._sol_orders = OrderCache()

    def forward(self, x: Tensor, pe: Tuple[Tensor, Tensor],
                sol: Optional[SolAttention] = None) -> Tensor:
        """``[B, L, emb]`` in and out.

        Never masked: the mask the reference builds walls off *padding* only, and each CFG
        branch is encoded at its own length.
        """
        # The head axis opens without a transpose: the routed kernel reads
        # tokens in row order and the dense path is one view away; the rope
        # table swaps its singleton head slot with the length axis to match.
        # v keeps the fused projection's pitch of 3 heads, which sol_attention
        # is built to read; the norm and rope recompute q/k either way.
        q, k, v = (t.unflatten(-1, (self.num_heads, -1))
                   for t in self.qkv(x).chunk(3, dim=-1))
        cos, sin = pe
        if sol is None:
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        else:
            cos, sin = (t.transpose(1, 2) for t in (cos, sin))
        q, k = self.qk_norm(q, k)
        q, k = apply_rope_split_half(q, cos, sin), apply_rope_split_half(k, cos, sin)
        if sol is None:
            return self.o(sdpa_attention([q, k, v]))
        return self.o(sol_attention(q, k, v, sol, self._sol_orders).flatten(2))


class TransformerBlock(nn.Module):
    """One block: AdaLN'd attention and SwiGLU MLP, each behind a second RMS.

    The gates are ``tanh``-bounded, the scales are ``1 +``, and ``norm2`` sits *inside*
    the residual — over the branch's output, not the block's input.
    """

    def __init__(
        self,
        emb_dim: int,
        mlp_dim: int,
        num_heads: int,
        adaln_dim: int,
        eps: float = NORM_EPS,
    ) -> None:
        super().__init__()
        self.attention = Attention(emb_dim, num_heads, eps=eps)
        self.feed_forward = FeedForward(dim=emb_dim, hidden_dim=mlp_dim)
        self.attention_norm1 = RMSNorm(emb_dim, eps=eps)
        self.ffn_norm1 = RMSNorm(emb_dim, eps=eps)
        self.attention_norm2 = RMSNorm(emb_dim, eps=eps)
        self.ffn_norm2 = RMSNorm(emb_dim, eps=eps)
        self.adaln_modulation = QuantizedLinear(adaln_dim, 4 * emb_dim, bias=True)

    # The routed branch cuts the graph around the kernel island; a dense step
    # still compiles whole, because the branch is a guard taken outside it.
    @torch.compile(fullgraph=False)
    def forward(self, x: Tensor, adaln: Tensor, pe: Tuple[Tensor, Tensor],
                sol: Optional[SolAttention] = None) -> Tensor:
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaln_modulation(adaln).chunk(
            4, dim=-1
        )
        gate_msa, gate_mlp = torch.tanh(gate_msa), torch.tanh(gate_mlp)

        out = self.attention(self.attention_norm1(x) * (1.0 + scale_msa), pe, sol)
        x = x + gate_msa * self.attention_norm2(out)
        mlp = self.feed_forward(self.ffn_norm1(x) * (1.0 + scale_mlp))
        return x + gate_mlp * self.ffn_norm2(mlp)


class FinalLayer(nn.Module):
    """The head: one modulation, then the latent channels of every target token."""

    def __init__(self, emb_dim: int, out_channels: int, adaln_dim: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(
            emb_dim, elementwise_affine=False, eps=COND_NORM_EPS
        )
        self.linear = QuantizedLinear(emb_dim, out_channels, bias=True)
        self.adaln_modulation = QuantizedLinear(adaln_dim, emb_dim, bias=True)

    def forward(self, x: Tensor, adaln: Tensor) -> Tensor:
        # Silued twice: the head reads a differently-shaped ``t`` from the one the blocks
        # see, which is the pairing the checkpoint was trained with.
        scale = 1.0 + self.adaln_modulation(F.silu(adaln))
        return self.linear(self.norm_final(x) * scale)


def sinusoidal_embedding(t: Tensor, dim: int, scale: float = 1e4) -> Tensor:
    """Sine and cosine of ``dim/2`` frequencies geometrically spaced from 1 to ``1/scale``.

    Not this engine's :func:`~thenoise.utils.timestep.timestep_embedding`, which spaces
    frequencies by a power of a ``theta`` and puts the cosines first.
    """
    t = t.to(torch.float32)
    half = dim // 2
    step = math.log(scale) / (half - 1)
    freqs = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -step)
    emb = t.unsqueeze(-1) * freqs
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ScalarEmbedder(nn.Module):
    """A scalar in ``input_range`` to an embedding: sinusoid, SiLU, two linear layers.

    The range enters as a rescale before the 1e4-wide sinusoid.
    """

    def __init__(self, dim: int, input_range: Tuple[float, float] = (0.0, 1.0)) -> None:
        super().__init__()
        self.dim = dim
        self.range_min, self.range_max = input_range
        self.mlp_in = QuantizedLinear(dim, dim, bias=True)
        self.mlp_out = QuantizedLinear(dim, dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        scaled = 1e4 * (x - self.range_min) / (self.range_max - self.range_min)
        emb = sinusoidal_embedding(scaled, self.dim).to(self.mlp_in.weight.dtype)
        return self.mlp_out(F.silu(self.mlp_in(emb)))


class Ideogram46Sequence(NamedTuple):
    """What every forward of one run shares, built once by :meth:`Ideogram46.build_sequence`.

    ``prefix`` is the embedded text and reference tokens; ``target_offset`` is the constant
    added to the target tokens each step. ``positions`` is the ``[L, 3]``
    ``(time, row, column)`` coordinate of every token, which the adapter turns into a
    rotary table through :attr:`Ideogram46.pe_embedder`. ``grid`` is the target's latent
    shape.
    """

    prefix: Optional[Tensor]
    target_offset: Tensor
    positions: Tensor
    grid: Tuple[int, int]

    @property
    def prefix_length(self) -> int:
        return 0 if self.prefix is None else self.prefix.shape[1]


class Ideogram46(nn.Module):
    """The Ideogram 4.6 transformer: :meth:`build_sequence` once per run, :meth:`forward`
    once per step. ``forward`` takes and returns the packed latent, so the velocity needs
    no unpacking either side.
    """

    def __init__(self, params: Ideogram46Params) -> None:
        super().__init__()
        emb_dim = params.emb_dim
        self.params = params
        self.in_channels = params.in_channels
        self.out_channels = params.out_channels
        # Channels of one latent cell: a target token carries all 128, a reference token
        # the 512 of its 2x2 block.
        self.ae_channels = params.in_channels // (PATCH_SIZE * PATCH_SIZE)

        self.input_proj = QuantizedLinear(params.in_channels, emb_dim, bias=True)
        self.llm_cond_norm = RMSNorm(params.context_in_dim, eps=COND_NORM_EPS)
        self.llm_cond_proj = QuantizedLinear(params.context_in_dim, emb_dim, bias=True)
        self.t_embedding = ScalarEmbedder(emb_dim)
        self.adaln_proj = QuantizedLinear(emb_dim, params.adaln_dim, bias=True)

        # Row 1 marks the target, row 0 everything else; the second indicator marks the
        # references out of that "everything else".
        self.embed_image_indicator = nn.Embedding(2, emb_dim)
        self.ref_latent_proj = QuantizedLinear(params.ref_in_channels, emb_dim, bias=True)
        self.reference_latent_indicator = nn.Embedding(2, emb_dim)

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    emb_dim,
                    params.mlp_dim,
                    params.num_heads,
                    params.adaln_dim,
                    eps=params.norm_eps,
                )
                for _ in range(params.num_layers)
            ]
        )
        self.final_layer = FinalLayer(emb_dim, params.out_channels, params.adaln_dim)
        self.pe_embedder = RopeCache(
            interleaved_mrope(params.head_dim, params.rope_theta, params.mrope_section)
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    # ------------------------------------------------------------ sequence
    def build_sequence(
        self,
        context: Tensor,
        grid: Tuple[int, int],
        refs: Sequence[Tensor] = (),
    ) -> Ideogram46Sequence:
        """Embed the prompt and the references and lay the whole sequence out.

        ``context`` is the conditioner's taps, ``[B, L, context_in_dim]``; each entry of
        ``refs`` is one reference's packed latent, ``[B, in_channels, h, w]``. ``grid`` is
        the target's latent ``(height, width)``, which fixes every position in the
        sequence and so is asked for up front rather than inferred from the noise.

        A reference takes the prompt's trailing assistant tokens with it.
        """
        rows = self.embed_image_indicator.weight
        ref_rows = self.reference_latent_indicator.weight
        if refs:
            context = context[:, :-ASSISTANT_PROMPT_TOKENS]
        text_length = context.shape[1]

        # Three contiguous token classes, and both indicators are lookups in the same two
        # rows, so each class carries their sum folded into its own tokens.
        parts = []
        if text_length:
            parts.append(
                self.llm_cond_proj(self.llm_cond_norm(context)) + rows[0] + ref_rows[0]
            )
        ref_grids = []
        for ref in refs:
            tokens, height, width = self.ref_tokens(ref)
            parts.append(self.ref_latent_proj(tokens) + rows[0] + ref_rows[1])
            ref_grids.append((height, width))

        positions = []
        if text_length:
            positions.append(broadcast_positions(text_length, 3, device=self.device))
        # Qwen-VL's rule: a reference grid starts one position past the previous one's
        # extent — the first right where the text ended — with the offset landing on all
        # three axes, so a reference sits ahead of the text and behind the target on each.
        start = text_length
        for height, width in ref_grids:
            positions.append(
                grid_positions([1, height, width], start=[start] * 3, device=self.device)
            )
            start += max(height, width) + 1
        positions.append(
            grid_positions(
                [1, grid[0], grid[1]],
                start=[IMAGE_POSITION_OFFSET] * 3,
                device=self.device,
            )
        )

        return Ideogram46Sequence(
            prefix=None if not parts else torch.cat(parts, dim=1),
            target_offset=rows[1] + ref_rows[0],
            positions=torch.cat(positions),
            grid=grid,
        )

    # ------------------------------------------------------------ denoise step
    def forward(self, x: Tensor, t: Tensor, seq: Ideogram46Sequence, pe: Tuple[Tensor, Tensor],
                sol: Optional[SolAttention] = None) -> Tensor:
        """The velocity of the whole latent, in ``x``'s own packed layout.

        ``t`` is the flow timestep, 1 at pure noise and 0 at the clean image. The
        checkpoint was trained on the complement of that axis — upstream integrates in the
        x0 weight, starting at 0 with pure noise — so the scalar embedder is fed ``1 - t``
        and the head's answer, arriving in that axis, is negated back into this one.

        ``pe`` is this branch's rotary table for ``seq.positions``.
        """
        tokens = self.input_proj(img_tokens(x)) + seq.target_offset
        if seq.prefix is not None:
            tokens = torch.cat((seq.prefix.to(tokens.dtype), tokens), dim=1)

        adaln = F.silu(self.adaln_proj(self.t_embedding(1.0 - t)))
        if adaln.dim() == 2:
            # One row per run, broadcast over the sequence: no per-token modulation here.
            adaln = adaln.unsqueeze(1)

        for block in self.layers:
            mark_token_axis(tokens, *pe)
            tokens = block(tokens, adaln, pe, sol)

        out = self.final_layer(tokens[:, seq.prefix_length:], adaln)
        return -tokens_to_img(out, seq.grid[0], seq.grid[1])

    # ------------------------------------------------------------ tokens
    def ref_tokens(self, ref: Tensor) -> Tuple[Tensor, int, int]:
        """One reference's packed latent -> tokens, plus the token grid they span.

        A reference token is a 2x2 block of latent cells laid out ``(row cell, patch row,
        column cell, patch column, channel)``, so its 512 dims cover the 32x32 pixels its
        rope position stands for. An odd latent side is wrapped up to even first
        (:func:`pad_to_patch_size`), which makes the grid ``ceil`` rather than ``floor``.
        """
        ref = pad_to_patch_size(ref, (PATCH_SIZE, PATCH_SIZE))
        height, width = ref.shape[-2] // PATCH_SIZE, ref.shape[-1] // PATCH_SIZE
        tokens = ref.view(
            -1,
            self.ae_channels,
            PATCH_SIZE,
            PATCH_SIZE,
            height,
            PATCH_SIZE,
            width,
            PATCH_SIZE,
        )
        tokens = tokens.permute(0, 4, 6, 5, 2, 7, 3, 1)
        return tokens.reshape(ref.shape[0], height * width, -1), height, width


def img_tokens(latents: Tensor) -> Tensor:
    """The packed latent ``[B, 128, H, W]`` -> one token per cell, ``[B, H*W, 128]``.

    A permutation of channels alone, no patchify: the 128 of a cell are its 32 AE channels
    at each of a 2x2 patch's places, and a token puts those places first.
    """
    batch, channels, height, width = latents.shape
    # (B, c, pi, pj, H, W) -> (B, H, W, pi, pj, c)
    x = latents.view(batch, channels // (PATCH_SIZE * PATCH_SIZE), PATCH_SIZE, PATCH_SIZE,
                     height, width).permute(0, 4, 5, 2, 3, 1)
    return x.reshape(batch, height * width, channels)


def tokens_to_img(tokens: Tensor, height: int, width: int) -> Tensor:
    """:func:`img_tokens` backwards: ``[B, H*W, 128]`` -> ``[B, 128, H, W]``."""
    batch, _, channels = tokens.shape
    # (B, H, W, pi, pj, c) -> (B, c, pi, pj, H, W)
    x = tokens.reshape(batch, height, width, PATCH_SIZE, PATCH_SIZE,
                       channels // (PATCH_SIZE * PATCH_SIZE)).permute(0, 5, 3, 4, 1, 2)
    return x.reshape(batch, channels, height, width)


def pad_to_patch_size(latents: Tensor, patch_size: Tuple[int, int]) -> Tensor:
    """Round each spatial side up to a whole patch, padding circularly on the right: a
    reference with an odd latent side gets the image's own edge, not a border of zeros.
    """
    pads = [(-size) % patch for size, patch in zip(latents.shape[-2:], patch_size)]
    if not any(pads):
        return latents
    return F.pad(latents, [p for pad in reversed(pads) for p in (0, pad)], mode="circular")


def interleaved_mrope(head_dim: int, theta: float, section: Tuple[int, int, int]):
    """Builder for Qwen3-VL's interleaved MRoPE in the split-half convention: ``positions
    -> (cos, sin)``, each ``[1, 1, L, head_dim // 2]``, for ``positions`` an ``[L, 3]``
    ``(time, row, column)`` tensor with no batch axis.

    Slot ``i`` of the ``head_dim // 2`` angles takes axis ``i % 3`` for the first
    ``3 * section[axis]`` slots and the time axis everywhere else — the released
    ``(24, 20, 20)`` cycles time, height, width over the first 60 slots and leaves the rest
    to time, so a token with no spatial position still rotates as a Qwen3-VL token would.
    Angles come back at half the rotated width because
    :func:`~thenoise.utils.rope.apply_rope_split_half` turns the pair ``(i, i + half)``.
    """

    def build(positions: Tensor) -> Tuple[Tensor, Tensor]:
        inv_freq = 1.0 / (
            theta
            ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device)
                / head_dim
            )
        )
        per_axis = torch.einsum("la,f->alf", positions.to(torch.float32), inv_freq)
        angles = per_axis[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            slots = slice(offset, section[axis] * 3, 3)
            angles[..., slots] = per_axis[axis][..., slots]
        return angles.cos()[None, None], angles.sin()[None, None]

    return build


__all__ = [
    "ASSISTANT_PROMPT_TOKENS",
    "COND_NORM_EPS",
    "IMAGE_POSITION_OFFSET",
    "NORM_EPS",
    "PATCH_SIZE",
    "Attention",
    "FinalLayer",
    "Ideogram46",
    "Ideogram46Params",
    "Ideogram46Sequence",
    "ScalarEmbedder",
    "TransformerBlock",
    "img_tokens",
    "interleaved_mrope",
    "pad_to_patch_size",
    "sinusoidal_embedding",
    "tokens_to_img",
]

"""The stores a full-precision projection wants its weight kept in.

A projection much wider out than in reads its weight rather than its activation when the
stream is short, and ``F.linear`` reads that weight strided by the row it is stored in.
Storing the same numbers the other way round — ``W`` kept as ``Wᵀ``, with ``W``'s shape —
hands the GEMM the operand it wants. That is the relayed store.

A weight kept row-major has a second problem: a row pitch that is a multiple of a large
power of two puts every row of a GEMM tile on the same few cache sets, and the GEMM reads
its tiles at a fraction of its rate. Keeping the rows a little wider than the weight —
the same shape, viewed out of a padded store — spreads them. That is the padded store.

The loader applies both as the weights land, for the models that ask. Which ask is written
down once each, as ``RELAY_STORES`` and ``PAD_STORES`` in the ``thenoise.dit`` module that
loads that transformer, and ``bench-scripts/block_bench.py`` reads those: a photographed
block has to carry the store a load would leave it in, on the backend the photograph is
taken on.

Not in ``thenoise.dit.quantized``, where the projections live: that module imports the
loader, and the loader is what needs this.
"""
from __future__ import annotations

import torch

#: The only backend these layout penalties were measured on; elsewhere the copies the
#: rules buy would be pure cost.
LAYOUT_PENALTY = torch.version.hip is not None

#: The out-to-in ratio from which a projection's GEMM is reading its weight, measured on
#: gfx1151. The ratio alone does not decide a model: ``moss_image``'s joint block is about
#: 1% worse at these widths, so each model asks for the store at load rather than inheriting
#: it from this bound.
TRANSPOSE_MIN_RATIO = 3.0


def stores_weight_transposed(in_features: int, out_features: int) -> bool:
    """Whether a full-precision projection of these widths wants its weight the other way.

    ``F.linear`` reads the weight as ``[K, N]``, strided by its stored row: with N much
    larger than K and few rows to amortise the read, that read is the GEMM's traffic.
    """
    return LAYOUT_PENALTY and out_features >= TRANSPOSE_MIN_RATIO * in_features


def weight_relayed(weight: torch.Tensor) -> torch.Tensor:
    """``weight``'s own numbers in the store a wide-output projection wants, or ``weight``.

    Shape and values are unchanged, so anything reading ``module.weight`` by shape —
    ``F.linear``, a LoRA delta, a quantizer — sees what it expected, and no checkpoint
    changes. Only a plain row-major floating-point store is relayed: a quantized weight is
    a different tensor in front of a different kernel, and a weight already strided was laid
    out by someone else.

    Moves and dtype casts preserve the resulting strides, so the store is applied once where
    the weights land rather than by a hook on every module door.
    """
    if (weight.dim() != 2 or not weight.is_floating_point()
            or weight.stride(-1) != 1
            or not stores_weight_transposed(weight.shape[-1], weight.shape[-2])):
        return weight
    return weight.t().contiguous().t()


#: Row pitch, in bytes, from which a row-major weight's rows alias in the GEMM's caches.
#: Measured on gfx1151 with hipBLASLt at Ideogram 4.6's and Qwen-Image 2.1's shapes (4352
#: rows): padded, a 12288-wide input projects at 32-33 TF/s against 27-28 kept packed, a
#: 4096-wide one at ~33 against ~31, a 4608-wide one at 39-41 against 36-38. Relayed weights
#: are not padded; their pitch is the output width and they measured no better for it.
PAD_MIN_PITCH_BYTES = 8192
#: What a padded row adds: 256 bytes, which keeps every row 128-byte aligned. Narrower pads
#: (16 to 64 bytes) recover less, and a pad that is not a multiple of 128 bytes loses it.
PAD_ELEMENTS = 128


def stores_weight_padded(weight: torch.Tensor) -> bool:
    """Whether ``weight`` is a packed row-major store whose pitch wants padding."""
    return (LAYOUT_PENALTY and weight.dim() == 2 and weight.is_floating_point()
            and weight.stride(-1) == 1 and weight.stride(-2) == weight.shape[-1]
            and weight.shape[-1] * weight.element_size() >= PAD_MIN_PITCH_BYTES)


def has_padded_store(weight: torch.Tensor) -> bool:
    """Whether ``weight`` is a row-major view of rows wider than itself."""
    return (weight.dim() == 2 and weight.stride(-1) == 1
            and weight.stride(-2) > weight.shape[-1] and weight.shape[-2] > 1)


def weight_padded(weight: torch.Tensor) -> torch.Tensor:
    """``weight``'s own numbers in rows :data:`PAD_ELEMENTS` wider, or ``weight``.

    Like the relay, shape and values are unchanged: ``F.linear``, a LoRA delta added in
    place and a quantizer reading by shape all see the weight they expected. Unlike it, the
    store is not dense, so a move or a dtype cast answers it with a packed copy; the module
    holding it puts it back (``QuantizedLinear._apply``). The pad is zeroed, never read.
    """
    if not stores_weight_padded(weight):
        return weight
    rows, cols = weight.shape
    store = torch.zeros(rows, cols + PAD_ELEMENTS, dtype=weight.dtype, device=weight.device)
    store[:, :cols] = weight
    return store[:, :cols]


__all__ = ["LAYOUT_PENALTY", "PAD_ELEMENTS", "PAD_MIN_PITCH_BYTES", "TRANSPOSE_MIN_RATIO",
           "has_padded_store", "stores_weight_padded", "stores_weight_transposed",
           "weight_padded", "weight_relayed"]

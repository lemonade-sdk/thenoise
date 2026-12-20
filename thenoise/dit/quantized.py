"""Reusable quantized linear projection.

``QuantizedLinear`` is a drop-in replacement for ``nn.Linear``. A layer runs either
BF16 (``weight`` is an ``nn.Parameter``) or a quantized scheme, in which case
``weight`` is a ``comfy_kitchen.tensor.QuantizedTensor`` buffer — it cannot be a
Parameter, since PyTorch forbids gradients on integer tensors.

The module is layout-agnostic: the GEMM goes to whichever kernel the weight's layout
answers with. Two of those answers are plain Python functions whose device backends
take raw pointers, so they run inside a ``torch.library`` op here rather than under
``torch.compile``'s trace -- see ``_LINEAR_OPS``. A full-precision weight stays an
ordinary ``F.linear``, where inductor can fuse it with its neighbours.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from comfy_kitchen.tensor import (
    AsymW4A8Int8Layout,
    QuantizedTensor,
    TensorCoreFP8Layout,
    TensorWiseINT8Layout,
    w4a8_int8_linear,
)

try:  # older comfy_kitchen builds lack the multi-weight INT8 op
    from comfy_kitchen.tensor import (
        int8_linear_multi,
        int8_linear_multi_fuses,
        int8_linear_multi_operands,
    )
except ImportError:  # pragma: no cover - depends on the installed comfy_kitchen
    int8_linear_multi = int8_linear_multi_fuses = int8_linear_multi_operands = None

from thenoise.utils.device import int8_float32_preferred, int_mm_supported
from thenoise.utils.layout import LAYOUT_PENALTY, has_padded_store, weight_padded
from thenoise.utils.loader import restore_quantized_layer
from thenoise.utils.lora import Dense, Factors, Kron, LowRank, LoraMode
from thenoise.utils.safetensors import restore_plain_layer

#: What a quantized GEMM emits, carried across the op boundary as an index because
#: ``torch.library`` has no schema type for ``torch.dtype``.
GEMM_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16, torch.float32)


@torch.library.custom_op("thenoise::w4a8_linear", mutates_args=())
def _w4a8_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: Optional[torch.Tensor],
    correction: Optional[torch.Tensor],
    decode_lut: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    out_dtype: int,
    group_size: int,
    convrot_groupsize: int,
    mma_packed: bool,
) -> torch.Tensor:
    """The grouped W4A8 GEMM, opaque to dynamo (see ``_LINEAR_OPS``)."""
    return w4a8_int8_linear(
        x, qdata, s_rel, s_channel, codebook=codebook, correction=correction, bias=bias,
        group_size=group_size, convrot_groupsize=convrot_groupsize,
        out_dtype=GEMM_DTYPES[out_dtype], mma_packed=mma_packed, decode_lut=decode_lut,
    )


@_w4a8_linear.register_fake
def _(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: Optional[torch.Tensor],
    correction: Optional[torch.Tensor],
    decode_lut: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    out_dtype: int,
    group_size: int,
    convrot_groupsize: int,
    mma_packed: bool,
) -> torch.Tensor:
    return torch.empty(*x.shape[:-1], qdata.shape[0],
                       dtype=GEMM_DTYPES[out_dtype], device=x.device)


def _fp8_tensor(data: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> QuantizedTensor:
    """Re-wrap FP8 storage so the layout's own linear dispatch answers for it."""
    return QuantizedTensor(data, "TensorCoreFP8Layout", TensorCoreFP8Layout.Params(
        scale=scale, orig_dtype=dtype, orig_shape=tuple(data.shape)))


@torch.library.custom_op("thenoise::fp8_linear", mutates_args=())
def _fp8_linear(
    x: torch.Tensor,
    x_scale: Optional[torch.Tensor],
    qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: int,
) -> torch.Tensor:
    """The FP8 GEMM, opaque to dynamo (see ``_LINEAR_OPS``). ``x`` is FP8 storage under
    ``x_scale`` when the activations were quantized, and the activation itself when they
    were not -- which is what decides between the FP8 kernel and a dequantized matmul."""
    dtype = GEMM_DTYPES[out_dtype]
    if x_scale is not None:
        x = _fp8_tensor(x, x_scale, dtype)
    return F.linear(x, _fp8_tensor(qdata, weight_scale, dtype), bias)


@_fp8_linear.register_fake
def _(
    x: torch.Tensor,
    x_scale: Optional[torch.Tensor],
    qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: int,
) -> torch.Tensor:
    return torch.empty(*x.shape[:-1], qdata.shape[0],
                       dtype=GEMM_DTYPES[out_dtype], device=x.device)


#: Layouts whose GEMM this module hides from dynamo.
#:
#: comfy_kitchen already exposes INT8 as a fake-registered custom op
#: (``comfy_kitchen::int8_linear``), so an INT8 weight is one opaque node on its own and
#: stays on ``F.linear``. W4A8 and FP8 reach their kernels through plain functions: under
#: ``torch.compile`` dynamo inlines them and the backend then asks a FakeTensor for its
#: data pointer -- a hard error for W4A8, and for FP8 an exception their own handler
#: swallows into a permanently dequantized graph.
#:
#: The ops take storage tensors, never the ``QuantizedTensor``: a tensor subclass crossing
#: a custom-op boundary arrives already dequantized, which would defeat the point silently.
_LINEAR_OPS = (AsymW4A8Int8Layout, TensorCoreFP8Layout)


#: The row pitch, in bytes, from which a full-precision GEMM pays for how its operand is
#: laid out, and the elements added to a row once it does. The pitch is the reduction length
#: — the operand is the activation — so the penalty arrives by width rather than by model,
#: and only where a full-precision activation is read. Where the bound sits, and what each
#: width gave back, belongs to the ``pitch_pad`` arm of ``bench-scripts/block_probe.py``:
#: that is where the sweep was run and where moving this bound gets priced.
PITCH_MIN_BYTES = 24576
PITCH_PAD_ELEMENTS = 8

#: Fewer rows than this, and the tile effect the widening cures is not what the GEMM's time
#: is made of. The bound sits between 512 and 1024 rows, which is the image and video
#: streams on one side of it and the text and audio ones on the other.
PITCH_MIN_ROWS = 1024


def pitch_too_wide(x: torch.Tensor) -> bool:
    """Whether ``x`` has enough rows, long enough and squarely enough laid out, to want it.

    Contiguity is part of the test: rows already widened by an earlier projection say so in
    their stride, and copying behind someone else's copy earns nothing.
    """
    if x.dim() < 2 or x.numel() // x.shape[-1] < PITCH_MIN_ROWS:
        return False
    pitch = x.stride(-2) * x.element_size()
    return pitch >= PITCH_MIN_BYTES and pitch == x.shape[-1] * x.element_size()


def pitch_padded(x: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``x`` in rows ``PITCH_PAD_ELEMENTS`` wider, when its rows are wide in the slow way.

    Sixteen bytes per row break whatever bank or set conflict costs the GEMM its rate. In a
    compiled block Inductor folds the write into whatever produced the rows, so this is a
    wider allocation rather than another kernel.

    Against a padded-store ``weight``, ``x`` takes that store's pad instead. Which ``x``
    gets widened does not change.
    """
    if not LAYOUT_PENALTY or x.device.type != "cuda" or not pitch_too_wide(x):
        return x
    pad = PITCH_PAD_ELEMENTS
    if weight is not None and has_padded_store(weight):
        pad = weight.stride(-2) - weight.shape[-1]
    wide = torch.empty((*x.shape[:-1], x.shape[-1] + pad), dtype=x.dtype, device=x.device)
    wide[..., :x.shape[-1]] = x
    return wide[..., :x.shape[-1]]


def _int8_linear_float32(x: torch.Tensor, weight: QuantizedTensor,
                         bias: Optional[torch.Tensor]) -> torch.Tensor:
    """``x @ weight.T + bias`` for an INT8 weight, in float32, result in ``x``'s dtype.

    A ConvRot weight is stored as ``Q H`` (rotated in groups of ``convrot_groupsize``), so
    ``x (Q H)^T = (x H) Q^T``: the few rows of ``x`` are rotated instead of un-rotating the
    whole weight for every product. The per-row scale multiplies the result.
    """
    params = weight.params
    q, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
    x32 = x.float()
    # Autocast would round both products down to its own dtype again.
    with torch.autocast(device_type=x.device.type, enabled=False):
        if getattr(params, "convrot", False):
            from comfy_kitchen.tensor.int8_utils import _build_hadamard

            group = params.convrot_groupsize
            h = _build_hadamard(group, device=x32.device, dtype=torch.float32)
            x32 = (x32.reshape(-1, x32.shape[-1] // group, group) @ h).reshape(x32.shape)
        y = F.linear(x32, q.float()) * scale.float().reshape(-1)
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype)


class QuantizedLinear(nn.Module):
    """Linear projection that runs BF16 (default) or a quantized scheme.

    A LoRA is baked into the weight, or kept as a branch on top of the quantized GEMM
    when its delta is finer than this layer's requantization step.
    """

    #: Below this delta-RMS / ``quant_step()`` ratio a bake would not survive.
    #: Calibrated against real INT8+ConvRot checkpoints.
    LORA_BAKE_MIN_RATIO = 0.1

    lora_kinds = (LowRank, Kron, Dense)

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Cast to the compute dtype by the adapter, or replaced at load time. The store
        # arrives with the weights: a module built here holds the checkpoint's own order.
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self._reset_parameters()
        self._quantized = False
        # The input scale belongs to the quantized layer, not to its loader.
        self.register_buffer("input_scale", None, persistent=False)
        # Runtime LoRA branch: a child module, so it follows this one across devices
        # and dtype casts. Registered empty here: an attribute that only appears later
        # costs dynamo an extra graph.
        self.register_module("_lora_branch", None)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        # The relayed and padded stores are runtime layouts, not formats, and safetensors
        # refuses a strided tensor outright. With ``keep_vars`` the entry is the parameter
        # itself and other code holds that identity, so it stays as it is.
        weight = destination.get(f"{prefix}weight")
        if (not keep_vars and isinstance(weight, torch.Tensor)
                and (weight.stride(-1) != 1 or has_padded_store(weight))):
            destination[f"{prefix}weight"] = weight.contiguous()

    def _apply(self, fn, recurse=True):
        # A move or cast packs a padded store (it is not dense); re-pad the same parameter.
        padded = isinstance(self.weight, nn.Parameter) and has_padded_store(self.weight)
        super()._apply(fn, recurse)
        weight = self.weight
        if padded and isinstance(weight, nn.Parameter) and not has_padded_store(weight):
            weight.data = weight_padded(weight.data)
        return self

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def load_quantized(
        self, qt: QuantizedTensor, *, input_scale: torch.Tensor | None = None,
    ) -> None:
        """Install a quantized weight and its optional calibrated FP8 input scale.

        The weight becomes a buffer; the non-persistent input scale follows it
        across devices without becoming part of the checkpoint state.
        """
        del self.weight
        self.register_buffer("weight", qt)
        self._quantized = True
        self.input_scale = input_scale.reshape(()) if input_scale is not None else None

    # ------------------------------------------------------------------- LoRA

    def quant_step(self) -> Optional[torch.Tensor]:
        """This layer's requantization step per output row, or None if unknown.

        The int8 exporter stores ``scale = absmax / 127`` per row (ConvRot rotates
        within groups and an orthogonal rotation keeps norms), so the stored scale
        *is* the step; a per-tensor scale broadcasts.

        The grouped W4A8 export decodes a stored codebook under a per-group and a
        per-row scale, so its step is the codebook's mean spacing under the row's mean
        group scale. That puts the two layouts' steps on one footing: measured on real
        weights, each grid stops carrying a baked delta at about the same multiple of
        its own step. A 6-bit export ships no codebook, so there is nothing to measure.
        """
        qt = self.weight
        if not isinstance(qt, QuantizedTensor):
            return None
        if qt.layout_cls is TensorWiseINT8Layout:
            scale = getattr(qt.params, "scale", None)
            if not isinstance(scale, torch.Tensor) or scale.numel() not in (1, self.out_features):
                return None
            step = scale.detach().to(torch.float32).reshape(-1)
            return step.expand(self.out_features) if step.numel() == 1 else step
        if qt.layout_cls is AsymW4A8Int8Layout:
            params = qt.params
            book = params.codebook
            if (params.s_channel is None or book is None or book.numel() < 2
                    or params.scale.shape[0] != self.out_features):
                return None
            spacing = (book.max() - book.min()) / (book.numel() - 1)
            step = params.s_channel * params.scale.float().mean(dim=1) * spacing
            return step.detach().to(torch.float32).reshape(-1)
        return None

    def _bake_ratio(self, factors: Factors, step: torch.Tensor) -> torch.Tensor:
        """How wide a LoRA is against this layer's step: ``rms(delta) / step``.

        Only rows the delta actually touches are counted: a fused ``qkv``/``gate_up``
        receives a partial delta.

        NaN (a zero delta) reads as "bake".
        """
        row_sq = factors.row_sq()
        step = step.to(row_sq.device).reshape(-1)
        keep = (row_sq > 0) & (step > 0)
        rows = keep.sum().clamp_min(1)
        rms = (row_sq * keep).sum().div(rows).div(self.in_features).sqrt()
        return rms / (step * keep).sum().div(rows)

    def apply_lora(self, factors: Factors) -> LoraMode:
        """Carry a LoRA the best way this layer can, and report which way that was.

        Baking is free at every step, so it stays the default; only a delta finer
        than ``quant_step()`` goes to the runtime branch — never a sum carrying a
        dense addend, which a rank-sized branch cannot express. Bias addends land
        on the float bias beside the requantized weight and go back by reload.
        """
        self.clear_runtime_lora()  # a leftover branch would stack on top of a bake
        parts = getattr(factors, "adapters", None)
        if parts is None:  # a single low-rank factor pair: all matrix, nothing stated
            dense, has_matrix, has_bias = (), True, False
        else:
            dense = [a for a in parts if isinstance(a, Dense)]
            has_matrix = any(not isinstance(a, Dense) or a.weight is not None
                             for a in parts)
            has_bias = any(a.bias is not None for a in dense)
        if self._quantized and not dense:
            step = self.quant_step()
            if step is not None and self._bake_ratio(factors, step) < self.LORA_BAKE_MIN_RATIO:
                self.set_runtime_lora(factors)
                return LoraMode.RUNTIME
        if has_matrix:
            delta = factors.delta(self.weight.device, self.weight.dtype)
            if not self._quantized:
                self.weight.data.add_(delta)
            else:
                self.bake_lora(delta)
        if has_bias:
            if self.bias is None:
                raise ValueError("a dense bias lands on a layer without one")
            for a in dense:
                if a.bias is not None:
                    self.bias.data.add_(a._scaled(a.bias).to(self.bias))
        if self._quantized:
            return LoraMode.RELOADED
        return LoraMode.BAKED if not dense else LoraMode.RELOADED

    def bake_lora(self, delta: torch.Tensor) -> None:
        """Bake a ``[out, in]`` delta into the quantized weight (any layout).

        Dequantizes, adds, and requantizes with this layer's preserved layout
        profile, so the runtime forward stays a single quantized GEMM.
        """
        if self._lora_branch is not None:
            raise RuntimeError(
                "cannot bake a LoRA into a layer that already has a runtime LoRA"
            )
        qt = self.weight
        weight = qt.dequantize()
        self._set_quantized(qt.requantize_from_float(weight + delta.to(weight.dtype)))

    def set_runtime_lora(self, factors: Factors) -> None:
        """Keep a LoRA as an add-on to the quantized GEMM, leaving the weight
        bit-identical."""
        self._lora_branch = factors.runtime_branch(self.weight.device, self.weight.dtype)

    def clear_runtime_lora(self) -> None:
        """Drop the runtime branch, which restores the layer exactly."""
        self._lora_branch = None

    def undo_lora(self, checkpoint: Optional[str], raw_key: Optional[str]) -> None:
        """Undo a baked LoRA by reloading this layer's originals from the checkpoint."""
        if not checkpoint or not raw_key:
            raise RuntimeError(
                "cannot undo a baked quantized LoRA: no checkpoint was recorded behind"
                " this layer, so it has no originals to reload"
            )
        if self._quantized:
            restore_quantized_layer(self, checkpoint, raw_key)
        else:
            restore_plain_layer(self, checkpoint, raw_key)

    def _set_quantized(self, qt: QuantizedTensor) -> None:
        """Overwrite the quantized ``weight`` buffer in place (preserving identity)."""
        self.weight.copy_(qt)

    def _gemm(self, x: torch.Tensor, weight: QuantizedTensor, bias: Optional[torch.Tensor],
              out_dtype: torch.dtype) -> torch.Tensor:
        """``x @ weight.T + bias`` for a quantized weight, opaque where dynamo needs it.

        A layout outside ``_LINEAR_OPS`` (or one the file stored transposed, which no op
        here reads) keeps the plain dispatch, which is correct in eager and fails loudly
        under ``torch.compile`` rather than building the wrong graph.
        """
        params = weight.params
        if (weight.layout_cls is TensorWiseINT8Layout and int8_float32_preferred(x.device)
                and not getattr(params, "transposed", False)):
            # No VNNI: ``torch._int_mm`` has no fast path on this processor, float32 does.
            return _int8_linear_float32(x, weight, bias)
        if weight.layout_cls is TensorWiseINT8Layout and not int_mm_supported(x.device):
            # The INT8 eager handler re-enters _int_mm below sm_75 unless we dequantize.
            # W4A8 eager does not use _int_mm and needs no escape hatch.
            return F.linear(x, weight.dequantize(), bias)
        if weight.layout_cls not in _LINEAR_OPS or getattr(params, "transposed", False):
            return F.linear(x, weight, bias)
        if weight.layout_cls is AsymW4A8Int8Layout:
            qdata, s_rel, s_channel, correction, codebook = (
                AsymW4A8Int8Layout.get_plain_tensors(weight))
            return torch.ops.thenoise.w4a8_linear(
                x, qdata, s_rel, s_channel, codebook, correction, params.decode_lut, bias,
                GEMM_DTYPES.index(out_dtype), params.group_size, params.convrot_groupsize,
                params.mma_packed)
        if weight.layout_cls is TensorCoreFP8Layout:
            qdata, weight_scale = TensorCoreFP8Layout.get_plain_tensors(weight)
            activations, x_scale = (x, None)
            if isinstance(x, QuantizedTensor) and x.layout_cls is TensorCoreFP8Layout:
                activations, x_scale = TensorCoreFP8Layout.get_plain_tensors(x)
            return torch.ops.thenoise.fp8_linear(
                activations, x_scale, qdata, weight_scale, bias,
                GEMM_DTYPES.index(out_dtype))
        return F.linear(x, weight, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if not isinstance(weight, QuantizedTensor):
            # Full precision stays an ordinary ``F.linear``: an op boundary here would cut
            # the layer off from the elementwise fusion around it. Widening the operand's
            # rows is pointwise, so it is not one.
            y = F.linear(pitch_padded(x, weight), weight, self.bias)
        elif self.input_scale is not None:
            # Only quantized layers loaded with calibrated FP8 input scaling take
            # this path; all others use the standard linear dispatch.
            scale = self.input_scale
            original_shape = x.shape
            flat = x.reshape(-1, original_shape[-1])
            # FP8 matrix kernels require FP16/BF16 bias, independent of
            # the checkpoint's original bias dtype.
            compute_dtype = (
                flat.dtype if flat.dtype in (torch.float16, torch.bfloat16)
                else torch.bfloat16
            )
            qx = QuantizedTensor.from_float(
                flat.to(compute_dtype), "TensorCoreFP8Layout", scale=scale
            )
            bias = self.bias.to(compute_dtype) if self.bias is not None else None
            y = self._gemm(qx, weight, bias, compute_dtype)
            if self._lora_branch is not None:
                y = y + self._lora_branch(flat)
            return y.to(x.dtype).reshape(*original_shape[:-1], self.out_features)
        else:
            y = self._gemm(x, weight, self.bias, weight.params.orig_dtype)
        if self._lora_branch is not None:
            y = y + self._lora_branch(x)
        return y


def shared_int8_linear(
    x: torch.Tensor, layers: tuple[QuantizedLinear, ...], *, swiglu: bool = False,
) -> Optional[torch.Tensor]:
    """``x`` through INT8 ``layers`` that all read it, quantizing ``x`` once.

    Returns the outputs concatenated, ``[..., sum(out_features)]``, or with ``swiglu``
    ``silu(gate(x)) * up(x)`` for ``(gate, up)`` layers or one ``[gate; up]`` layer, formed
    in the GEMM epilogue. Bitwise equal to running the layers one at a time (for
    ``swiglu``, followed by Inductor's fused silu-mul).

    None, and the caller runs its layers as before, unless: every layer is plain row-major
    INT8 without a bias, a calibrated input scale or a runtime LoRA branch (a baked LoRA is
    fine); the layers agree on width and ConvRot; the device is ROCm; and comfy_kitchen's
    multi-weight kernel takes the shape (``int8_linear_multi_fuses``: gfx1151, from 1024
    rows). Elsewhere the op falls back to per-weight GEMMs and an eager epilogue, slower
    than the caller's compiled one.
    """
    if int8_linear_multi is None or torch.version.hip is None or x.device.type != "cuda":
        return None
    weights = []
    for layer in layers:
        weight = layer.weight
        if (not isinstance(weight, QuantizedTensor)
                or weight.layout_cls is not TensorWiseINT8Layout
                or layer.bias is not None or layer.input_scale is not None
                or layer._lora_branch is not None):
            return None
        weights.append(weight)
    if (int8_linear_multi_operands(weights) is None
            or not int8_linear_multi_fuses(x, weights, swiglu=swiglu)):
        return None
    return int8_linear_multi(x, weights, swiglu=swiglu)


def replace_linears(model: nn.Module) -> None:
    """Replace every ``nn.Linear`` in ``model`` with a drop-in ``QuantizedLinear``.

    Do this while the model is still on meta (inside ``init_empty_weights``) so the
    fresh parameters stay meta.
    """
    for name, module in list(model.named_modules()):
        if module.__class__ is nn.Linear:
            parent_path, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(
                parent,
                attr,
                QuantizedLinear(
                    module.in_features,
                    module.out_features,
                    bias=module.bias is not None,
                ),
            )


__all__ = ["QuantizedLinear", "replace_linears", "shared_int8_linear"]

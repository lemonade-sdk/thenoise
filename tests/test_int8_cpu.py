"""INT8 projections on a processor without VNNI (no GPU needed).

``torch._int_mm`` has no fast path there; the product runs in float32 instead.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from thenoise.dit.quantized import QuantizedLinear
from thenoise.utils import device

from conftest import int8_qt, int8_realistic_pair

IN, OUT = 256, 32
NO_VNNI = {"architecture": "x86_64", "avx512_vnni": False}


@pytest.fixture
def cpu_reports(monkeypatch):
    """Set what torch says about the processor; ``None`` is a torch without the helper."""
    def report(capabilities):
        if capabilities is None:
            monkeypatch.delattr(torch.cpu, "get_capabilities")
        else:
            monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: capabilities)
        device.cpu_has_vnni.cache_clear()

    yield report
    device.cpu_has_vnni.cache_clear()


@pytest.fixture
def no_vnni(monkeypatch, cpu_reports):
    """A processor that reports no VNNI, and an INT8 matrix product that must stay unused."""
    cpu_reports(NO_VNNI)

    def forbidden(*args, **kwargs):
        raise AssertionError("torch._int_mm used on a processor without VNNI")

    monkeypatch.setattr(torch, "_int_mm", forbidden)
    if hasattr(torch, "int8_mm"):
        monkeypatch.setattr(torch, "int8_mm", forbidden)


def _layer(convrot: bool, bias: bool) -> QuantizedLinear:
    torch.manual_seed(0)
    q, scale = int8_realistic_pair((OUT, IN))
    layer = QuantizedLinear(IN, OUT, bias=bias)
    layer.load_quantized(int8_qt(q, scale, convrot=convrot, groupsize=256))
    if bias:
        layer.bias = torch.nn.Parameter(torch.randn(OUT, dtype=torch.bfloat16), requires_grad=False)
    return layer


@pytest.mark.parametrize("convrot", [True, False])
@pytest.mark.parametrize("bias", [True, False])
def test_no_vnni_runs_the_product_in_float32(no_vnni, convrot, bias):
    layer = _layer(convrot, bias)
    x = torch.randn(5, IN, dtype=torch.bfloat16)
    reference = F.linear(x.float(), layer.weight.dequantize().float(),
                         layer.bias.float() if bias else None)
    out = layer(x)

    assert out.dtype == torch.bfloat16
    assert out.shape == (5, OUT)
    # bf16 output rounding (2**-8 relative) is the only difference.
    assert (out.float() - reference).abs().max() <= reference.abs().max() * 2 ** -7


@pytest.mark.parametrize("capabilities, where, preferred", [
    (NO_VNNI, "cpu", True),
    ({"architecture": "x86_64", "avx512_vnni": True}, "cpu", False),
    ({"architecture": "aarch64", "neon": True}, "cpu", False),   # torch does not say: the present path
    (None, "cpu", False),                                        # a torch without the helper
    (NO_VNNI, "cuda:0", False),                                  # a graphics card never takes this path
    (NO_VNNI, "meta", False),
])
def test_float32_only_on_a_processor_without_vnni(cpu_reports, capabilities, where, preferred):
    cpu_reports(capabilities)
    assert device.int8_float32_preferred(torch.device(where)) is preferred


# --- ConvRot weights: rotate the input, do not un-rotate the weight ---------------------

def _exact(layer: QuantizedLinear, x: torch.Tensor) -> torch.Tensor:
    """float32 product with the weight un-rotated in float32 (no bf16 rounding of the weight)."""
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight, dequantize_int8_simple

    q, params = layer.weight._qdata, layer.weight._params
    if getattr(params, "convrot", False):
        w = dequantize_int8_convrot_weight(q, params.scale, params.convrot_groupsize)
    else:
        w = dequantize_int8_simple(q, params.scale)
    y = F.linear(x.float(), w.float())
    return y if layer.bias is None else y + layer.bias.float()


@pytest.mark.parametrize("convrot", [True, False])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("shape", [(5,), (2, 3)])
def test_the_weight_is_not_dequantized_and_the_result_is_exact(no_vnni, monkeypatch, convrot, bias, shape):
    layer = _layer(convrot, bias)
    x = torch.randn(*shape, IN)

    def forbidden(self, *args, **kwargs):
        raise AssertionError("the whole weight was dequantized")

    # Result in float32 so that only the arithmetic is compared: tolerance 1e-5 of the largest value.
    monkeypatch.setattr(type(layer.weight), "dequantize", forbidden)
    out = layer(x)
    ref = _exact(layer, x)

    assert out.shape == (*shape, OUT) and out.dtype == torch.float32
    assert (out - ref).abs().max() <= ref.abs().max() * 1e-5


@pytest.mark.parametrize("convrot", [True, False])
def test_autocast_does_not_round_the_product(no_vnni, convrot):
    layer = _layer(convrot, bias=False)
    x = torch.randn(5, IN)
    ref = _exact(layer, x)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = layer(x)

    assert out.dtype == torch.float32
    assert (out - ref).abs().max() <= ref.abs().max() * 1e-5

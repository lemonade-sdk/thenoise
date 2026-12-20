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


@pytest.fixture
def no_vnni(monkeypatch):
    """A processor that reports no VNNI, and an INT8 matrix product that must stay unused."""
    monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: {"architecture": "x86_64", "avx512_vnni": False})
    clear = getattr(device.cpu_has_vnni, "cache_clear", None) if hasattr(device, "cpu_has_vnni") else None
    if clear:
        clear()

    def forbidden(*args, **kwargs):
        raise AssertionError("torch._int_mm used on a processor without VNNI")

    monkeypatch.setattr(torch, "_int_mm", forbidden)
    if hasattr(torch, "int8_mm"):
        monkeypatch.setattr(torch, "int8_mm", forbidden)
    yield
    if clear:
        clear()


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


def test_vnni_keeps_the_int8_product(monkeypatch):
    monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: {"architecture": "x86_64", "avx512_vnni": True})
    if hasattr(device.cpu_has_vnni, "cache_clear"):
        device.cpu_has_vnni.cache_clear()
    try:
        assert not device.int8_float32_preferred(torch.device("cpu"))
    finally:
        device.cpu_has_vnni.cache_clear()


def test_a_missing_torch_helper_keeps_the_present_path(monkeypatch):
    monkeypatch.delattr(torch.cpu, "get_capabilities")
    device.cpu_has_vnni.cache_clear()
    try:
        assert not device.int8_float32_preferred(torch.device("cpu"))
    finally:
        device.cpu_has_vnni.cache_clear()


def test_another_architecture_keeps_the_present_path(monkeypatch):
    monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: {"architecture": "aarch64", "neon": True})
    device.cpu_has_vnni.cache_clear()
    try:
        assert not device.int8_float32_preferred(torch.device("cpu"))
    finally:
        device.cpu_has_vnni.cache_clear()


def test_a_graphics_card_never_takes_the_processor_path(monkeypatch):
    monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: {"architecture": "x86_64", "avx512_vnni": False})
    device.cpu_has_vnni.cache_clear()
    try:
        assert not device.int8_float32_preferred(torch.device("cuda:0"))
        assert not device.int8_float32_preferred(torch.device("meta"))
    finally:
        device.cpu_has_vnni.cache_clear()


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


@pytest.mark.parametrize("convrot", [True, False])
@pytest.mark.parametrize("bias", [True, False])
def test_it_agrees_with_the_old_path_within_bf16_rounding(no_vnni, convrot, bias):
    layer = _layer(convrot, bias)
    x = torch.randn(7, IN, dtype=torch.bfloat16)
    old = F.linear(x.float(), layer.weight.dequantize().float(), layer.bias.float() if bias else None)
    new = layer(x).float()
    # The old path rounds the un-rotated weight to bf16 (2**-8 relative per value).
    assert (new - old).abs().max() <= old.abs().max() * 2 ** -6

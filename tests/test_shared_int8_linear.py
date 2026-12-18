"""shared_int8_linear: INT8 layers that read one activation, quantized once.

Where comfy_kitchen's multi-weight kernel takes the shape (gfx1151, from 1024 rows) the result
must be bitwise what the layers give one at a time (for SwiGLU, followed by the FP32 silu-mul
with one rounding that inductor fuses); wherever that would not hold or not pay — a runtime
LoRA, a bias, a non-INT8 weight, mixed ConvRot settings, another device, a shape the kernel
does not take — it answers None and the caller runs its layers as before.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from comfy_kitchen.tensor import QuantizedTensor

from thenoise.dit import quantized
from thenoise.dit.quantized import QuantizedLinear, shared_int8_linear
from thenoise.utils.lora import LoraFactors

rocm_only = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip is not None
         and quantized.int8_linear_multi is not None),
    reason="a ROCm device and a comfy_kitchen with int8_linear_multi")


def _multi_kernel_device() -> bool:
    if not (torch.cuda.is_available() and torch.version.hip is not None
            and quantized.int8_linear_multi is not None):
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"


#: Where comfy_kitchen's multi-weight kernel runs, the only place the layers share.
fused_only = pytest.mark.skipif(not _multi_kernel_device(),
                                reason="comfy_kitchen's multi-weight INT8 kernel (gfx1151)")


def _layer(n, k, seed, *, convrot=True, bias=False, device="cuda", quantize=True):
    layer = QuantizedLinear(k, n, bias=bias).to(device=device, dtype=torch.bfloat16)
    g = torch.Generator(device=device).manual_seed(seed)
    w = (torch.randn(n, k, generator=g, device=device) * 0.02).to(torch.bfloat16)
    if quantize:
        kw = dict(convrot=True, convrot_groupsize=256) if convrot else {}
        layer.load_quantized(QuantizedTensor.from_float(
            w, "TensorWiseINT8Layout", per_channel=True, **kw))
    else:
        layer.weight.data.copy_(w)
    return layer


def _act(m, k, device="cuda", dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(1, m, k, generator=g, device=device).to(dtype)


def _silu_mul(gate, up):
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


@fused_only
@torch.inference_mode()
@pytest.mark.parametrize(("m", "convrot"), [(4096, True), (1030, False)])
def test_projections_are_bitwise_the_layers_one_at_a_time(m, convrot):
    k = 1024
    layers = tuple(_layer(1024, k, 10 + i, convrot=convrot) for i in range(3))
    x = _act(m, k)
    out = shared_int8_linear(x, layers)
    assert out is not None
    assert torch.equal(out, torch.cat([layer(x) for layer in layers], dim=-1))


@fused_only
@torch.inference_mode()
@pytest.mark.parametrize("m", [4096, 1030])
def test_swiglu_pair_and_fused_gate_up_layer(m):
    k, n = 1024, 1536
    gate, up = _layer(n, k, 1), _layer(n, k, 2)
    x = _act(m, k)
    assert torch.equal(shared_int8_linear(x, (gate, up), swiglu=True), _silu_mul(gate(x), up(x)))
    fused = _layer(2 * n, k, 3)
    y = fused(x)
    assert torch.equal(shared_int8_linear(x, (fused,), swiglu=True),
                       _silu_mul(y[..., :n], y[..., n:]))


@rocm_only
@torch.inference_mode()
@pytest.mark.parametrize("swiglu", [False, True])
def test_a_shape_the_multi_weight_kernel_does_not_take_declines(swiglu):
    """Short text streams: the op would compose per-weight GEMMs and, for SwiGLU, an eager
    FP32 epilogue, which costs more than the caller's own fused graph; so the caller runs
    its layers. Off gfx1151 every shape declines."""
    k = 1024
    layers = (_layer(512, k, 90), _layer(512, k, 91))
    assert shared_int8_linear(_act(300, k), layers, swiglu=swiglu) is None
    assert shared_int8_linear(_act(1000, k), (_layer(2048, k, 92), _layer(2048, k, 93)),
                              swiglu=swiglu) is None


@rocm_only
@torch.inference_mode()
def test_it_declines_whatever_the_kitchen_would_not_fuse(monkeypatch):
    layers = (_layer(1024, 1024, 94), _layer(1024, 1024, 95))
    asked = []

    def never(x, weights, *, swiglu=False):
        asked.append((tuple(x.shape), len(weights), swiglu))
        return False

    monkeypatch.setattr(quantized, "int8_linear_multi_fuses", never)
    assert shared_int8_linear(_act(4096, 1024), layers, swiglu=True) is None
    assert asked == [((1, 4096, 1024), 2, True)]


@fused_only
@torch.inference_mode()
def test_autocast_matches_the_layers_under_autocast():
    k = 1024
    layers = (_layer(512, k, 20), _layer(512, k, 21))
    x = _act(1024, k, dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = shared_int8_linear(x, layers)
        ref = torch.cat([layer(x) for layer in layers], dim=-1)
    assert out.dtype == torch.bfloat16 and torch.equal(out, ref)


@rocm_only
@torch.inference_mode()
def test_krea_gqa_split_and_runtime_lora_fallback():
    from thenoise.dit.krea2 import mmdit

    attn = mmdit.Attention(1024, heads=8, kvheads=2).cuda().bfloat16()
    attn.wq, attn.wk, attn.wv = (_layer(n, 1024, i) for i, n in enumerate((1024, 256, 256)))
    x = _act(1024, 1024)
    fused = attn(x, share=True)
    assert torch.equal(fused, attn(x))
    down = torch.randn(4, 1024, device="cuda") * 0.01
    up = torch.randn(256, 4, device="cuda") * 0.01
    attn.wv.set_runtime_lora(LoraFactors(down, up))
    assert torch.equal(attn(x, share=True), attn(x))
    assert not torch.equal(fused, attn(x, share=True))
    attn.wv.clear_runtime_lora()
    assert torch.equal(fused, attn(x, share=True))


@fused_only
@torch.inference_mode()
def test_a_runtime_lora_declines_and_clearing_it_restores():
    k, n = 1024, 512
    layers = (_layer(n, k, 30), _layer(n, k, 31))
    x = _act(1024, k)
    g = torch.Generator(device="cuda").manual_seed(5)
    down = torch.randn(4, k, generator=g, device="cuda") * 0.01
    up = torch.randn(n, 4, generator=g, device="cuda") * 0.01
    layers[1].set_runtime_lora(LoraFactors(down, up))
    assert shared_int8_linear(x, layers) is None
    layers[1].clear_runtime_lora()
    assert torch.equal(shared_int8_linear(x, layers), torch.cat([lr(x) for lr in layers], dim=-1))


@rocm_only
@torch.inference_mode()
def test_layers_it_cannot_share_decline():
    k = 1024
    plain = _layer(256, k, 40)
    x = _act(64, k)
    assert shared_int8_linear(x, (plain, _layer(256, k, 41, bias=True))) is None
    assert shared_int8_linear(x, (plain, _layer(256, k, 42, quantize=False))) is None
    assert shared_int8_linear(x, (plain, _layer(256, k, 43, convrot=False))) is None
    assert shared_int8_linear(x.cpu(), (plain,)) is None


@torch.inference_mode()
def test_a_comfy_kitchen_without_the_op_declines(monkeypatch):
    monkeypatch.setattr(quantized, "int8_linear_multi", None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layers = (_layer(128, 256, 70, device=device), _layer(128, 256, 71, device=device))
    assert shared_int8_linear(_act(8, 256, device=device), layers) is None


@torch.inference_mode()
def test_a_cpu_activation_declines_without_a_gpu():
    layers = (_layer(128, 256, 50, device="cpu"), _layer(128, 256, 51, device="cpu"))
    assert shared_int8_linear(_act(8, 256, device="cpu"), layers) is None


@fused_only
@torch.inference_mode()
def test_it_compiles_into_the_caller_graph(monkeypatch):
    import torch._dynamo as dynamo

    k = 1024
    layers = tuple(_layer(1024, k, 60 + i) for i in range(3))
    x = _act(2048, k)
    eager = torch.cat([layer(x) for layer in layers], dim=-1)
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    dynamo.reset()
    try:
        compiled = torch.compile(lambda t: shared_int8_linear(t, layers), fullgraph=True)
        assert torch.equal(compiled(x), eager)
    finally:
        dynamo.reset()

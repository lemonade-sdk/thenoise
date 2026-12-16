"""The exact 256-wide-head attention kernel: when ``attention`` takes it, and what it answers.

The decision runs anywhere; the kernel runs on a device that serves it and is held to an
fp32 reference, through the strided views a fused projection hands over, grouped heads,
ragged lengths and a compiled caller.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from conftest import cuda_only
from thenoise.utils import attention as attn
from thenoise.utils import device as device_mod
from thenoise.utils import wide_head_attention as wide
from thenoise.utils.attention import AttentionParams, attention

pytestmark = pytest.mark.usefixtures("compilation_on")


def _served_here() -> bool:
    """The device question alone, with the switch open: ``kernel_only`` guards tests of the
    kernel, whatever the ambient ``TORCHDYNAMO_DISABLE`` says."""
    if not torch.cuda.is_available():
        return False
    saved, device_mod._compilation = device_mod._compilation, True
    try:
        return wide.wide_head_attention_for(torch.device("cuda:0"))
    finally:
        device_mod._compilation = saved


kernel_only = pytest.mark.skipif(not _served_here(), reason="no device the kernel serves")


def _meta(heads=4, tokens=2048, keys=None, width=wide.HEAD_DIM, kv_heads=None,
          dtype=torch.bfloat16):
    q = torch.empty(1, heads, tokens, width, dtype=dtype, device="meta")
    kv = torch.empty(1, kv_heads or heads, tokens if keys is None else keys, width, dtype=dtype, device="meta")
    return q, kv, kv


def test_only_a_gpu_tensor_is_taken(monkeypatch):
    """A device answer cached for ``cuda:0`` says nothing about a CPU or meta tensor."""
    monkeypatch.setitem(wide._served, 0, True)
    for device in ("meta", "cpu"):
        q, k, v = (torch.empty(t.shape, dtype=t.dtype, device=device)
                   for t in _meta(tokens=1024))
        assert wide.wide_head_attention_serves(q, k, v) is False


@pytest.mark.parametrize("change", [
    dict(width=128), dict(width=192), dict(keys=0), dict(dtype=torch.float32),
    dict(heads=6, kv_heads=4),
])
def test_what_the_kernel_leaves_alone(monkeypatch, change):
    """Narrow heads, empty key runs, fp32 and heads that do not group stay where they were."""
    monkeypatch.setattr(wide, "wide_head_attention_for", lambda device: True)
    q, k, v = _meta(**change)
    assert wide.wide_head_attention_serves(q, k, v) is False
    q, k, v = _meta()
    assert wide.wide_head_attention_serves(q, k, v) is True


def test_gradients_keep_the_differentiable_path(monkeypatch):
    monkeypatch.setattr(wide, "wide_head_attention_for", lambda device: True)
    q, k, v = (torch.empty(1, 2, 1024, wide.HEAD_DIM, dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3))
    assert wide.wide_head_attention_serves(q, k, v) is False
    with torch.no_grad():
        assert wide.wide_head_attention_serves(q, k, v) is True


def test_non_rocm_device_is_refused(monkeypatch):
    monkeypatch.setattr(wide, "_served", {})
    monkeypatch.setattr(torch.version, "hip", None)
    assert wide.wide_head_attention_for(torch.device("cuda:0")) is False


def test_a_machine_that_cannot_compile_refuses_it_too(monkeypatch):
    """``TORCHDYNAMO_DISABLE`` is the launcher's word for "nothing here builds kernels"."""
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setitem(wide._served, 0, True)
    monkeypatch.setattr(device_mod, "_compilation", False)
    assert wide.wide_head_attention_for(torch.device("cuda:0")) is False


@pytest.mark.skipif(wide.triton is None, reason="a torch build without Triton keeps SDPA")
def test_opening_the_switch_hands_the_served_device(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setitem(wide._served, 0, True)
    assert wide.wide_head_attention_for(torch.device("cuda:0")) is True


def test_a_mask_or_dropout_never_reaches_the_kernel(monkeypatch):
    def refused(*a, **k):
        raise AssertionError("the wide-head kernel took a masked or dropped call")

    monkeypatch.setattr(attn, "wide_head_attention_serves", lambda q, k, v: True)
    monkeypatch.setattr(attn, "wide_head_attention", refused)
    monkeypatch.setattr(attn, "int8_attention_kernel",
                        lambda device, head_dim, work: None)
    q, k, v = (torch.randn(1, 2, 8, wide.HEAD_DIM) for _ in range(3))
    mask = torch.ones(1, 1, 1, 8, dtype=torch.bool)
    attention([q, k, v], attn_params=AttentionParams(mask))
    attention([q.clone(), k, v], drop_rate=0.1)


def _route(monkeypatch, seq: int, *, quantized: bool) -> str:
    """Which fast answer a 256-wide call gets at ``seq`` rows, servers both stubbed."""
    taken = []

    def wide_only(q, k, v):
        taken.append("wide")
        return torch.zeros(q.shape[0], q.shape[2], q.shape[1] * q.shape[3],
                           dtype=q.dtype)

    def int8_only(q, k, v):
        taken.append("int8")
        return torch.zeros(q.shape, dtype=q.dtype)

    monkeypatch.setattr(attn, "wide_head_attention_serves", lambda q, k, v: True)
    monkeypatch.setattr(attn, "wide_head_attention", wide_only)
    monkeypatch.setattr(attn, "int8_attention_kernel",
                        lambda device, head_dim, work: int8_only if quantized else None)
    q, k, v = (torch.zeros(1, 2, seq, wide.HEAD_DIM, dtype=torch.bfloat16)
               for _ in range(3))
    attention([q, k, v])
    return taken[0]


def test_the_dispatch_prefers_the_quantized_kernel_past_the_bound(monkeypatch):
    assert _route(monkeypatch, attn.WIDE_MAX_QUERIES, quantized=True) == "wide"
    assert _route(monkeypatch, attn.WIDE_MAX_QUERIES + 1, quantized=True) == "int8"


def test_the_bound_is_waived_where_no_quantized_kernel_exists(monkeypatch):
    """The server answers a servable head at any length -- the road ``exact`` takes
    a wide head: no kernel, and still no SDPA's slow path.
    """
    assert _route(monkeypatch, attn.WIDE_MAX_QUERIES + 1, quantized=False) == "wide"
    assert _route(monkeypatch, 8, quantized=False) == "wide"


def test_length_is_no_part_of_what_the_kernel_can_take(monkeypatch):
    """Eligibility is width, dtype, heads and device; the length bound is the
    dispatch's preference between servers, not a limit of this kernel."""
    monkeypatch.setattr(wide, "wide_head_attention_for", lambda device: True)
    assert wide.wide_head_attention_serves(*_meta(tokens=16896)) is True


# ---------------------------------------------------------------- on a device it serves

def _reference(q, k, v):
    group = q.shape[1] // k.shape[1]
    k, v = (t.repeat_interleave(group, dim=1).float() for t in (k, v))
    out = F.scaled_dot_product_attention(q.float(), k, v)
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


def _fused(batch, tokens, heads, dtype=torch.bfloat16, seed=0):
    """q, k and v as the views of one ``[B, L, 3 * H * D]`` projection."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    qkv = torch.randn(batch, tokens, 3, heads, wide.HEAD_DIM, device="cuda", dtype=dtype,
                      generator=g)
    return [qkv[:, :, i].transpose(1, 2) for i in range(3)]


@cuda_only
@kernel_only
@pytest.mark.parametrize("batch,tokens,heads", [(1, 4129, 18), (2, 1500, 4), (1, 1024, 2), (1, 300, 4)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_matches_fp32_attention(batch, tokens, heads, dtype):
    q, k, v = _fused(batch, tokens, heads, dtype)
    out = attention([q, k, v])
    assert out.shape == (batch, tokens, heads * wide.HEAD_DIM) and out.is_contiguous()
    assert out.dtype == dtype
    ref = _reference(q, k, v)
    assert (out.float() - ref).abs().max().item() < 4e-3
    # the exact path agrees with SDPA to bf16 rounding, which INT8 does not
    sdpa = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
    sdpa = sdpa.transpose(1, 2).reshape_as(out)
    assert (out.float() - sdpa.float()).abs().max().item() < 4e-3


@cuda_only
@kernel_only
def test_grouped_heads_and_ragged_keys():
    g = torch.Generator(device="cuda").manual_seed(1)
    q = torch.randn(2, 8, 777, wide.HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=g)
    k, v = (torch.randn(2, 2, 1031, wide.HEAD_DIM, device="cuda", dtype=torch.bfloat16,
                        generator=g) for _ in range(2))
    out = attention([q, k, v])
    assert (out.float() - _reference(q, k, v)).abs().max().item() < 4e-3


@cuda_only
@kernel_only
def test_a_key_prefix_crop_is_read_through_its_view():
    q, k, v = _fused(1, 2048, 4)
    out = attention([q, k, v], attn_params=AttentionParams(key_prefix=1500))
    ref = _reference(q, k[..., :1500, :], v[..., :1500, :])
    assert (out.float() - ref).abs().max().item() < 4e-3


@cuda_only
@kernel_only
def test_a_compiled_caller_gets_the_eager_answer():
    q, k, v = _fused(1, 2100, 4)
    eager = attention([q, k, v])

    @torch.compile(fullgraph=True)
    def block(q, k, v):
        return attention([q * 1.0, k * 1.0, v]) * 1.0

    torch.testing.assert_close(block(q, k, v), eager, rtol=0, atol=0)

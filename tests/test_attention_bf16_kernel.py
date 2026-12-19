"""When the exact BF16 attention kernel serves a call, and what it is handed.

Like the INT8 rule next door these run without a GPU or comfy_kitchen: the decision and
the call site are under test, with availability decided instead of probed. On a device
that has the kernel, the last tests hold it to an FP32 reference and to a compiled block.
"""
from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn.functional as F

from conftest import cuda_only
from thenoise.utils import attention as attn
from thenoise.utils.attention import AttentionParams, attention

WIDE = 256


@pytest.fixture(autouse=True)
def _kernel_cache():
    """The resolution caches are module state; nothing may leak into or out of a test.

    Each test starts from empty caches: a kernel another module's tests already resolved
    would otherwise answer the probe these tests count."""
    caches = (attn._bf16_kernels, attn._bf16_kernel_out, attn._int8_kernels)
    saved = tuple(dict(cache) for cache in caches)
    for cache in caches:
        cache.clear()
    yield
    for cache, before in zip(caches, saved):
        cache.clear()
        cache.update(before)


def _fake_comfy_kitchen(monkeypatch, available=True, probes=None):
    """A comfy_kitchen that has the kernel, without a device behind it."""
    module = types.ModuleType("comfy_kitchen")

    def is_available(device=None):
        if probes is not None:
            probes.append(device)
        return available

    module.bf16_attention = lambda q, k, v: None
    module.bf16_attention_is_available = is_available
    monkeypatch.setitem(sys.modules, "comfy_kitchen", module)
    return module


# ------------------------------------------------------------------------ the resolution

def test_a_device_is_probed_once(monkeypatch):
    probes = []
    module = _fake_comfy_kitchen(monkeypatch, probes=probes)
    device = torch.device("cuda:0")
    assert attn.bf16_attention_for(device) is module.bf16_attention
    assert attn.bf16_attention_for(device) is module.bf16_attention
    assert probes == [torch.device("cuda", 0)]


def test_a_device_that_refuses_is_asked_once_too(monkeypatch):
    probes = []
    _fake_comfy_kitchen(monkeypatch, available=False, probes=probes)
    assert attn.bf16_attention_for("cuda:0") is None
    assert attn.bf16_attention_for("cuda:0") is None
    assert len(probes) == 1


def test_a_comfy_kitchen_without_the_kernel_keeps_the_old_path(monkeypatch):
    """The pinned release predates the kernel: an import that fails is a plain no."""
    monkeypatch.setitem(sys.modules, "comfy_kitchen", types.ModuleType("comfy_kitchen"))
    assert attn.bf16_attention_for(torch.device("cuda:0")) is None


def test_a_build_without_the_dependency_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "comfy_kitchen", None)
    assert attn.bf16_attention_for(torch.device("cuda:0")) is None


def test_only_a_cuda_device_is_asked(monkeypatch):
    probes = []
    _fake_comfy_kitchen(monkeypatch, probes=probes)
    assert attn.bf16_attention_for(torch.device("cpu")) is None
    assert attn.bf16_attention_for("meta") is None
    assert probes == []


def test_a_load_resolves_both_kernels(monkeypatch):
    asked = []
    monkeypatch.setattr(attn, "int8_attention_for", lambda d: asked.append(("int8", d)))
    monkeypatch.setattr(attn, "bf16_attention_for", lambda d: asked.append(("bf16", d)))
    attn.resolve_attention_kernels("cuda:0")
    assert asked == [("int8", "cuda:0"), ("bf16", "cuda:0")]


@pytest.mark.parametrize(("head_dim", "keys", "dtype", "taken"), [
    (256, 1, torch.bfloat16, True),
    (256, 4352, torch.bfloat16, True),
    (128, 192, torch.bfloat16, True),       # the prompt attentions' short key sets
    (128, 512, torch.bfloat16, True),
    (128, 1024, torch.bfloat16, True),
    (128, 8448, torch.bfloat16, True),
    (128, 191, torch.bfloat16, False),      # shorter: SDPA can be faster there
    (128, 77, torch.bfloat16, False),
    (64, 4096, torch.bfloat16, False),
    (192, 4096, torch.bfloat16, False),
    (512, 4096, torch.bfloat16, False),
    (256, 4096, torch.float16, False),
    (128, 4096, torch.float32, False),
])
def test_the_width_keys_and_dtype_rule(monkeypatch, head_dim, keys, dtype, taken):
    kernel = object()
    monkeypatch.setattr(attn, "bf16_attention_for", lambda device: kernel)
    q = torch.empty(1, 2, 4, head_dim, dtype=dtype)
    k = torch.empty(1, 2, keys, head_dim, dtype=dtype)
    assert (attn.bf16_attention_kernel(q, k) is kernel) is taken


# ------------------------------------------------------------------------- the call site

def _qkv(heads, kv_heads=None, seq=8, batch=1, dtype=torch.bfloat16, head_dim=WIDE):
    g = torch.Generator().manual_seed(0)
    kv_heads = heads if kv_heads is None else kv_heads
    q = torch.randn(batch, heads, seq, head_dim, generator=g).to(dtype)
    k = torch.randn(batch, kv_heads, seq, head_dim, generator=g).to(dtype)
    v = torch.randn(batch, kv_heads, seq, head_dim, generator=g).to(dtype)
    return q, k, v


def _stub(monkeypatch):
    """Stand in for the kernel: answer [B, H, L, D] as a view of a token-major buffer."""
    seen = []

    def kernel(q, k, v):
        seen.append((q, k, v))
        b, h, length, d = q.shape
        token_major = torch.arange(q.numel(), dtype=q.dtype).reshape(b, length, h, d)
        return token_major.transpose(1, 2)

    monkeypatch.setattr(attn, "bf16_attention_kernel", lambda q, k: kernel)
    # The operands, not the ranking (see the ranking tests below): no rival is on offer.
    monkeypatch.setattr(attn, "int8_attention_kernel", lambda device, head_dim, work: None)
    monkeypatch.setattr(attn, "wide_head_attention_serves", lambda q, k, v: False)
    return seen


def test_gqa_and_strided_operands_reach_the_kernel_as_they_are(monkeypatch):
    """No head expansion and no layout copy: the kernel reads both in place."""
    seen = _stub(monkeypatch)
    qkv = torch.randn(1, 8, 3 * 4 * WIDE).bfloat16()
    q, _, v = qkv.view(1, 8, 3, 4, WIDE).permute(2, 0, 3, 1, 4)
    k = torch.randn(1, 2, 8, WIDE).bfloat16()
    v = v[:, :2]
    attention([q, k, v])
    (got_q, got_k, got_v), = seen
    assert got_q is q and got_k is k and got_v is v


def test_a_transposed_value_projection_is_not_copied(monkeypatch):
    """Qwen-Image's split: v is the transpose of its packed [B, L, H*D] projection."""
    seen = _stub(monkeypatch)
    q, k, _ = _qkv(2, seq=8, head_dim=128)
    v = torch.randn(1, 8, 2 * 128).bfloat16().view(1, 8, 2, 128).transpose(1, 2)
    attention([q, k, v])
    assert seen[0][2] is v


def test_the_return_is_folded_token_major_without_a_copy(monkeypatch):
    _stub(monkeypatch)
    q, k, v = _qkv(3, seq=5, batch=2)
    out = attention([q, k, v])
    assert out.shape == (2, 5, 3 * WIDE)
    assert torch.equal(out.flatten(), torch.arange(out.numel(), dtype=out.dtype))


def test_a_promoted_pair_is_brought_to_bf16_first(monkeypatch):
    """Behind a QK-norm, autocast leaves q and k fp32 beside a bf16 v."""
    seen = _stub(monkeypatch)
    q, k, v = _qkv(2)
    attention([q.float(), k.float(), v])
    assert [t.dtype for t in seen[0]] == [torch.bfloat16] * 3


def test_a_key_prefix_is_cropped_before_the_kernel(monkeypatch):
    seen = _stub(monkeypatch)
    q, k, v = _qkv(2, seq=8)
    attention([q, k, v], attn_params=AttentionParams(key_prefix=5))
    assert seen[0][1].shape[-2] == 5 and seen[0][2].shape[-2] == 5


@pytest.mark.parametrize("why", ["mask", "dropout"])
def test_a_mask_or_dropout_keeps_sdpa(monkeypatch, why):
    monkeypatch.setattr(attn, "bf16_attention_kernel",
                        lambda q, k: pytest.fail("the exact kernel took a masked or dropped call"))
    monkeypatch.setattr(attn, "int8_attention_kernel", lambda device, head_dim, work: None)
    q, k, v = (t.float() for t in _qkv(2))
    if why == "mask":
        mask = torch.ones(1, 1, 1, 8, dtype=torch.bool)
        out = attention([q, k, v], attn_params=AttentionParams(mask))
        expect = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        torch.manual_seed(3)
        out = attention([q, k, v], drop_rate=0.5)
        torch.manual_seed(3)
        expect = F.scaled_dot_product_attention(q, k, v, dropout_p=0.5)
    assert torch.allclose(out, expect.transpose(1, 2).reshape(1, 8, -1), atol=1e-6, rtol=1e-5)


# ------------------------------------------------------------------------ the ranking

def _taken(monkeypatch, head_dim, queries, keys, *, int8=True, wide=False, exact=True):
    """Which server answers one unmasked call, each one a stub that records itself."""
    took = []

    def server(name):
        def run(q, k, v, out=None):
            took.append(name)
            b, h, length, d = q.shape
            return torch.zeros(b, length, h, d, dtype=q.dtype).transpose(1, 2)
        return run

    def wide_server(q, k, v):
        took.append("triton")
        return torch.zeros(q.shape[0], q.shape[2], q.shape[1] * q.shape[3], dtype=q.dtype)

    monkeypatch.setattr(attn, "bf16_attention_kernel",
                        lambda q, k: server("exact") if exact else None)
    monkeypatch.setattr(attn, "int8_attention_for", lambda device: server("int8"))
    if not int8:
        monkeypatch.setattr(attn, "allowed", lambda: ())
    monkeypatch.setattr(attn, "wide_head_attention_serves", lambda q, k, v: wide)
    monkeypatch.setattr(attn, "wide_head_attention", wide_server)
    q = torch.zeros(1, 2, queries, head_dim, dtype=torch.bfloat16)
    k = v = torch.zeros(1, 2, keys, head_dim, dtype=torch.bfloat16)
    attention([q, k, v])
    return took


BIG = 4608      # 4608 x 4608 is past INT8_MIN_WORK, so the 128-wide bounds quantize it


@pytest.mark.parametrize(("head_dim", "queries", "int8", "wide"), [
    (128, BIG, True, False),        # the INT8 bounds would quantize it
    (128, 1024, True, False),       # ...and leave this one to SDPA
    (128, BIG, False, False),       # quantizing not permitted
    (WIDE, 4096, True, True),       # the Triton server's rows
    (WIDE, 8192, True, True),       # past WIDE_MAX_QUERIES: would quantize
    (WIDE, 8192, False, True),      # not permitted: the server at any length
])
def test_the_exact_kernel_takes_every_call_it_serves(monkeypatch, head_dim, queries, int8,
                                                     wide):
    """Measured never slower than INT8, the Triton server or SDPA: it is asked first, and
    no other server runs, so a call the kernel takes never quantizes."""
    assert _taken(monkeypatch, head_dim, queries, queries, int8=int8, wide=wide) == ["exact"]


@pytest.mark.parametrize(("head_dim", "queries", "int8", "wide", "taken"), [
    (128, BIG, True, False, "int8"),
    (128, BIG, False, False, None),          # not permitted: SDPA, nothing recorded
    (128, 1024, True, False, None),          # under INT8_MIN_WORK: SDPA
    (WIDE, 4096, True, True, "triton"),
    (WIDE, 8192, True, True, "int8"),
    (WIDE, 8192, False, True, "triton"),
])
def test_without_the_exact_kernel_the_shipped_ranking_is_untouched(monkeypatch, head_dim,
                                                                   queries, int8, wide, taken):
    """Where the kernel does not serve (no comfy_kitchen kernel, not gfx11, a short key
    set), the INT8/Triton/SDPA bounds and permissions decide as before."""
    took = _taken(monkeypatch, head_dim, queries, queries, int8=int8, wide=wide, exact=False)
    assert took == ([taken] if taken else [])


# ---------------------------------------------------------------------- on the hardware

def _device_kernel(monkeypatch):
    """The device, with its kernel wrapped to count the calls it serves."""
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = attn.bf16_attention_for(device)
    if kernel is None:
        pytest.skip("this box has no exact BF16 attention kernel")
    calls = []

    def counted(q, k, v):
        calls.append(q.shape)
        return kernel(q, k, v)

    monkeypatch.setitem(attn._bf16_kernels, device.index, counted)
    return device, calls


def _rel_l2(out, ref):
    return (torch.linalg.vector_norm(out - ref) / torch.linalg.vector_norm(ref)).item()


@cuda_only
def test_it_matches_fp32_attention_on_a_wide_head(monkeypatch):
    """GQA over a strided fused projection, a ragged length: the Ideogram call, smaller."""
    device, calls = _device_kernel(monkeypatch)
    heads, kv_heads, seq = 6, 2, 333
    g = torch.Generator(device=device).manual_seed(0)
    qkv = torch.randn(1, seq, (heads + 2 * kv_heads) * WIDE, generator=g,
                      device=device).bfloat16()
    q = qkv[..., :heads * WIDE].view(1, seq, heads, -1).transpose(1, 2)
    k = qkv[..., heads * WIDE:(heads + kv_heads) * WIDE]
    k = k.view(1, seq, kv_heads, -1).transpose(1, 2)
    v = qkv[..., (heads + kv_heads) * WIDE:].view(1, seq, kv_heads, -1).transpose(1, 2)
    out = attention([q, k, v]).float()
    ref = F.scaled_dot_product_attention(
        q.float(), k.float().repeat_interleave(3, 1), v.float().repeat_interleave(3, 1))
    ref = ref.transpose(1, 2).reshape(1, seq, -1)
    assert len(calls) == 1
    assert _rel_l2(out, ref) < 4e-3
    assert (out - ref).abs().max().item() < 4e-2


@cuda_only
def test_it_matches_fp32_attention_on_a_128_wide_head(monkeypatch):
    """fp32 q/k beside the transposed bf16 value projection: the Qwen-Image call, smaller."""
    device, calls = _device_kernel(monkeypatch)
    heads, seq = 4, 1100
    g = torch.Generator(device=device).manual_seed(1)
    q = torch.randn(1, heads, seq, 128, generator=g, device=device)
    k = torch.randn(1, heads, seq, 128, generator=g, device=device)
    v = torch.randn(1, seq, heads * 128, generator=g, device=device).bfloat16()
    v = v.view(1, seq, heads, 128).transpose(1, 2)
    out = attention([q, k, v]).float()
    ref = F.scaled_dot_product_attention(q.bfloat16().float(), k.bfloat16().float(), v.float())
    ref = ref.transpose(1, 2).reshape(1, seq, -1)
    assert len(calls) == 1
    assert _rel_l2(out, ref) < 4e-3
    assert (out - ref).abs().max().item() < 4e-2


@cuda_only
@pytest.mark.parametrize(("head_dim", "seq"), [(WIDE, 200), (128, 1030)])
def test_a_compiled_block_does_not_break_on_it(monkeypatch, head_dim, seq):
    import torch._dynamo as dynamo

    device, calls = _device_kernel(monkeypatch)
    q, k, v = (t.to(device) for t in _qkv(4, seq=seq, head_dim=head_dim))
    eager = attention([q, k, v])
    assert calls
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    dynamo.reset()
    try:
        explained = dynamo.explain(lambda: attention([q, k, v]))()
        assert explained.graph_count == 1 and explained.graph_break_count == 0
        compiled = torch.compile(lambda a, b, c: attention([a, b, c]), fullgraph=True)
        torch.testing.assert_close(compiled(q, k, v), eager, rtol=0, atol=0)
    finally:
        dynamo.reset()


# ------------------------------------------------------------------------ out=

def test_out_receives_the_result_on_every_other_path():
    """SDPA (here on the CPU, and with a mask) copies its result into ``out``."""
    q, k, v = _qkv(2, seq=24, head_dim=64)
    for params in (None, AttentionParams(torch.ones(24, 24, dtype=torch.bool).tril()[None, None])):
        expected = attention([q, k, v], attn_params=params)
        buf = torch.full((1, 40, 2 * 64), float("nan"), dtype=q.dtype)
        got = attention([q, k, v], attn_params=params, out=buf[:, 8:32])
        assert got.data_ptr() == buf[:, 8:32].data_ptr()
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        assert buf[:, :8].isnan().all() and buf[:, 32:].isnan().all()


def test_out_receives_the_wide_head_servers_result(monkeypatch):
    """Where the exact kernel declines, the Triton server's early answer still lands in ``out``."""
    q, k, v = _qkv(2, seq=24)
    answer = torch.randn(1, 24, 2 * WIDE).to(q.dtype)
    monkeypatch.setattr(attn, "bf16_attention_kernel", lambda q, k: None)
    monkeypatch.setattr(attn, "int8_attention_kernel", lambda *a: None)
    monkeypatch.setattr(attn, "wide_head_attention_serves", lambda q, k, v: True)
    monkeypatch.setattr(attn, "wide_head_attention", lambda q, k, v: answer)
    assert attention([q, k, v]) is answer
    buf = torch.full((1, 40, 2 * WIDE), float("nan"), dtype=q.dtype)
    got = attention([q, k, v], out=buf[:, 8:32])
    assert got.data_ptr() == buf[:, 8:32].data_ptr()
    torch.testing.assert_close(got, answer, rtol=0, atol=0)
    assert buf[:, :8].isnan().all() and buf[:, 32:].isnan().all()


def _device_kernel_with_out(monkeypatch):
    import inspect

    device = torch.device("cuda", torch.cuda.current_device())
    kernel = attn.bf16_attention_for(device)
    if kernel is None or "out" not in inspect.signature(kernel).parameters:
        pytest.skip("this box has no exact BF16 attention kernel that writes into out")
    direct = []

    def counted(q, k, v, out=None):
        direct.append(out is not None)
        return kernel(q, k, v, out=out)

    # Both caches, as resolution writes them: other tests' monkeypatches may have left
    # the kernel cache restored without its flag.
    monkeypatch.setitem(attn._bf16_kernels, device.index, counted)
    monkeypatch.setitem(attn._bf16_kernel_out, device.index, True)
    return device, direct


@cuda_only
def test_segments_are_written_into_one_buffer_by_the_kernel(monkeypatch):
    """Qwen's fill pass: per-segment attention lands in token slices, no concatenation."""
    device, direct = _device_kernel_with_out(monkeypatch)
    heads, seq, split = 2, 300, 77
    g = torch.Generator(device=device).manual_seed(3)
    # 256-wide heads: the kernel serves them at any key count (128-wide from 192 keys).
    q, k, v = (torch.randn(1, heads, seq, WIDE, generator=g, device=device).bfloat16()
               for _ in range(3))
    joint = torch.full((1, seq, heads * WIDE), float("nan"), device=device, dtype=torch.bfloat16)
    for start, end in ((0, split), (split, seq)):
        got = attention([q[:, :, start:end], k[:, :, :end], v[:, :, :end]],
                        out=joint[:, start:end])
        assert got.data_ptr() == joint[:, start:end].data_ptr()
    assert direct == [True, True]
    for start, end in ((0, split), (split, seq)):
        ref = attention([q[:, :, start:end], k[:, :, :end], v[:, :, :end]])
        torch.testing.assert_close(joint[:, start:end], ref, rtol=0, atol=0)


@cuda_only
def test_an_out_in_another_dtype_is_copied_into(monkeypatch):
    device, direct = _device_kernel_with_out(monkeypatch)
    g = torch.Generator(device=device).manual_seed(4)
    q, k, v = (torch.randn(1, 2, 64, WIDE, generator=g, device=device).bfloat16() for _ in range(3))
    expected = attention([q, k, v])
    out = torch.empty(1, 64, 2 * WIDE, device=device, dtype=torch.float32)
    got = attention([q, k, v], out=out)
    assert got is out and direct == [False, False]
    torch.testing.assert_close(got, expected.float(), rtol=0, atol=0)

"""Which heads the quantized attention serves, and what is held to SDPA.

The rule is a kernel measurement, so these bind to its bounds rather than to numbers
and run with neither a GPU nor comfy_kitchen: the decision and the call site are under
test here, not the kernel behind them.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from conftest import cuda_only
from thenoise.utils import attention as attn
from thenoise.utils.attention import (
    ATTENTION_CHOICES,
    INT8_HEAD_DIM_MAX,
    INT8_HEAD_DIM_MIN,
    INT8_MIN_WORK,
    SDPA_CLIFF_HEAD_DIM,
    AttentionParams,
    attention,
)


@pytest.fixture(autouse=True)
def _kernel_cache():
    """The resolution cache and the exact flag are module state; tests own them.

    Other files' ``attention`` calls warm the cache, and these tests count probes.
    """
    saved = dict(attn._int8_kernels)
    saved_ok = attn._quantized_allowed
    attn._int8_kernels.clear()
    attn._quantized_allowed = True
    yield
    attn._int8_kernels.clear()
    attn._int8_kernels.update(saved)
    attn._quantized_allowed = saved_ok


@pytest.fixture
def resolved(monkeypatch):
    """Ask what ``attention`` would pick with availability decided instead of probed:
    filling the per-device cache is enough. The default ``work`` qualifies.
    """
    kernel = object()

    def ask(device, head_dim, work=INT8_MIN_WORK):
        monkeypatch.setitem(attn._int8_kernels,
                            device.index if device.index is not None else 0, kernel)
        return attn.int8_attention_kernel(device, head_dim, work) is kernel

    return ask


@pytest.mark.parametrize("head_dim", [SDPA_CLIFF_HEAD_DIM + 1, INT8_HEAD_DIM_MAX])
def test_the_widths_sdpa_loses_are_taken(resolved, head_dim):
    """Past the cliff SDPA never catches up, so no workload is asked."""
    assert resolved(torch.device("cuda:0"), head_dim, work=0) is True


@pytest.mark.parametrize("head_dim", [INT8_HEAD_DIM_MIN, SDPA_CLIFF_HEAD_DIM])
def test_the_narrow_widths_are_taken_once_the_work_is_there(resolved, head_dim):
    assert resolved(torch.device("cuda:0"), head_dim, work=INT8_MIN_WORK) is True


@pytest.mark.parametrize("head_dim", [INT8_HEAD_DIM_MIN, SDPA_CLIFF_HEAD_DIM])
def test_the_narrow_widths_stay_exact_until_the_work_is_there(resolved, head_dim):
    assert resolved(torch.device("cuda:0"), head_dim, work=INT8_MIN_WORK - 1) is False


@pytest.mark.parametrize("head_dim", [1, INT8_HEAD_DIM_MIN - 1])
def test_a_head_below_the_smallest_tile_is_left_to_sdpa(resolved, head_dim):
    assert resolved(torch.device("cuda:0"), head_dim, work=4 * INT8_MIN_WORK) is False


@pytest.mark.parametrize("head_dim", [INT8_HEAD_DIM_MAX + 1, 512, 1024])
def test_a_head_the_kernel_will_not_take_is_left_to_sdpa(resolved, head_dim):
    """It pads a head to its widest tile and refuses anything past that outright."""
    assert resolved(torch.device("cuda:0"), head_dim, work=4 * INT8_MIN_WORK) is False


def test_a_head_is_quantized_on_the_device_only(resolved, monkeypatch):
    assert resolved(torch.device("cpu"), INT8_HEAD_DIM_MAX) is False
    assert resolved(torch.device("meta"), INT8_HEAD_DIM_MAX) is False


def test_the_exact_word_leaves_no_kernel_to_take(resolved):
    """``exact`` refuses before the width rule and the workload are even asked."""
    attn.set_quantized_attention(False)
    assert resolved(torch.device("cuda:0"), INT8_HEAD_DIM_MAX, work=0) is False
    assert resolved(torch.device("cuda:0"), SDPA_CLIFF_HEAD_DIM) is False
    attn.set_quantized_attention(True)
    assert resolved(torch.device("cuda:0"), INT8_HEAD_DIM_MAX, work=0) is True


def test_a_build_without_the_dependency_falls_back(monkeypatch):
    """comfy_kitchen is optional; a build without it gets exact attention."""
    import sys

    monkeypatch.setitem(sys.modules, "comfy_kitchen", None)
    assert attn.int8_attention_kernel(torch.device("cuda:0"), INT8_HEAD_DIM_MAX,
                                      INT8_MIN_WORK) is None


def test_a_device_is_probed_once(monkeypatch):
    """Availability reads device properties, and this is asked on every attention call."""
    import comfy_kitchen

    probes = []
    monkeypatch.setattr(comfy_kitchen.sage_attention, "is_available",
                        lambda device=None: probes.append(device) or True)
    device = torch.device("cuda:0")
    first = attn.int8_attention_kernel(device, INT8_HEAD_DIM_MAX, INT8_MIN_WORK)
    assert first is not None
    assert attn.int8_attention_kernel(device, INT8_HEAD_DIM_MAX, INT8_MIN_WORK) is first
    assert attn.int8_attention_kernel(device, SDPA_CLIFF_HEAD_DIM, INT8_MIN_WORK) is first
    assert attn.int8_attention_kernel(device, INT8_HEAD_DIM_MIN - 1,
                                      INT8_MIN_WORK) is None
    assert len(probes) == 1


def test_the_rule_outranks_a_warm_cache(monkeypatch):
    """A device the kernel is good for still gets SDPA where the rule says so."""
    import comfy_kitchen

    monkeypatch.setattr(comfy_kitchen.sage_attention, "is_available", lambda device=None: True)
    device = torch.device("cuda:0")
    assert attn.int8_attention_kernel(device, INT8_HEAD_DIM_MAX, INT8_MIN_WORK) is not None
    assert attn.int8_attention_kernel(device, INT8_HEAD_DIM_MAX + 1, INT8_MIN_WORK) is None
    assert attn.int8_attention_kernel(device, SDPA_CLIFF_HEAD_DIM,
                                      INT8_MIN_WORK - 1) is None


def test_a_device_that_refuses_is_asked_once_too(monkeypatch):
    import comfy_kitchen

    probes = []
    monkeypatch.setattr(comfy_kitchen.sage_attention, "is_available",
                        lambda device=None: probes.append(device) or False)
    device = torch.device("cuda:0")
    assert attn.int8_attention_kernel(device, INT8_HEAD_DIM_MAX, INT8_MIN_WORK) is None
    assert attn.int8_attention_kernel(device, INT8_HEAD_DIM_MAX, INT8_MIN_WORK) is None
    assert len(probes) == 1


def test_no_word_names_quantizing_by_itself():
    """One meaning per word: the vocabulary names routing and exactness, not quantizing."""
    assert ATTENTION_CHOICES == ("auto", "full", "exact", "optimized")
    assert all("int8" not in w and "quant" not in w for w in ATTENTION_CHOICES)


def test_a_load_without_a_device_index_answers_for_the_default_one(monkeypatch):
    """A model loads onto ``cuda`` and its tensors arrive as ``cuda:0``: one cache entry."""
    import comfy_kitchen

    probes = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(comfy_kitchen.sage_attention, "is_available",
                        lambda device=None: probes.append(device) or True)
    assert attn.int8_attention_kernel(torch.device("cuda"), INT8_HEAD_DIM_MAX,
                                      INT8_MIN_WORK) is not None
    assert attn.int8_attention_kernel(torch.device("cuda:0"), INT8_HEAD_DIM_MAX,
                                      INT8_MIN_WORK) is not None
    assert len(probes) == 1


# ----------------------------------------------------------------------- the call site

def _qkv(heads, head_dim, seq=8, batch=1):
    g = torch.Generator().manual_seed(0)
    return [torch.randn(batch, heads, seq, head_dim, generator=g) for _ in range(3)]


def _stub(monkeypatch, recorder):
    """Stand in for the kernel: it answers [B, H, L, D], which is not what SDPA returned."""

    def kernel(q, k, v):
        recorder.append((q.shape, k.shape, v.shape))
        return torch.arange(q.numel(), dtype=q.dtype, device=q.device).reshape(q.shape)

    monkeypatch.setattr(attn, "int8_attention_kernel",
                        lambda device, head_dim, work: kernel)
    return recorder


def test_the_kernel_is_handed_the_operands_sdpa_was_handed(monkeypatch):
    seen = _stub(monkeypatch, [])
    q, k, v = _qkv(4, INT8_HEAD_DIM_MAX)
    attention([q, k, v])
    assert seen == [(q.shape, k.shape, v.shape)]


def test_the_return_stays_token_major(monkeypatch):
    """The kernel answers head-major like SDPA; the block expects heads concatenated."""
    _stub(monkeypatch, [])
    q, k, v = _qkv(4, INT8_HEAD_DIM_MAX, seq=6, batch=2)
    out = attention([q, k, v])
    assert out.shape == (2, 6, 4 * INT8_HEAD_DIM_MAX)
    head_major = torch.arange(q.numel(), dtype=q.dtype).reshape(q.shape)
    assert torch.equal(out, head_major.transpose(1, 2).reshape(2, 6, -1))


def test_a_mask_keeps_exact_attention(monkeypatch):
    """The kernel reads no mask, so a masked call stays on the exact path."""
    def refused(*a, **k):
        raise AssertionError("quantized attention took a masked call")

    monkeypatch.setattr(attn, "int8_attention_kernel",
                        lambda device, head_dim, work: refused)
    q, k, v = _qkv(2, INT8_HEAD_DIM_MAX)
    mask = torch.ones(1, 1, 1, 8, dtype=torch.bool)
    out = attention([q, k, v], attn_params=AttentionParams(mask))
    expect = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(out, expect.transpose(1, 2).reshape(1, 8, -1), atol=1e-6, rtol=1e-5)


def test_dropout_keeps_exact_attention(monkeypatch):
    """The kernel has no port of dropout, so a dropped call stays on the exact path."""
    def refused(*a, **k):
        raise AssertionError("quantized attention took a dropped call")

    monkeypatch.setattr(attn, "int8_attention_kernel",
                        lambda device, head_dim, work: refused)
    q, k, v = _qkv(2, INT8_HEAD_DIM_MAX)
    torch.manual_seed(7)
    out = attention([q, k, v], drop_rate=0.5)
    torch.manual_seed(7)
    expect = F.scaled_dot_product_attention(q, k, v, dropout_p=0.5)
    assert torch.allclose(out, expect.transpose(1, 2).reshape(1, 8, -1), atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------- on the hardware

def test_the_call_hands_the_selector_its_whole_workload(monkeypatch):
    """The crossover is a workload, so the call says queries x keys, not a length."""
    seen = []

    def spy(device, head_dim, work):
        seen.append((head_dim, work))
        return None

    monkeypatch.setattr(attn, "int8_attention_kernel", spy)
    q, k, v = _qkv(2, INT8_HEAD_DIM_MAX, seq=6)
    attention([q, k, v])
    assert seen == [(INT8_HEAD_DIM_MAX, 6 * 6)]


@cuda_only
def test_it_is_picked_up_for_a_real_head_and_not_for_a_narrow_one():
    device = torch.device("cuda", torch.cuda.current_device())
    if attn.int8_attention_kernel(device, INT8_HEAD_DIM_MAX, INT8_MIN_WORK) is None:
        pytest.skip("this box has no INT8 attention kernel")
    assert attn.int8_attention_kernel(device, INT8_HEAD_DIM_MIN - 1,
                                      4 * INT8_MIN_WORK) is None


@cuda_only
def test_a_trace_never_probes_for_the_kernel(monkeypatch):
    """The device read fails inside a compile, so a cold cache must not be probed there.

    This is the state a block reaches first: compiled, with nothing having asked yet. It
    takes the exact path rather than raising, and leaves the probe alone.
    """
    import comfy_kitchen
    import torch._dynamo as dynamo

    monkeypatch.setattr(comfy_kitchen.sage_attention, "is_available",
                        lambda device=None: pytest.fail("a trace probed for the kernel"))
    attn._int8_kernels.clear()
    q, k, v = [t.cuda().bfloat16() for t in _qkv(4, INT8_HEAD_DIM_MAX, seq=64)]
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    dynamo.reset()
    try:
        out = torch.compile(lambda a, b, c: attention([a, b, c]), fullgraph=True)(q, k, v)
        assert out.shape == (1, 64, 4 * INT8_HEAD_DIM_MAX)
    finally:
        dynamo.reset()


@cuda_only
def test_a_compiled_block_does_not_break_on_it(monkeypatch):
    """The kernel is chosen inside a traced region, and costs the graph nothing.

    The suite runs with Dynamo off, so this is the one place that turns it back on: what
    is under test is whether the choice is traceable. ``fullgraph`` is the promise a block
    is compiled under, and a break against it is a block split in two.
    """
    import torch._dynamo as dynamo

    device = torch.device("cuda", torch.cuda.current_device())
    if attn.int8_attention_kernel(device, INT8_HEAD_DIM_MAX, INT8_MIN_WORK) is None:
        pytest.skip("this box has no INT8 attention kernel")
    q, k, v = [t.cuda().bfloat16() for t in _qkv(18, INT8_HEAD_DIM_MAX, seq=512)]
    attention([q, k, v])                      # resolve out of the trace
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    dynamo.reset()
    try:
        explained = dynamo.explain(lambda: attention([q, k, v]))()
        assert explained.graph_count == 1 and explained.graph_break_count == 0
        torch.compile(lambda a, b, c: attention([a, b, c]), fullgraph=True)(q, k, v)
    finally:
        dynamo.reset()


@cuda_only
def test_what_it_costs_a_normalised_head():
    """Unit-RMS q and k, which is what a QK-normalized trunk hands over.

    An absolute bound here is a floor on the kernel rather than a target: the block-level
    agreement a picture actually sees is better than this, since one block's output is
    summed over every head and then into a residual.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    if attn.int8_attention_kernel(device, INT8_HEAD_DIM_MAX, INT8_MIN_WORK) is None:
        pytest.skip("this box has no INT8 attention kernel")
    q, k, v = [t.cuda().bfloat16() for t in _qkv(18, INT8_HEAD_DIM_MAX, seq=1024)]
    q, k = (torch.nn.functional.normalize(t, dim=-1) for t in (q, k))
    quantized = attention([q, k, v]).float()
    reference = torch.nn.functional.scaled_dot_product_attention(
        *[t.contiguous() for t in (q, k, v)]).transpose(1, 2).reshape(1, 1024, -1).float()
    cos = F.cosine_similarity(quantized.flatten(), reference.flatten(), dim=0).item()
    assert cos > 0.99
    assert (quantized - reference).abs().max().item() < 0.25


def test_a_uniform_trio_is_left_where_it_is():
    """No copy for the cases that need none, which is every call outside a QK-normed block."""
    q, k, v = _qkv(2, 64)
    assert all(a is b for a, b in zip(attn._one_dtype(q, k, v), (q, k, v)))


def test_a_promoted_pair_and_a_projection_operand_come_to_one_dtype():
    """What autocast leaves behind a QK-norm: q and k fp32, v bf16."""
    q, k, v = _qkv(2, 64)
    got = attn._one_dtype(q.float(), k.float(), v.bfloat16())
    assert [t.dtype for t in got] == [torch.bfloat16] * 3


def test_attention_answers_a_promoted_trio_instead_of_refusing_it():
    """The call a real render made: fp32 q and k beside a bf16 v.

    The kernel refuses the mismatch and so does SDPA outside autocast, which is the state an
    eager block or a future custom op reaches without help. Answering in the narrow dtype is
    what autocast was already doing at the SDPA boundary, so this agrees with it rather than
    choosing a new precision.
    """
    q, k, v = _qkv(2, 64)
    out = attention([q.float(), k.float(), v.bfloat16()])
    assert out.dtype == torch.bfloat16
    expect = F.scaled_dot_product_attention(*[t.bfloat16() for t in (q, k, v)])
    assert torch.allclose(out, expect.transpose(1, 2).reshape(1, 8, -1), atol=1e-6, rtol=1e-5)


@cuda_only
def test_a_promoted_trio_reaches_the_quantized_kernel():
    """The render that died: head width the INT8 kernel serves, dtypes it will not read.

    Small on purpose. This is about the call being accepted at all, not about what a wide head
    costs, and a kernel that quantizes a 2-head sequence is the same code path as 18.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    if attn.int8_attention_kernel(device, INT8_HEAD_DIM_MAX, INT8_MIN_WORK) is None:
        pytest.skip("this box has no INT8 attention kernel")
    q, k, v = _qkv(2, INT8_HEAD_DIM_MAX, seq=64)
    out = attention([q.float().cuda(), k.float().cuda(), v.bfloat16().cuda()])
    assert out.shape == (1, 64, 2 * INT8_HEAD_DIM_MAX)
    assert out.dtype == torch.bfloat16


@cuda_only
def test_autocast_casts_sdpa_and_nothing_casts_a_custom_op():
    """Held so nobody re-derives it, and so a torch change notices before a render does.

    autocast carries its own policy for ``scaled_dot_product_attention``: handed fp32 operands
    it answers in bf16, which is why the promoted pair behind a QK-norm never surfaced as a
    problem. A custom op has no policy of its own, so the INT8 kernel is handed the fp32 pair
    and refuses it.
    """
    q, k, v = [t.cuda().float() for t in _qkv(2, INT8_HEAD_DIM_MAX, seq=64)]
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        assert F.scaled_dot_product_attention(q, k, v).dtype == torch.bfloat16

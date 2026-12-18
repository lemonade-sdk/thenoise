"""``weight_padded``: a row-major weight kept in rows wider than itself.

A row pitch that is a multiple of a large power of two puts a GEMM tile's rows on the same
cache sets; the padded store spreads them. What is tested here is the plumbing, since the
rate needs the card: the values and the shape survive, the store arrives through the loader
for a model that asks, it outlives every move and cast the module goes through, it is
written back out packed, and the activation rows it meets take the same pad.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from conftest import cuda_only
from thenoise.dit import quantized
from thenoise.dit.quantized import PITCH_MIN_ROWS, QuantizedLinear, pitch_padded
from thenoise.utils import layout
from thenoise.utils.layout import (
    PAD_ELEMENTS,
    PAD_MIN_PITCH_BYTES,
    has_padded_store,
    stores_weight_padded,
    weight_padded,
)
from thenoise.utils.loader import load_module_state

#: fp32 rows at the engine's pitch bound, so the boundary is the definition, not a number here.
IN = PAD_MIN_PITCH_BYTES // 4
OUT = 48


@pytest.fixture(autouse=True)
def rocm_gate(monkeypatch):
    """Hold the backend gate open: everything below but the gate itself is plumbing."""
    monkeypatch.setattr(layout, "LAYOUT_PENALTY", True)
    monkeypatch.setattr(quantized, "LAYOUT_PENALTY", True)


def checkpoint_of(lin: QuantizedLinear) -> dict:
    return {k: v.detach().contiguous().clone() for k, v in lin.state_dict().items()}


def filled(out: int = OUT, inp: int = IN) -> QuantizedLinear:
    lin = QuantizedLinear(inp, out)
    lin.weight.data.normal_()
    lin.bias.data.normal_()
    return lin


def loaded(source: QuantizedLinear, **stores) -> QuantizedLinear:
    fresh = QuantizedLinear(source.in_features, source.out_features)
    load_module_state(fresh, checkpoint_of(source), "test", **stores)
    return fresh


# ------------------------------------------------------------------- the rule

def test_the_rule_starts_at_the_measured_pitch():
    """The bound is in bytes: a BF16 row needs twice the columns an FP32 row does."""
    assert stores_weight_padded(torch.empty(OUT, IN))
    assert not stores_weight_padded(torch.empty(OUT, IN - 1))
    assert not stores_weight_padded(torch.empty(OUT, IN, dtype=torch.bfloat16))
    assert stores_weight_padded(torch.empty(OUT, 2 * IN, dtype=torch.bfloat16))


def test_the_gate_is_the_backend_because_only_rocm_was_measured(monkeypatch):
    monkeypatch.setattr(layout, "LAYOUT_PENALTY", False)
    weight = torch.empty(OUT, IN)
    assert weight_padded(weight) is weight


def test_what_is_not_a_packed_floating_point_matrix_is_left_alone():
    for tensor in (torch.randint(-127, 127, (OUT, IN), dtype=torch.int8),   # quantized codes
                   torch.randn(IN, OUT).t(),                                 # relayed
                   torch.randn(IN),                                          # a vector
                   torch.randn(2, OUT, IN)):                                 # not a matrix
        assert weight_padded(tensor) is tensor


# ---------------------------------------------------------------- the store

def test_the_store_keeps_the_shape_and_every_value():
    weight = torch.randn(OUT, IN)
    padded = weight_padded(weight)
    assert padded.shape == weight.shape
    assert padded.stride() == (IN + PAD_ELEMENTS, 1)
    assert has_padded_store(padded) and not has_padded_store(weight)
    assert torch.equal(padded, weight)


def test_the_pad_is_zeroed_and_the_rows_stay_128_byte_aligned():
    cols = 2 * IN
    padded = weight_padded(torch.randn(OUT, cols, dtype=torch.bfloat16))
    assert has_padded_store(padded)
    store = torch.as_strided(padded, (OUT, cols + PAD_ELEMENTS), (cols + PAD_ELEMENTS, 1))
    assert not store[:, cols:].any()
    assert (padded.stride(0) * padded.element_size()) % 128 == 0


def test_padding_a_padded_weight_copies_nothing():
    padded = weight_padded(torch.randn(OUT, IN))
    assert weight_padded(padded) is padded


# ------------------------------------------------------------------ the doors

def test_the_load_lands_the_store_a_model_asked_for():
    source = filled()
    fresh = loaded(source, pad_stores=True)
    assert fresh.weight.stride() == (IN + PAD_ELEMENTS, 1)
    assert torch.equal(fresh.weight, source.weight.detach())
    assert torch.equal(fresh.bias, source.bias.detach())


def test_the_load_keeps_the_plain_store_when_a_model_asks_nothing():
    fresh = loaded(filled())
    assert fresh.weight.is_contiguous()


def test_a_relayed_weight_is_not_padded_too():
    """Both asked: the relay decides first, and pads only what it left row-major."""
    wide_out = filled(out=4 * 64, inp=64)
    fresh = loaded(wide_out, relay_stores=True, pad_stores=True)
    assert fresh.weight.stride() == (1, 4 * 64)


def test_a_module_written_back_out_hands_over_the_plain_store(tmp_path):
    from safetensors.torch import load_file, save_file

    lin = loaded(filled(), pad_stores=True)
    state = lin.state_dict()
    assert state["weight"].is_contiguous()
    save_file(state, str(tmp_path / "lin.safetensors"))
    assert torch.equal(load_file(str(tmp_path / "lin.safetensors"))["weight"], lin.weight.detach())


def test_keep_vars_hands_over_the_parameter_itself():
    lin = loaded(filled(), pad_stores=True)
    assert lin.state_dict(keep_vars=True)["weight"] is lin.weight


def test_a_lora_baked_in_place_keeps_the_store():
    lin = loaded(filled(), pad_stores=True)
    before = lin.weight.detach().clone()
    delta = torch.randn(OUT, IN)
    lin.weight.data.add_(delta)               # what ``apply_lora`` does to a BF16 layer
    assert has_padded_store(lin.weight)
    torch.testing.assert_close(lin.weight.detach(), before + delta)


# ------------------------------------------------------------------- the moves

def test_a_cast_puts_the_store_back_into_the_same_parameter():
    lin = loaded(filled(), pad_stores=True)
    param, values = lin.weight, lin.weight.detach().clone()
    lin.to(torch.float64)
    assert lin.weight is param
    assert lin.weight.dtype == torch.float64
    assert lin.weight.stride() == (IN + PAD_ELEMENTS, 1)
    assert torch.equal(lin.weight.float(), values)


def test_a_plain_layer_stays_plain_through_a_cast():
    lin = filled()
    lin.to(torch.float64)
    assert lin.weight.is_contiguous()


@cuda_only
def test_the_store_survives_the_move_to_the_device_and_back():
    lin = loaded(filled(), pad_stores=True).to("cuda")
    assert lin.weight.is_cuda and lin.weight.stride() == (IN + PAD_ELEMENTS, 1)
    lin.to("cpu")
    assert lin.weight.stride() == (IN + PAD_ELEMENTS, 1)


# ----------------------------------------------------------- the activations

def _rows(cols: int, dtype=torch.bfloat16, device="cuda") -> torch.Tensor:
    return torch.randn(PITCH_MIN_ROWS, cols, dtype=dtype, device=device)


@cuda_only
def test_wide_activation_rows_take_the_padded_weight_s_pad():
    cols = quantized.PITCH_MIN_BYTES // 2
    weight = weight_padded(torch.randn(8, cols, dtype=torch.bfloat16, device="cuda"))
    x = _rows(cols)
    wide = pitch_padded(x, weight)
    assert wide.stride(-2) == cols + PAD_ELEMENTS and torch.equal(wide, x)
    assert pitch_padded(x).stride(-2) == cols + quantized.PITCH_PAD_ELEMENTS


@cuda_only
def test_activation_rows_the_old_rule_left_alone_are_still_left_alone():
    cols = quantized.PITCH_MIN_BYTES // 4                   # under the activation bound
    weight = weight_padded(torch.randn(8, cols, dtype=torch.bfloat16, device="cuda"))
    x = _rows(cols)
    assert pitch_padded(x, weight) is x


@cuda_only
@pytest.mark.parametrize("cols", [4096, 12288])
def test_a_padded_projection_answers_the_plain_one(cols):
    source = filled(out=256, inp=cols)
    plain = loaded(source).to(device="cuda", dtype=torch.bfloat16)
    padded = loaded(source, pad_stores=True).to(device="cuda", dtype=torch.bfloat16)
    assert has_padded_store(padded.weight)
    x = torch.randn(PITCH_MIN_ROWS, cols, device="cuda", dtype=torch.bfloat16)
    truth = F.linear(x.float(), plain.weight.float(), plain.bias.float())
    torch.testing.assert_close(padded(x).float(), truth, atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(padded(x), plain(x), atol=2e-2, rtol=1e-2)


@cuda_only
def test_a_compiled_padded_projection_answers_the_eager_one():
    import torch._dynamo as dynamo

    lin = loaded(filled(out=256, inp=12288), pad_stores=True).to("cuda", torch.bfloat16)
    x = torch.randn(PITCH_MIN_ROWS, 12288, device="cuda", dtype=torch.bfloat16)
    eager = lin(x)
    dynamo.reset()
    try:
        compiled = torch.compile(lin, fullgraph=True)
        torch.testing.assert_close(compiled(x), eager, atol=2e-2, rtol=1e-2)
        assert has_padded_store(lin.weight)
    finally:
        dynamo.reset()

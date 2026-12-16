"""``head_major``: the eager ``[B, L, H, D] -> [B, H, L, D]`` copy, walked in source order.

What it promises is ``t.contiguous()`` — the same values in the same strides — so that is
what is tested, on every layout a projection hands attention: a plain head split, a batch,
an odd token count, a head width that is not a power of two, a slice of a wider fused
projection, and the dtypes the trunks run. Where the kernel is not for the tensor — a CPU
tensor, a layout that is already head-major, a trace — torch's own copy answers.
"""
from __future__ import annotations

import pytest
import torch

from conftest import cuda_only
from thenoise.utils import device as device_mod
from thenoise.utils import head_major as hm
from thenoise.utils.attention import l_major, uniform_layout
from thenoise.utils.head_major import head_major

pytestmark = pytest.mark.usefixtures("compilation_on")


def _split(tokens: torch.Tensor, heads: int) -> torch.Tensor:
    """``[B, L, H*D]`` -> the ``[B, H, L, D]`` view a block hands attention."""
    batch, length, width = tokens.shape
    return tokens.view(batch, length, heads, width // heads).transpose(1, 2)


def _same_as_contiguous(view: torch.Tensor) -> None:
    out = head_major(view)
    ref = view.contiguous()
    assert out.shape == ref.shape and out.stride() == ref.stride() and out.dtype == ref.dtype
    # Bitwise: the copy moves bytes, it never rounds them.
    assert torch.equal(out, ref)
    # One token is already contiguous to torch, which hands it back with the stride of
    # its size-1 axis untouched; that is what ``contiguous`` does, so it is what this does.
    if view.shape[2] > 1:
        assert l_major(out)


def test_a_cpu_tensor_takes_torchs_copy():
    view = _split(torch.randn(1, 37, 4 * 16), 4)
    _same_as_contiguous(view)


def test_an_already_head_major_tensor_is_not_walked():
    ready = torch.randn(1, 4, 37, 16)
    q, k, v = uniform_layout(ready, ready, ready)
    assert q is ready and k is ready and v is ready


@cuda_only
@pytest.mark.parametrize("batch,tokens,heads,width", [
    (1, 4129, 32, 128),   # Qwen-Image 2.1's power-of-two pitch, an odd token count
    (1, 4608, 18, 256),   # Ideogram 4.6
    (2, 333, 24, 128),    # a batch
    (1, 77, 5, 80),       # a head width that is not a power of two
    (1, 1, 8, 64),        # one token
])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_the_walk_returns_what_contiguous_would(batch, tokens, heads, width, dtype):
    torch.manual_seed(0)
    x = torch.randn(batch, tokens, heads * width, device="cuda").to(dtype)
    _same_as_contiguous(_split(x, heads))


@cuda_only
def test_a_slice_of_a_fused_projection_is_copied_from_its_own_offset():
    """``v`` out of a fused qkv: a view into the middle of a row three heads-widths wide."""
    torch.manual_seed(0)
    heads, width = 6, 64
    qkv = torch.randn(1, 129, 3 * heads * width, device="cuda", dtype=torch.bfloat16)
    v = qkv[..., 2 * heads * width:].view(1, 129, heads, width).transpose(1, 2)
    _same_as_contiguous(v)


@cuda_only
def test_attention_operands_arrive_head_major_and_unchanged():
    torch.manual_seed(0)
    x = torch.randn(1, 300, 4 * 64, device="cuda", dtype=torch.bfloat16)
    v = _split(x, 4)
    _, _, out = uniform_layout(v.contiguous(), v.contiguous(), v)
    assert l_major(out) and torch.equal(out, v.contiguous())


@cuda_only
def test_a_machine_that_cannot_compile_takes_torchs_copy(monkeypatch):
    """``TORCHDYNAMO_DISABLE`` is the launcher's word for "nothing here builds kernels"."""
    def launched(*args, **kwargs):
        raise AssertionError("the kernel launched where nothing can build it")

    monkeypatch.setattr(device_mod, "_compilation", False)
    monkeypatch.setattr(hm, "_head_major_kernel", launched)
    view = _split(torch.randn(1, 37, 4 * 16, device="cuda"), 4)
    assert torch.equal(head_major(view), view.contiguous())

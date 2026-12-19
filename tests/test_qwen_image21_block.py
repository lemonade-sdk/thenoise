"""Qwen-Image 2.1 transformer block: per-token modulation gathered from two-row tables, the
segmented fill-pass attention written into one buffer, and the block's residual dtype.

Small widths (two 128-wide heads); eager unless a test compiles explicitly (the suite runs
with TORCHDYNAMO_DISABLE).
"""
from __future__ import annotations

import pytest
import torch

from conftest import cuda_only
import thenoise.dit.qwen_image21.models as qm
from thenoise.utils.attention import AttentionParams, eager_attention

DIM, HEADS, HD = 256, 2, 128


def _block(device, dtype):
    torch.manual_seed(0)
    blk = qm.QwenImage21TransformerBlock(DIM, HEADS, HD).to(device=device, dtype=dtype)
    with torch.no_grad():
        for p in blk.parameters():
            p.normal_(0, 0.05)
    return blk


def _inputs(n_txt, n_img, device, dtype):
    g = torch.Generator(device=device).manual_seed(1)
    n = n_txt + n_img
    x = torch.randn(1, n, DIM, generator=g, device=device).to(dtype)
    rows = [(torch.randn(2, DIM, generator=g, device=device) * 0.5).to(dtype) for _ in range(4)]
    rows[1], rows[3] = rows[1].tanh(), rows[3].tanh()
    ang = torch.rand(1, n, HD // 2, generator=g, device=device) * 6.28
    c, s = ang.cos(), ang.sin()
    pe = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(dtype)
    mask = torch.ones(n_txt, n_txt, dtype=torch.bool, device=device).tril()[None, None]
    plan = qm.AttentionPlan(mode="off", segments=((0, n_txt, mask), (n_txt, n, None)))
    prefix = (torch.arange(n, device=device) < n_txt).view(1, -1, 1)
    return x, rows, pe, plan, prefix


def test_modulation_rows_put_the_t0_row_on_the_prefix():
    rows = torch.arange(6.0).view(2, 3)
    mats = qm.modulation_rows(rows, 2, 5)
    assert mats.shape == (1, 5, 3)
    assert torch.equal(mats[0, :2], rows[1].expand(2, 3))
    assert torch.equal(mats[0, 2:], rows[0].expand(3, 3))
    assert torch.equal(qm.modulation_rows(rows, 0, 5), rows[:1, None])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
@torch.inference_mode()
def test_row_tables_and_a_prefix_mask_equal_materialised_rows(device):
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    blk = _block(device, dtype)
    x, rows, pe, plan, prefix = _inputs(7, 40, device, dtype)
    mats = [qm.modulation_rows(r, 7, x.shape[1]) for r in rows]
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        picked = blk(x, *rows, pe, plan, prefix)
        copied = blk(x, *mats, pe, plan)
    assert picked.dtype == x.dtype
    assert torch.equal(picked, copied)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_the_block_returns_its_residual_dtype(dtype):
    blk = _block("cpu", dtype)
    x, rows, pe, plan, prefix = _inputs(5, 20, "cpu", dtype)
    assert blk(x, *rows, pe, plan, prefix).dtype == dtype


def _segments_by_concatenation(plan, q, k, v):
    parts = []
    for start, end, mask in plan.segments:
        parts.append(eager_attention(
            [q[:, :, start:end], k[:, :, :end], v[:, :, :end]],
            attn_params=None if mask is None else AttentionParams(mask)))
    return torch.cat(parts, dim=1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda_only)])
@torch.inference_mode()
def test_fill_segments_write_one_buffer_equal_to_concatenation(device):
    # On a GPU the image segment's 1130 keys reach the exact BF16 kernel's direct write.
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    n_txt, n = 30, (90 if device == "cpu" else 1130)
    g = torch.Generator(device=device).manual_seed(2)
    q, k, v = (torch.randn(1, HEADS, n, HD, generator=g, device=device).to(dtype)
               for _ in range(3))
    _, _, _, plan, _ = _inputs(n_txt, n - n_txt, device, dtype)
    got = plan.run(q, k, v)
    assert got.shape == (1, n, HEADS * HD) and got.dtype == dtype
    assert torch.equal(got, _segments_by_concatenation(plan, q, k, v))
    single = qm.AttentionPlan(mode="off", segments=((0, n, None),))
    assert torch.equal(single.run(q, k, v), _segments_by_concatenation(single, q, k, v))


@cuda_only
@torch.inference_mode()
def test_compiled_row_tables_match_materialised_rows(monkeypatch):
    """Compiled, the norm kernels' reduction blocking may differ between the two forms (an
    Inductor config choice), so this holds them to bf16 rounding, not to the bit."""
    import torch._dynamo as dynamo

    blk = _block("cuda", torch.bfloat16)
    x, rows, pe, plan, prefix = _inputs(30, 1100, "cuda", torch.bfloat16)
    mats = [qm.modulation_rows(r, 30, x.shape[1]) for r in rows]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        eager = blk(x, *rows, pe, plan, prefix)
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    dynamo.reset()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            picked = blk(x, *rows, pe, plan, prefix)
            again = blk(x, *rows, pe, plan, prefix)
            copied = blk(x, *mats, pe, plan)
    finally:
        dynamo.reset()
    assert torch.equal(picked, again)
    torch.testing.assert_close(picked, copied, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(picked, eager, rtol=2e-2, atol=2e-2)

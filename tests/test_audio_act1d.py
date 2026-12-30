"""The fused alias-free activation: the kernel's readout pinned against the eager
up/activate/down walk — in pure torch, at the degenerate lengths where the clamps are
the whole story, and on a GPU with the kernel itself, fp32 and bf16, through the
modules' own ``forward``."""
from __future__ import annotations

import pytest
import torch

from thenoise.dit.ltx_video.vocoder import _AntiAliasAct1d
from thenoise.utils.audio_act1d import fused_activation1d
from thenoise.vae.h3_audio import Activation1d, SnakeBeta


def _reference(x: torch.Tensor, up, down, alpha_log, beta_log) -> torch.Tensor:
    """The readout the kernel lanes compute, in torch: the polyphase up sample, the
    Snake, and the twelve lowpass taps, with the replicate clamps explicit."""
    batch, channels, length = x.shape
    a = alpha_log.exp().view(1, -1, 1)
    inv_beta = (1.0 / (beta_log.exp() + 1e-9)).view(1, -1, 1)
    out = torch.zeros_like(x)
    for d in range(12):
        m = (2 * torch.arange(length) + d - 5).clamp(0, 2 * length - 1)
        u = torch.zeros(batch, channels, length)
        for q in range(6):
            tap = torch.where(m % 2 == 0, up[1 + 2 * q], up[2 * q]) * 2.0
            u = u + tap * x[..., (m + 1).div(2, rounding_mode="floor").add(2).sub(q).clamp(0, length - 1)]
        sine = torch.sin(u * a)
        out = out + down[d] * (u + sine * sine * inv_beta)
    return out


def _walk(seed: int, channels: int = 5, length: int = 32) -> Activation1d:
    """An activation layer with filters and Snake parameters that exercise the clamps
    and the sine, rather than the identity defaults."""
    torch.manual_seed(seed)
    act = Activation1d(SnakeBeta(channels))
    with torch.no_grad():
        act.act.alpha.normal_(0.0, 0.5)
        act.act.beta.normal_(-0.5, 0.5)
        act.upsample.filter.normal_(0.0, 0.2)
        act.downsample.lowpass.filter.normal_(0.0, 0.2)
    return act


@pytest.mark.parametrize("length", [1, 2, 3, 7, 8, 64, 100])
def test_the_readout_is_the_eager_walk(length):
    act = _walk(0, length=length)
    x = torch.randn(2, 5, length)
    want = act(x)
    got = _reference(x, act.upsample.filter.view(-1),
                     act.downsample.lowpass.filter.view(-1),
                     act.act.alpha, act.act.beta)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_the_kernel_is_declined_off_gpu():
    act = _walk(1)
    x = torch.randn(1, 5, 32)
    assert fused_activation1d(x, act.upsample.filter,
                              act.downsample.lowpass.filter,
                              act.act.alpha, act.act.beta, 2) is None
    # ... and the module still answers, by its eager pair.
    assert act(x).shape == x.shape


def test_another_ratio_is_declined():
    act = _walk(2)
    x = torch.randn(1, 5, 32)
    assert fused_activation1d(x, act.upsample.filter,
                              act.downsample.lowpass.filter,
                              act.act.alpha, act.act.beta, 4) is None


CUDA = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="the fused activation is a GPU kernel")


@CUDA
def test_the_kernel_is_the_eager_walk_in_fp32():
    act = _walk(3, channels=8).to("cuda")
    x = torch.randn(2, 8, 517, device="cuda")  # odd length: the tile mask has to bite
    with torch.inference_mode():
        got = act(x)
        want = act.downsample(act.act(act.upsample(x)))
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, want, rtol=1e-3, atol=2e-4)


@CUDA
def test_the_kernel_takes_the_vocoders_bf16():
    """bf16 operands, fp32 between them: close to the eager bf16 walk, held to the
    width of the storage rather than to its accumulation order."""
    torch.manual_seed(4)
    act = _AntiAliasAct1d(16).to("cuda", torch.bfloat16)
    x = torch.randn(2, 16, 700, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        got = act(x)
        want = act.downsample(act.act(act.upsample(x)))
    assert got.dtype == torch.bfloat16 and got.shape == x.shape
    torch.testing.assert_close(got, want, rtol=0.06, atol=0.06)


@CUDA
def test_a_degenerate_length_walks_the_kernel_and_all():
    act = _walk(5, channels=4).to("cuda")
    for length in (1, 2, 3):
        x = torch.randn(1, 4, length, device="cuda")
        with torch.inference_mode():
            torch.testing.assert_close(act(x),
                                       act.downsample(act.act(act.upsample(x))),
                                       rtol=1e-3, atol=2e-4)

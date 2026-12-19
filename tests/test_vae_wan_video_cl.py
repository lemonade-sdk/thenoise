"""The Wan video VAE's channels-last encode and decode (:mod:`thenoise.vae.wan_video_cl`).

The path is a ROCm one, so past the gate these tests force it on and compare with the
plain decode of the SAME weights in FP32 on the CPU, where every conv runs on torch's conv
and the norm on the module's own forward. A spy on :func:`wan_video_cl.conv` keeps a test
from passing by never having run the path. The Triton norm and the kitchen conv are
checked against torch where a ROCm GPU is present.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import thenoise.vae.wan_video_cl as cl
from thenoise.vae.wan_video import (
    AutoencoderKLWanVideo,
    _AvgDown3D,
    _cached_conv_cl,
    _CausalConv3D,
    _comfy_vae_config,
    _RMSNorm,
    _wan21_vae_config,
)

GEOMETRY = dict(base_dim=4, decoder_base_dim=4, num_res_blocks=1)

#: Wan 2.2's 48ch codec, residual shortcuts on, and Wan 2.1's 16ch one, without them.
CODECS = {
    "wan22": lambda: _comfy_vae_config(GEOMETRY),
    "wan21": lambda: _comfy_vae_config(dict(_wan21_vae_config(), **GEOMETRY)),
}

ROCM = torch.cuda.is_available() and torch.version.hip is not None


def _vae(codec: str) -> AutoencoderKLWanVideo:
    # Built in inference mode, as the engine loads it: its weights are inference tensors.
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(5)
        vae = AutoencoderKLWanVideo(CODECS[codec]()).eval()
        # Off the identity the checkpoint-less init leaves, so a norm that is skipped
        # or applied twice shows.
        for module in vae.decoder.modules():
            if isinstance(module, _RMSNorm):
                module.gamma.data.uniform_(0.5, 1.5)
    return vae


def _spy_conv(monkeypatch) -> list:
    calls = []
    real = cl.conv

    def spy(module, buf, residual=None, out=None, last_tap=False):
        calls.append(module)
        return real(module, buf, residual, out, last_tap)

    monkeypatch.setattr(cl, "conv", spy)
    return calls


# --------------------------------------------------------------------- the gate


def test_the_gate_refuses_without_the_kitchens_answer(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "test-fake-hip")
    monkeypatch.setattr(cl, "fp16_conv3d_serves", None)
    assert not cl.available(torch.device("cuda"), torch.bfloat16, 1024)


def test_the_gate_refuses_a_cpu_fp32_or_cuda_build(monkeypatch):
    monkeypatch.setattr(cl, "fp16_conv3d_serves", lambda *a: True)
    monkeypatch.setattr(torch.version, "hip", "test-fake-hip")
    assert not cl.available(torch.device("cpu"), torch.bfloat16, 1024)
    assert not cl.available(torch.device("cuda"), torch.float32, 1024)
    monkeypatch.setattr(torch.version, "hip", None)
    assert not cl.available(torch.device("cuda"), torch.bfloat16, 1024)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the probe is a device tensor")
def test_the_gate_asks_about_the_decoders_deepest_conv(monkeypatch):
    asked = []

    def serves(x, weight, stride):
        asked.append((tuple(x.shape), tuple(weight.shape), stride, x.dtype, x.device.type))
        return True

    monkeypatch.setattr(cl, "fp16_conv3d_serves", serves)
    monkeypatch.setattr(torch.version, "hip", "test-fake-hip")
    assert cl.available(torch.device("cuda"), torch.bfloat16, 96)
    (x, weight, stride, dtype, device), = asked
    assert x[1] == weight[0] == weight[1] == 96 and weight[2:] == (3, 3, 3)
    assert (stride, dtype, device) == (1, torch.bfloat16, "cuda")


# ------------------------------------------------------------- the conv buffers


@pytest.mark.parametrize("held", [None, 1, 2, 3])
def test_a_buffer_is_the_padded_clip_behind_its_history(held):
    """What ``_CausalConv3D`` pads and concatenates, in one channels-last buffer."""
    x = torch.randn(1, 8, 2, 3, 4)
    cache = None if held is None else torch.randn(1, 8, held, 3, 4)
    front = 2
    buf = cl.pad_copy(x, cache, front, 1, 2)
    history = (torch.zeros(1, 8, front, 3, 4) if cache is None
               else F.pad(cache[:, :, -front:], (0, 0, 0, 0, max(0, front - held), 0)))
    expected = F.pad(torch.cat((history, x), dim=2), (2, 2, 1, 1))
    assert buf.is_contiguous(memory_format=cl.CL)
    assert torch.equal(buf, expected)
    assert torch.equal(cl.interior(buf, 1, 2), torch.cat((history, x), dim=2))


@pytest.mark.parametrize("channels", [3, 12])
def test_a_pixel_inputs_channels_are_padded_with_zeros(channels):
    """The kernel's unit is eight channels: a pixel input is widened, the rest zeros."""
    x = torch.randn(1, channels, 2, 3, 4)
    cache = cl.interior(cl.pad_copy(x, None, 2, 1, 1), 1, 1)[:, :, -2:]
    buf = cl.pad_copy(x, cache, 2, 1, 1)
    assert buf.shape[1] == cl._width(channels) and buf.shape[1] % 8 == 0
    assert torch.count_nonzero(buf[:, channels:]) == 0
    expected = F.pad(torch.cat((cache[:, :channels], x), dim=2), (1, 1, 1, 1))
    assert torch.equal(buf[:, :channels], expected)


def test_pad_tail_is_the_downsamples_pad():
    x = torch.randn(1, 8, 2, 5, 6).contiguous(memory_format=cl.CL)
    buf = cl.pad_tail(x)
    assert buf.is_contiguous(memory_format=cl.CL)
    assert torch.equal(buf, F.pad(x, (0, 1, 0, 1)))


@pytest.mark.parametrize("factor_t,frames", [(1, 1), (2, 1), (2, 4)])
@pytest.mark.parametrize("in_c,out_c", [(8, 16), (16, 16), (16, 8)])
def test_avg_down_channels_last_is_the_avg_down(in_c, out_c, factor_t, frames):
    down = _AvgDown3D(in_c, out_c, factor_t, 2)
    x = torch.randn(1, in_c, frames, 4, 6).contiguous(memory_format=cl.CL)
    got = down.forward_cl(x)
    assert got.is_contiguous(memory_format=cl.CL)
    torch.testing.assert_close(got, down(x))


def test_upsample_pad_is_the_nearest_upsample_padded():
    x = torch.randn(1, 3, 2, 3, 5).contiguous(memory_format=cl.CL)
    up = F.interpolate(x.flatten(1, 2), scale_factor=2, mode="nearest-exact")
    expected = F.pad(up.unflatten(1, (3, 2)), (1, 1, 1, 1))
    buf = cl.upsample_pad(x)
    assert buf.is_contiguous(memory_format=cl.CL)
    assert torch.equal(buf, expected)


def test_rms_silu_pad_is_silu_of_the_norm_in_the_buffer():
    norm = _RMSNorm(8)
    norm.gamma.data.uniform_(0.5, 1.5)
    x = torch.randn(1, 8, 1, 3, 4).contiguous(memory_format=cl.CL)
    cache = torch.randn(1, 8, 2, 3, 4)
    buf = cl.rms_silu_pad(x, norm, cache, 2, 1, 1)
    expected = F.pad(torch.cat((cache, F.silu(norm(x))), dim=2), (1, 1, 1, 1))
    torch.testing.assert_close(buf, expected)


@pytest.mark.parametrize("out_channels", [8, 12])
@pytest.mark.parametrize("residual", [False, True])
def test_conv_is_the_modules_conv_over_its_buffer(out_channels, residual):
    """A width off the kernel's unit of eight runs padded to it and comes back cut."""
    conv = _CausalConv3D(8, out_channels, 3, padding=1)
    x = torch.randn(1, 8, 3, 5, 6)
    extra = torch.randn(1, out_channels, 1, 5, 6) if residual else None
    buf = cl.pad_copy(x, None, 0, 1, 1)
    expected = F.conv3d(F.pad(x, (1, 1, 1, 1)), conv.weight, conv.bias)
    if residual:
        expected = expected + extra
    got = cl.conv(conv, buf, extra)
    assert got.shape == expected.shape
    torch.testing.assert_close(got, expected)
    if out_channels % 8:
        assert cl._kernel_weight(conv)[0].shape[0] == 16
        with torch.no_grad():
            conv.weight.mul_(2)
        torch.testing.assert_close(cl.conv(conv, buf), F.conv3d(
            F.pad(x, (1, 1, 1, 1)), conv.weight, conv.bias))


def test_a_conv_over_a_widened_buffer_reads_only_the_real_channels():
    conv = _CausalConv3D(12, 16, 3, padding=1)
    x = torch.randn(1, 12, 1, 5, 6)
    buf = cl.pad_copy(x, None, 2, 1, 1)
    assert buf.shape[1] == 16
    expected = conv(x)
    torch.testing.assert_close(cl.conv(conv, buf), expected)


def test_conv_writes_into_a_frame_window_it_is_given():
    conv = torch.nn.Conv2d(8, 8, 3, stride=2)
    x = torch.randn(1, 8, 2, 6, 8)
    target = torch.zeros(1, 8, 3, 3, 4).contiguous(memory_format=cl.CL)
    cl.conv(conv, cl.pad_tail(x), out=target[:, :, 1:])
    expected = torch.stack([conv(F.pad(x[:, :, t], (0, 1, 0, 1))) for t in range(2)], dim=2)
    torch.testing.assert_close(target[:, :, 1:], expected)
    assert torch.count_nonzero(target[:, :, :1]) == 0


def test_a_first_frame_is_convolved_with_the_last_tap_alone(monkeypatch):
    """Without history the front is zeros, so only the last temporal tap reads data: the
    first frame skips the zeros, and the cache it leaves is what the next frame needs."""
    conv = _CausalConv3D(8, 8, 3, padding=1)
    x = torch.randn(1, 8, 3, 5, 6)
    cache, idx = [None], [0]
    seen = []
    real = cl.conv
    monkeypatch.setattr(cl, "conv", lambda module, buf, *a, **k: (
        seen.append((buf.shape[2], k.get("last_tap", False))), real(module, buf, *a, **k))[1])
    frames = []
    for t in range(3):
        idx[0] = 0
        frames.append(_cached_conv_cl(conv, x[:, :, t:t + 1], cache, idx))
    assert seen == [(1, True), (3, False), (3, False)]
    torch.testing.assert_close(torch.cat(frames, dim=2), conv(x))


def test_a_2d_conv_runs_as_a_one_frame_3d_one():
    conv = torch.nn.Conv2d(4, 6, 3, padding=1)
    x = torch.randn(1, 4, 2, 5, 6)
    expected = torch.stack([conv(x[:, :, t]) for t in range(2)], dim=2)
    torch.testing.assert_close(cl.conv(conv, cl.pad_copy(x, None, 0, 1, 1)), expected)


# ---------------------------------------------------------------- the decoder


def _decode(vae, z, monkeypatch, channels_last: bool):
    monkeypatch.setattr(cl, "available", lambda *a: channels_last)
    with torch.inference_mode():  # as the engine decodes
        frames = torch.cat(list(vae.decode_to_pixel_frames(z)), dim=2)
    assert all(entry is None for entry in vae._feat_map)
    return frames


@pytest.mark.parametrize("codec", sorted(CODECS))
@pytest.mark.parametrize("latent_t", [1, 2, 4])
def test_the_channels_last_decode_is_the_decode(codec, latent_t, monkeypatch):
    """Every chunk of a clip, the first, the one that first runs the temporal upsample
    and the ones after it, through the caches each leaves the next."""
    vae = _vae(codec)
    weights = {k: v.clone() for k, v in vae.state_dict().items()}
    z = torch.randn(1, vae.z_dim, latent_t, 2, 3)
    plain = _decode(vae, z, monkeypatch, False)
    calls = _spy_conv(monkeypatch)
    ours = _decode(vae, z, monkeypatch, True)
    assert calls, "the channels-last path never ran"
    assert ours.shape == plain.shape
    torch.testing.assert_close(ours, plain, rtol=1e-4, atol=1e-5)
    # It stored the decoder's weights channels-last: the same values, keys and shapes.
    after = vae.state_dict()
    assert after.keys() == weights.keys()
    assert all(torch.equal(after[k], v) for k, v in weights.items())
    assert vae.decoder.conv_in.weight.is_contiguous(memory_format=cl.CL)


def test_the_plain_decode_runs_where_the_gate_says_no(monkeypatch):
    vae = _vae("wan22")
    calls = _spy_conv(monkeypatch)
    _decode(vae, torch.randn(1, 48, 2, 2, 3), monkeypatch, False)
    assert not calls
    assert not getattr(vae.decoder, "_cl_weights", False)


def _encode(vae, x, monkeypatch, channels_last: bool):
    monkeypatch.setattr(cl, "available", lambda *a: channels_last)
    with torch.inference_mode():
        moments = vae.encode(x)
    assert all(entry is None for entry in vae._enc_feat_map)
    return moments


@pytest.mark.parametrize("codec", sorted(CODECS))
@pytest.mark.parametrize("frames", [1, 5, 9])
def test_the_channels_last_encode_is_the_encode(codec, frames, monkeypatch):
    """The first frame alone, then chunks of four through both temporal downsamples, whose
    caches carry one frame from chunk to chunk."""
    vae = _vae(codec)
    x = torch.rand(1, 3, frames, 32, 48) * 2 - 1
    plain = _encode(vae, x, monkeypatch, False)
    calls = _spy_conv(monkeypatch)
    ours = _encode(vae, x, monkeypatch, True)
    assert calls, "the channels-last path never ran"
    assert vae.encoder._cl_weights and not getattr(vae.decoder, "_cl_weights", False)
    for got, expected in zip(ours, plain):
        assert got.shape == expected.shape and got.is_contiguous()
        torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


# ------------------------------------------------------------ on a ROCm device


@pytest.mark.skipif(not ROCM or cl.triton is None, reason="the Triton norm on a ROCm GPU")
@pytest.mark.parametrize("channels", [12, 96, 1024])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_the_triton_norm_is_the_modules_norm(channels, dtype):
    norm = _RMSNorm(channels).cuda().to(dtype)
    norm.gamma.data.uniform_(0.5, 1.5)
    x = (4 * torch.randn(1, channels, 2, 7, 9, device="cuda")).to(dtype)
    for source in (x, x.contiguous(memory_format=cl.CL)):
        buf = cl.rms_silu_pad(source, norm, None, 2, 1, 1)
        got = cl.interior(buf, 1, 1)[:, :channels, 2:]
        assert torch.count_nonzero(buf[:, channels:]) == 0
        # The module rounds the normalised frame before scaling it; this rounds once.
        expected = F.silu(F.normalize(x.float(), dim=1) * norm.scale
                          * norm.gamma.float()).to(dtype)
        torch.testing.assert_close(got, expected, rtol=1e-2, atol=1e-2)
        assert torch.count_nonzero(cl.interior(buf, 1, 1)[:, :, :2]) == 0
        assert torch.count_nonzero(buf[..., 0, :]) == torch.count_nonzero(buf[..., -1]) == 0


@pytest.mark.skipif(not ROCM or cl.fp16_conv3d_serves is None, reason="comfy_kitchen's conv")
@pytest.mark.parametrize("out_channels", [12, 256])
def test_the_kitchen_conv_is_the_modules_conv(out_channels):
    torch.manual_seed(0)
    conv = _CausalConv3D(512, out_channels, 3, padding=1).cuda().to(torch.bfloat16)
    cl.prepare_weights(conv)
    x = torch.randn(1, 512, 1, 60, 104, device="cuda", dtype=torch.bfloat16)
    extra = torch.randn(1, out_channels, 1, 60, 104, device="cuda", dtype=torch.bfloat16)
    buf = cl.pad_copy(x, None, 2, 1, 1)
    assert cl.fp16_conv3d_serves(buf, cl._kernel_weight(conv)[0], (1, 1, 1))
    got = cl.conv(conv, buf, extra.contiguous(memory_format=cl.CL))
    expected = F.conv3d(buf.float(), conv.weight.float(), conv.bias.float()) + extra.float()
    torch.testing.assert_close(got.float(), expected, rtol=2e-2, atol=5e-2)
    # Into a frame window of a larger tensor, as the encoder's temporal downsample has it.
    target = torch.zeros(1, out_channels, 2, 60, 104, device="cuda", dtype=torch.bfloat16)
    target = target.contiguous(memory_format=cl.CL)
    cl.conv(conv, buf, out=target[:, :, 1:])
    torch.testing.assert_close(target[:, :, 1:].float(), expected - extra.float(),
                               rtol=2e-2, atol=5e-2)
    assert torch.count_nonzero(target[:, :, :1]) == 0

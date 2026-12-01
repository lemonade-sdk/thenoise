"""The H3 video codec at a reduced width: the frame plan the released clip geometry
implies, per-frame norm statistics, the causal conv's temporal taps, streaming decode
against the promised shape, spatial tiling, a block's two halves and the graph it traces,
the load-time fold of the pointwise convs and the loader's geometry sniffing.
"""
from __future__ import annotations

import contextlib
import json
from typing import Iterator

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from comfy_kitchen.tensor import QuantizedTensor
from conftest import h3_bracketed, write_safetensors
from torch._dynamo.utils import counters
from torch.testing import assert_close
from thenoise.vae import AutoencoderKLH3Video, load_h3_video_vae
from thenoise.vae import fused as fused_module, h3 as h3_module
from thenoise.dit.h3.layout import FRAME_PER_TOKEN, FRAME_RESCALE, time_spans
from thenoise.vae.h3 import (
    CLIP_LENGTH, LATENTS_MEAN, LATENTS_STD, TIME_RATIO, TOKEN_DROP, VIDEO_GEOMETRY_SECTION,
    Attention, AutoencoderKLH3Image, CausalConv3d, Downsample3D, TemporalIsolatedGroupNorm,
    TemporalPlan, TransformerBlock, group_norm_3d,
)


def _fill(vae):
    """The decoder's ``register_tokens`` and layer scales are ``torch.empty`` until a
    checkpoint fills them, and they multiply every token."""
    with torch.no_grad():
        vae.decoder.register_tokens.zero_()
        for block in vae.decoder.transformer_blocks:
            block.scale1.fill_(0.5)
            block.scale2.fill_(0.5)
    return vae


def _tiny_vae(**kwargs) -> AutoencoderKLH3Video:
    torch.manual_seed(0)
    return _fill(AutoencoderKLH3Video(ch=32, dim=64, num_layers=1, **kwargs))


@pytest.fixture(scope="module")
def tiny_vae():
    return _tiny_vae().eval().requires_grad_(False)


# --- the frame plan ----------------------------------------------------------


def test_released_clip_geometry():
    assert AutoencoderKLH3Video.z_dim == 24
    assert AutoencoderKLH3Video.spatial_compression == 16
    assert (CLIP_LENGTH, TOKEN_DROP, TIME_RATIO) == (17, 3, 4)


@pytest.mark.parametrize(("latent_t", "frames"), [
    (1, 1), (2, 5), (3, 9), (5, 17), (7, 22), (8, 26), (10, 34),
    (37, 124), (38, 128), (40, 136),
])
def test_frame_plan_follows_the_released_clip(latent_t, frames):
    """The interface asks for ``17k + 5`` frames; the decoder answers whatever it is
    handed with the frames its causal codec actually holds."""
    assert TemporalPlan.of(latent_t).frames == frames


def test_frame_plan_is_the_frames_each_latent_carries():
    """The first latent of every group carries the frame the warm-up took from it."""
    for latent_t in range(1, 60):
        plan = TemporalPlan.of(latent_t)
        assert plan.frames == sum(FRAME_PER_TOKEN[k % plan.chunk_tokens]
                                  for k in range(latent_t))


def test_the_dit_and_the_decoder_share_one_time_axis():
    """The DiT spaces its latent frames by ``FRAME_PER_TOKEN``; the codec derives the same
    schedule from the clip length it was trained on. Two modules, one number, and this is
    where they are tied."""
    per_token = (CLIP_LENGTH - (TemporalPlan.of(1).chunk_tokens - 1) * TIME_RATIO,
                 *([TIME_RATIO] * (TemporalPlan.of(1).chunk_tokens - 1)))
    assert tuple(per_token) == FRAME_PER_TOKEN
    for latent_t in range(1, 40):
        plan = TemporalPlan.of(latent_t)
        assert sum(time_spans(latent_t)) == pytest.approx(plan.frames * FRAME_RESCALE)


@pytest.mark.parametrize(("latent_t", "pad", "clips"), [
    (2, 5, 1), (3, 4, 1), (5, 2, 1), (7, 0, 1), (10, 2, 2), (37, 0, 7), (38, 4, 8),
])
def test_clips_step_over_the_latent_with_overlap(latent_t, pad, clips):
    plan = TemporalPlan.of(latent_t)
    assert (plan.pad_tokens, plan.clips) == (pad, clips)

    starts = [i * plan.chunk_tokens for i in range(plan.clips)]
    assert starts[0] == 0
    assert all(b - a == plan.chunk_tokens for a, b in zip(starts, starts[1:]))
    assert starts[-1] + plan.chunk_tokens + plan.overlap_tokens >= latent_t + pad
    assert (plan.pre_padding, plan.overlap_tokens, plan.frame_overlap) == (3, 2, 5)


# --- the encoder's temporal behaviour ----------------------------------------


def test_per_frame_statistics_do_not_leak_across_frames():
    x = torch.randn(1, 8, 3, 5, 5)
    loud = torch.cat([x[:, :, :1] * 8.0, x[:, :, 1:]], dim=2)
    norm = TemporalIsolatedGroupNorm(num_groups=4, num_channels=8, eps=1e-6, affine=False)
    plain = nn.GroupNorm(num_groups=4, num_channels=8, eps=1e-6, affine=False)
    with torch.no_grad():
        assert torch.equal(norm(x)[:, :, 1:], norm(loud)[:, :, 1:])
        assert not torch.allclose(plain(x)[:, :, 1], plain(loud)[:, :, 1]), \
            "the leak the isolated norm exists to prevent"


def test_a_single_frame_norm_is_the_plain_one():
    norm = group_norm_3d(32)
    x = torch.randn(2, 32, 1, 6, 6)
    with torch.no_grad():
        assert torch.equal(norm(x), F.group_norm(x, 32, norm.weight, norm.bias, eps=norm.eps))


def test_the_conv_is_causal_over_a_clip():
    conv = CausalConv3d(2, 3, kernel_size=3, padding=1).eval()
    x = torch.randn(1, 2, 4, 5, 5)
    later = torch.cat([x[:, :, :1], torch.randn_like(x[:, :, 1:])], dim=2)
    with torch.no_grad():
        assert torch.equal(conv(x)[:, :, 0], conv(later)[:, :, 0]), \
            "the first frame stands in front of zeros"
        assert not torch.allclose(conv(x)[:, :, 3], conv(later)[:, :, 3])
    assert conv(x).shape == (1, 3, 4, 5, 5), "causal padding keeps the frame count"


def test_a_single_frame_sees_what_the_first_of_a_clip_sees():
    """The still shortcut truncates the temporal taps; a clip's first frame reads the
    same taps off the zeros padded in front, so the two answers are one answer.

    One answer, not one bit pattern: these are different conv problems — one tap over one
    frame against three taps over a clip padded with four zeros — and how a given kernel
    sums them is not ours to fix. A wrong tap set misses by units, not by rounding.
    """
    conv = CausalConv3d(2, 3, kernel_size=3, padding=1).eval()
    x = torch.randn(1, 2, 1, 5, 5)
    clip = torch.cat([x, torch.randn_like(x), torch.randn_like(x)], dim=2)
    with torch.no_grad():
        assert_close(conv(x), conv(clip)[:, :, :1], atol=1e-6, rtol=1e-5)


def test_temporal_stride_halves_a_clip():
    down = Downsample3D(2, 4, space_stride=2, time_stride=2).eval()
    with torch.no_grad():
        assert down(torch.zeros(1, 2, 17, 8, 8)).shape == (1, 4, 9, 4, 4)
        assert down(torch.zeros(1, 2, 1, 8, 8)).shape == (1, 4, 1, 4, 4)


# --- decode ------------------------------------------------------------------


def test_decode_answers_the_shape_it_promised(tiny_vae):
    for latent_t in (1, 2, 5, 8):
        latent = torch.randn(1, 24, latent_t, 2, 3)
        with torch.no_grad():
            pixels = tiny_vae.decode_to_pixels(latent)
        assert pixels.shape == tiny_vae.decode_output_shape(tuple(latent.shape))
        assert torch.isfinite(pixels).all()
        assert pixels.min() >= -1.0 and pixels.max() <= 1.0


def test_decode_hands_frames_out_per_clip(tiny_vae):
    """Eight latent frames is two clips, and the pieces are the clips' parts, not one
    buffer handed out twice. The second clip runs out of the promise partway through, and
    its re-read tail is trimmed away rather than streamed past it."""
    latent = torch.randn(1, 24, 8, 2, 3)
    with torch.no_grad():
        pieces = [p.shape[2] for p in tiny_vae.decode_to_pixel_frames(latent)]
    assert pieces == [tiny_vae.clip_length, 9]
    assert sum(pieces) == TemporalPlan.of(8).frames \
        == tiny_vae.decode_output_shape(tuple(latent.shape))[2]


@pytest.mark.parametrize("latent_t", [2, 5, 8, 13])
def test_the_walk_hands_every_frame_once_in_order(tiny_vae, monkeypatch, latent_t):
    """A clip's tail is re-read by the next clip and faded in there, so it has to be
    *held* — handing it out and then handing it out again inside the blend puts the frames
    after a seam back where they came from. A stutter no shape check can see.

    Each latent frame carries its own index, so every decoded frame does too and the walk
    reads as a list of positions. The pixel finalize is a per-channel affine — it cannot
    reorder frames or merge two — so it is made the identity here and the labels are read
    as the walk left them.
    """
    ratio = tiny_vae.patch_size_t
    monkeypatch.setattr(tiny_vae, "_finalize", lambda x: x)

    def label(z):
        index = z[0, 0, :, 0, 0] / latent_t * 2.0
        frames = index.repeat_interleave(ratio)
        return frames.view(1, 1, -1, 1, 1).expand(
            1, 3, -1, z.shape[-2] * tiny_vae.patch_size,
            z.shape[-1] * tiny_vae.patch_size).clone()

    monkeypatch.setattr(tiny_vae, "_decode_pixels", label)
    latent = torch.arange(latent_t, dtype=torch.float32).view(1, 1, -1, 1, 1) \
        .expand(1, 24, latent_t, 2, 3).contiguous()

    with torch.no_grad():
        frames = list(tiny_vae.decode_to_pixel_frames(latent))

    assert sum(f.shape[2] for f in frames) == TemporalPlan.of(latent_t).frames
    seen = [round(float(v), 5) for v in torch.cat(frames, dim=2)[0, 0, :, 0, 0]]
    assert seen == sorted(seen), "a frame came back from earlier in the clip"
    assert len(set(seen)) == latent_t, "a latent frame was dropped or duplicated"


def test_a_lone_latent_is_decoded_inside_a_clip_of_copies(tiny_vae, monkeypatch):
    """A frame decoded cold is worse than a padded one, and it is one frame out."""
    seen = []

    def spy(z):
        seen.append(z.shape[2])
        return torch.zeros(z.shape[0], 3, z.shape[2] * tiny_vae.patch_size_t,
                           z.shape[-2] * tiny_vae.patch_size, z.shape[-1] * tiny_vae.patch_size,
                           dtype=z.dtype)

    monkeypatch.setattr(tiny_vae, "_decode_pixels", spy)
    with torch.no_grad():
        frames = list(tiny_vae.decode_to_pixel_frames(
            torch.zeros(1, 24, 1, 2, 3)))

    assert [f.shape[2] for f in frames] == [1]
    assert seen == [TemporalPlan.of(1).chunk_tokens]


def test_a_frame_inside_a_tile_is_decoded_as_one_grid(tiny_vae):
    latent = torch.randn(1, 24, 2, 3, 4)
    with torch.no_grad():
        assert torch.equal(tiny_vae._tiled_decode(latent), tiny_vae._decode_pixels(latent))


def test_the_codec_only_ever_sees_a_tile(tiny_vae, monkeypatch):
    monkeypatch.setattr(tiny_vae, "tile_size", 32)
    monkeypatch.setattr(tiny_vae, "tile_blend", 16)
    cells = 32 // tiny_vae.patch_size
    seen = []

    def spy(tile):
        seen.append(tuple(tile.shape[-2:]))
        return torch.zeros(tile.shape[0], 3, tile.shape[2] * tiny_vae.patch_size_t,
                           tile.shape[-2] * 16, tile.shape[-1] * 16, dtype=tile.dtype)

    monkeypatch.setattr(tiny_vae, "_decode_pixels", spy)
    with torch.no_grad():
        pixels = tiny_vae.decode_to_pixels(torch.zeros(1, 24, 2, 4, 4))

    assert pixels.shape[3:] == (64, 64)
    assert len(seen) == 9
    assert set(seen) == {(cells, cells)}


# --- encode ------------------------------------------------------------------


def test_encode_compresses_a_clip_to_the_plan(tiny_vae):
    frames = 5 + CLIP_LENGTH
    pixels = torch.randn(1, 3, frames, 32, 48)
    with torch.no_grad():
        latent = tiny_vae.encode_pixels_to_latents(pixels)
    assert latent.shape == (1, 24, 2 + (frames - 5) // 17 * 5, 2, 3)
    assert torch.isfinite(latent).all()


def test_encode_of_one_frame_is_one_latent(tiny_vae):
    with torch.no_grad():
        latent = tiny_vae.encode_pixels_to_latents(
            torch.zeros(1, 3, 32, 48))
    assert latent.shape == (1, 24, 1, 2, 3)


def test_encode_is_the_mean_so_it_repeats(tiny_vae):
    """Unlike the image codec there is no posterior sample to move with a seed."""
    pixels = torch.randn(1, 3, 32, 48)
    with torch.no_grad():
        assert torch.equal(tiny_vae.encode_pixels_to_latents(pixels),
                           tiny_vae.encode_pixels_to_latents(pixels))


# --- the fused encoder --------------------------------------------------------


@contextlib.contextmanager
def _fused() -> Iterator[list[dict]]:
    """Send every causal conv down the fused path, recording what the kernels were handed.

    kitchen has a CPU implementation of the norm-activation-pad kernel, so the ported walk can
    be checked against the plain one with no GPU. Its conv there is torch's own, so what a CPU
    run can prove is the plumbing — which pad, which activation, which conv stays away.
    """
    calls: list[dict] = []
    real = (fused_module.group_norm_silu_pad3d, fused_module.fp16_conv3d,
            h3_module.fused_available)

    def pad(x, weight, bias, groups, eps, pad, silu, *rest, **kwargs):
        calls.append({"pad": tuple(pad), "silu": silu, "normless": weight is None,
                      "stats": kwargs.get("stats") is not None,
                      "channels_last": x.is_contiguous(memory_format=torch.channels_last_3d)})
        return real[0](x, weight, bias, groups, eps, pad, silu, *rest, **kwargs)

    def conv(x, weight, bias, residual, stride, *rest, **kwargs):
        calls[-1].update(weight=tuple(weight.shape), residual=residual is not None,
                         stride=tuple(stride))
        return real[1](x, weight, bias, residual, stride, *rest, **kwargs)

    fused_module.group_norm_silu_pad3d, fused_module.fp16_conv3d = pad, conv
    h3_module.fused_available = lambda device, dtype: True
    try:
        yield calls
    finally:
        fused_module.group_norm_silu_pad3d = real[0]
        fused_module.fp16_conv3d = real[1]
        h3_module.fused_available = real[2]


@pytest.mark.parametrize(("norm", "residual"), [(True, False), (True, True), (False, False)])
def test_a_fused_conv_matches_the_plain_one(norm, residual):
    torch.manual_seed(0)
    conv = CausalConv3d(32, 32, 3, padding=1).eval().requires_grad_(False)
    hidden = group_norm_3d(32).eval().requires_grad_(False)
    x = torch.randn(1, 32, 4, 6, 5)
    add = torch.randn(1, 32, 4, 6, 5) if residual else None
    with torch.no_grad():
        want = conv(x, pre_norm=hidden if norm else None, residual=add)
        with _fused() as calls:
            got = conv(x, pre_norm=hidden if norm else None, residual=add)

    assert len(calls) == 1
    assert calls[0]["silu"] is norm and calls[0]["stats"] is norm
    assert calls[0]["residual"] is residual
    assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_a_fused_frame_stands_in_for_a_clip_the_same_way():
    """One frame has nothing to be causal about, so the front pad disappears with the taps
    that would have read it.
    """
    torch.manual_seed(0)
    conv = CausalConv3d(32, 32, 3, padding=1).eval().requires_grad_(False)
    hidden = group_norm_3d(32).eval().requires_grad_(False)
    x = torch.randn(1, 32, 1, 6, 5)
    with torch.no_grad():
        want = conv(x, pre_norm=hidden)
        with _fused() as calls:
            got = conv(x, pre_norm=hidden)

    assert calls[0]["pad"] == (1, 1, 1, 1, 0)
    assert calls[0]["weight"] == (32, 32, 1, 3, 3)
    assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(("space_stride", "time_stride"), [(2, 1), (1, 2), (2, 2)])
def test_a_downsample_is_fused_whatever_the_stride(space_stride, time_stride):
    torch.manual_seed(0)
    down = Downsample3D(32, 32, space_stride=space_stride, time_stride=time_stride)
    down = down.eval().requires_grad_(False)
    x = torch.randn(1, 32, 5, 8, 6)
    with torch.no_grad():
        want = down(x)
        with _fused() as calls:
            got = down(x)

    assert calls, "a conv was handed back to MIOpen"
    # An odd spatial edge is kept by padding one side; a stride that is only temporal needs
    # no such care.
    edge = (0, 1, 0, 1) if space_stride == 2 else (0, 0, 0, 0)
    assert calls[0]["pad"] == (*edge, 2)
    assert calls[0]["stride"] == (time_stride, space_stride, space_stride)
    assert calls[0]["normless"], "a downsample was normalised"
    assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_the_fused_encoder_walks_channels_last_and_hands_out_an_ordinary_tensor(tiny_vae):
    torch.manual_seed(0)
    pixels = torch.randn(1, 3, 5, 32, 48)
    with torch.no_grad():
        want = tiny_vae.encoder(pixels)
        with _fused() as calls:
            got = tiny_vae.encoder(pixels)

    assert got.is_contiguous(), "the encoder handed out the layout its walk happens to use"
    assert_close(got, want, atol=1e-5, rtol=1e-5)
    assert all(c["channels_last"] for c in calls)
    convs = [m for m in tiny_vae.encoder.modules() if isinstance(m, CausalConv3d)]
    assert len(calls) == len(convs), f"{len(calls)} of {len(convs)} convs went fused"


def test_a_fused_encode_matches_the_plain_one(tiny_vae):
    """The whole encode, so the latent statistics and the walk's layout both have to hold."""
    torch.manual_seed(0)
    pixels = torch.randn(1, 3, 22, 32, 48)
    with torch.no_grad():
        want = tiny_vae.encode_pixels_to_latents(pixels)
        with _fused():
            got = tiny_vae.encode_pixels_to_latents(pixels)
    assert got.shape == want.shape == (1, 24, 7, 2, 3)
    assert_close(got, want, atol=1e-5, rtol=1e-5)


# --- the load-time fold -------------------------------------------------------


def _matrix(tensor: torch.Tensor) -> torch.Tensor:
    """A pointwise conv's weight as the channel matrix it is."""
    return tensor.reshape(tensor.shape[0], tensor.shape[1])


def test_a_block_reads_its_rows_and_writes_them_only_after(tiny_vae):
    """``forward`` is :meth:`attend` and then :meth:`post_attention`, and the second half
    is the only one that touches the stream.

    A decoder that walks a clip in blocks reads one block's rows while another's are still
    owed their attention, so the halves are called apart — and reading must leave the stream
    alone for that to mean anything.
    """
    block = tiny_vae.decoder.transformer_blocks[0]
    x = torch.randn(1, 7, 64)
    rope = tiny_vae.decoder.pos_embed(torch.rand(7, 3))

    with torch.no_grad():
        held = x.clone()
        attended = block.attend(x, rope)
        assert torch.equal(x, held), "reading a block wrote its residual stream"
        assert torch.equal(block(x, rope), block.post_attention(attended, x))


def test_a_block_traces_to_one_graph(monkeypatch, tiny_vae):
    """The compiled block is the fused unit, so nothing inside it may break the trace.

    The rope is plain arithmetic and a quantized GEMM is a custom op, so both stay nodes
    rather than breaks. The decorator the class carries is inert under the suite's
    ``TORCHDYNAMO_DISABLE`` — the variable is read where ``torch.compile`` is applied —
    so it is applied here instead.
    """
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    torch._dynamo.reset()
    counters.clear()

    block = tiny_vae.decoder.transformer_blocks[0]
    x = torch.randn(1, 96, 64)
    rope = tiny_vae.decoder.pos_embed(torch.rand(96, 3))
    try:
        with torch.no_grad():
            got = torch.compile(TransformerBlock.forward, fullgraph=True)(block, x, rope)
            assert counters["stats"]["unique_graphs"] == 1
            torch.testing.assert_close(got, block(x, rope))
    finally:
        torch._dynamo.reset()


def test_a_quantized_block_traces_to_the_same_graph(monkeypatch, tmp_path, tiny_vae):
    """An int8 codec file's GEMMs are opaque nodes, not breaks.

    Worth naming because ``fullgraph`` makes this a hard failure rather than a quiet
    one: a block that broke would refuse to decode at all, on the file shape whose
    kernels are least likely to be traced.
    """
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    torch._dynamo.reset()

    loaded = load_h3_video_vae(
        write_safetensors(tmp_path / "h3-video-vae-int8.safetensors",
                          _int8_codec_state(tiny_vae)), device="cpu")
    block = loaded.decoder.transformer_blocks[0]
    x = torch.randn(1, 96, 64, dtype=loaded.dtype)
    rope = loaded.decoder.pos_embed(torch.rand(96, 3))

    try:
        with torch.no_grad():
            traced = torch._dynamo.explain(TransformerBlock.forward)(block, x, rope)
            assert (traced.graph_count, traced.graph_break_count) == (1, 0)
    finally:
        torch._dynamo.reset()


def test_compiled_regions_inside_a_compiled_block_stay_one_graph(monkeypatch, tiny_vae):
    """The two regions the Sol walk compiles for itself are methods of this block, so the
    released codec calls them from inside its own graph.

    Nested, that is still one graph rather than three — which is what makes annotating the
    shared methods free for the decoder that never walks a block in pieces.
    """
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    torch._dynamo.reset()
    counters.clear()

    block = tiny_vae.decoder.transformer_blocks[0]
    x = torch.randn(1, 96, 64)
    rope = tiny_vae.decoder.pos_embed(torch.rand(96, 3))
    with torch.no_grad():
        expected = block(x, rope)
        monkeypatch.setattr(Attention, "rotate",
                            torch.compile(Attention.rotate, fullgraph=True))
        monkeypatch.setattr(TransformerBlock, "post_attention",
                            torch.compile(TransformerBlock.post_attention, fullgraph=True))
        got = torch.compile(TransformerBlock.forward, fullgraph=True)(block, x, rope)

    try:
        assert counters["stats"]["unique_graphs"] == 1
        torch.testing.assert_close(got, expected)
    finally:
        torch._dynamo.reset()


def test_the_loader_folds_the_convs_into_their_layers(tmp_path, tiny_vae):
    """Each pointwise conv lands in the layer beside it, joined on the axis it reads.

    The file's own numbers are the reference: the products are written out again here, and
    a fold joined on the other channel axis would not even have a shape to compare.
    """
    state = h3_bracketed(tiny_vae)
    loaded = load_h3_video_vae(
        write_safetensors(tmp_path / "bracketed.safetensors", state), device="cpu")

    def check(got: torch.Tensor, wanted: torch.Tensor) -> None:
        assert ((got.float() - wanted).norm() / wanted.norm()).item() < 2e-3

    embed = state["decoder.x_embedder.weight"].float()
    check(loaded.decoder.x_embedder.weight,
          embed @ _matrix(state["post_quant_conv.weight"]))
    check(loaded.decoder.x_embedder.bias,
          embed @ state["post_quant_conv.bias"] + state["decoder.x_embedder.bias"])

    conv = state["encoder.conv_out.weight"].float()
    quant = _matrix(state["quant_conv.weight"])
    check(loaded.encoder.conv_out.weight, (quant @ conv.flatten(1)).reshape(conv.shape))
    check(loaded.encoder.conv_out.bias,
          quant @ state["encoder.conv_out.bias"] + state["quant_conv.bias"])


def test_a_folded_codec_answers_the_one_the_file_describes(tmp_path, tiny_vae, monkeypatch):
    """Both ends of the latent, with the convs the file carries put back by hand.

    The two paths differ by the order of two fp16 sums through the folded matrix; a conv
    dropped, or joined on the wrong channel axis, is O(1) here.
    """
    state = h3_bracketed(tiny_vae)
    loaded = load_h3_video_vae(
        write_safetensors(tmp_path / "bracketed.safetensors", state), device="cpu")
    pixels = torch.randn(1, 3, 1 + CLIP_LENGTH, 32, 48)
    latent = torch.randn(1, 24, 2, 2, 3)

    def relative(a: torch.Tensor, b: torch.Tensor) -> float:
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    with torch.no_grad():
        folded = (loaded.decode_to_pixels(latent),
                  loaded.encode_pixels_to_latents(pixels))

        entry = loaded.decoder.x_embedder
        entry.weight.copy_(state["decoder.x_embedder.weight"].to(entry.weight.dtype))
        entry.bias.copy_(state["decoder.x_embedder.bias"].to(entry.bias.dtype))
        monkeypatch.setattr(
            loaded, "_decode_pixels",
            lambda z: loaded.decoder(F.conv3d(
                z, state["post_quant_conv.weight"].to(z), state["post_quant_conv.bias"].to(z))))

        conv = loaded.encoder.conv_out
        conv.weight.copy_(state["encoder.conv_out.weight"].to(conv.weight.dtype))
        conv.bias.copy_(state["encoder.conv_out.bias"].to(conv.bias.dtype))
        monkeypatch.setattr(
            loaded, "_encode_moments",
            lambda x: F.conv3d(loaded.encoder(x), state["quant_conv.weight"].to(x),
                               state["quant_conv.bias"].to(x)))

        unfolded = (loaded.decode_to_pixels(latent),
                    loaded.encode_pixels_to_latents(pixels))

    assert relative(folded[0], unfolded[0]) < 5e-3
    assert relative(folded[1], unfolded[1]) < 5e-3


@pytest.mark.parametrize("tweak", [
    lambda s: s.__setitem__("post_quant_conv.weight",
                            torch.zeros(24, 24, 3, 1, 1)),
    lambda s: s.__setitem__("quant_conv.weight",
                            torch.zeros(48, 48, 1, 1, 1, dtype=torch.int8)),
])
def test_the_fold_refuses_a_conv_it_cannot_fold(tmp_path, tiny_vae, tweak):
    """A conv that is not a channel matrix, or not a dense one, is named rather than
    folded wrong: the layer it should have joined would otherwise quietly answer twice."""
    state = h3_bracketed(tiny_vae)
    tweak(state)
    path = write_safetensors(tmp_path / "unfoldable.safetensors", state)
    with pytest.raises(ValueError, match="pointwise|dense"):
        load_h3_video_vae(path, device="cpu")


# --- loader ------------------------------------------------------------------


def test_loader_reads_geometry_and_stats(tmp_path, tiny_vae):
    tensors = dict(tiny_vae.state_dict())
    tensors["latents_mean"] = torch.tensor(LATENTS_MEAN)
    tensors["latents_std"] = torch.tensor(LATENTS_STD)
    path = write_safetensors(tmp_path / "h3-video-vae.safetensors", tensors)

    loaded = load_h3_video_vae(path, device="cpu")

    assert (loaded.patch_size, loaded.patch_size_t) == (16, 4)
    assert (loaded.clip_length, loaded.token_drop) == (CLIP_LENGTH, TOKEN_DROP)
    assert torch.allclose(loaded.latents_mean.float().flatten(), torch.tensor(LATENTS_MEAN),
                          rtol=2e-3)
    assert torch.allclose(loaded.latents_std.float().flatten(), torch.tensor(LATENTS_STD),
                          rtol=2e-3)
    assert loaded.dtype == AutoencoderKLH3Video.compute_dtype


def test_loader_takes_the_clip_policy_from_the_metadata(tmp_path, tiny_vae):
    path = write_safetensors(
        tmp_path / "v.safetensors", dict(tiny_vae.state_dict()),
        metadata={VIDEO_GEOMETRY_SECTION: json.dumps({"vae_clip_length": 9,
                                                      "vae_token_drop": 1})})

    loaded = load_h3_video_vae(path, device="cpu")

    assert (loaded.clip_length, loaded.token_drop) == (9, 1)
    here = TemporalPlan.of(5, loaded.clip_length, loaded.token_drop, ratio_t=4)
    assert (here.chunk_tokens, here.pre_padding) == (3, 3)
    assert here.frames != TemporalPlan.of(5).frames


@pytest.mark.parametrize("build", [
    lambda: AutoencoderKLH3Image(ch=32, dim=64, num_layers=1),
    lambda: AutoencoderKLH3Video(ch=32, ch_mult=(1, 1), space_down=(2, 2),
                                 time_down=(1, 1), dim=64, num_layers=1),
])
def test_loader_refuses_a_decoder_it_cannot_fill(tmp_path, build):
    """The image decoder answers one frame per cell; a codec whose strides and decoder
    disagree on that is not this codec."""
    path = write_safetensors(tmp_path / "not-video.safetensors", dict(build().state_dict()))
    with pytest.raises(ValueError, match="proj_out"):
        load_h3_video_vae(path, device="cpu")


def test_loader_refuses_a_sol_decoder(tmp_path):
    """The Sol decoder is another module tree, so it fails the signature by name."""
    tensors = {f"decoder.blocks.{i}.attn.to_qkv.weight": torch.zeros(64, 64)
               for i in range(2)}
    tensors["encoder.conv_in.weight"] = torch.zeros(32, 3, 3, 3, 3)
    path = write_safetensors(tmp_path / "sol-vae.safetensors", tensors)
    with pytest.raises(ValueError, match="signature"):
        load_h3_video_vae(path, device="cpu")


#: The decoder leaves a ComfyUI int8 export quantizes. Every conv stays full precision,
#: which is why ``CausalConv3d`` needs no quantized twin.
QUANTIZED_LEAVES = ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2")


def _int8_codec_state(vae) -> dict:
    """The codec's own weights on a per-row int8 grid, markers included.

    Exported without ConvRot, so the codes stand for the weight they came from and a
    test can bound the error instead of only asking whether the file loaded.
    """
    from conftest import comfy_quant

    tensors = {}
    for key, value in vae.state_dict().items():
        owner = key.rsplit(".", 1)[0]
        if key.endswith(".weight") and owner.endswith(QUANTIZED_LEAVES):
            scale = value.float().abs().amax(dim=1, keepdim=True) / 127
            tensors[key] = torch.round(value.float() / scale).to(torch.int8)
            tensors[f"{owner}.weight_scale"] = scale
            tensors[f"{owner}.comfy_quant"] = comfy_quant(convrot=False)
        else:
            tensors[key] = value
    return tensors


def test_a_quantized_codec_file_loads(tmp_path, tiny_vae):
    """The released int8 codec file: quantized ViT Linears, full-precision convs."""
    path = write_safetensors(tmp_path / "h3-video-vae-int8.safetensors",
                             _int8_codec_state(tiny_vae))

    loaded = load_h3_video_vae(path, device="cpu")

    block = loaded.decoder.transformer_blocks[0]
    assert isinstance(block.attn.to_qkv.weight, QuantizedTensor)
    assert isinstance(block.ff.w2.weight, QuantizedTensor)
    assert not isinstance(loaded.encoder.conv_in.weight, QuantizedTensor)
    assert not isinstance(loaded.decoder.proj_out.weight, QuantizedTensor)
    assert loaded.dtype == AutoencoderKLH3Video.compute_dtype

    # A scale read as something else, or codes taken for another layout, is O(1) here;
    # the int8 grid's own error is two orders below that.
    original = tiny_vae.state_dict()["decoder.transformer_blocks.0.attn.to_qkv.weight"]
    got = block.attn.to_qkv.weight.dequantize().float()
    assert ((got - original.float()).norm() / original.float().norm()).item() < 0.01


def test_a_quantized_codec_still_decodes(tmp_path, tiny_vae):
    latent = torch.randn(1, 24, 2, 2, 3)
    path = write_safetensors(tmp_path / "h3-video-vae-int8.safetensors",
                             _int8_codec_state(tiny_vae))
    loaded = load_h3_video_vae(path, device="cpu")

    with torch.no_grad():
        expected = tiny_vae.decode_to_pixels(latent)
        got = loaded.decode_to_pixels(latent)

    assert got.shape == expected.shape
    assert torch.isfinite(got).all()
    assert ((got.float() - expected.float()).norm()
            / expected.float().norm()).item() < 0.02

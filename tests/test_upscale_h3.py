"""The H3 latent pass: the resizer's geometry, and what the adapter does around it.

The net here is the released module tree at a fraction of its width and with random
weights, so what these tests hold is the wiring — the sound riding through a pack whose
split is a count, the sigmas a cleaning tells each stream, the frame chunking that claims
to be exact, and the refusal of a backbone nobody built. What the trained resizer makes of
a real clip is a measurement on the box, not a test.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import thenoise.upscale.h3_net as h3_net
import torch
from test_dit_h3_av import _av_params
from thenoise.dit.h3 import H3AVDiT
from thenoise.dit.h3 import sampling as h3_sampling
from thenoise.models.config import VideoSamplingParams
from thenoise.models.h3_video import H3VideoModel
from thenoise.models.video_base import Segment
from thenoise.upscale import STRATEGIES
from thenoise.upscale.h3_net import (H3ResizerGeometry,
                                     MiniMaxH3LatentResizer2D, chunk_overlap)
from thenoise.upscale.recipe import Refine
from thenoise.vae import AutoencoderKLH3Audio, AutoencoderKLH3Video
from thenoise.video.spec import VideoSpec

#: Small, but with the released conditioning width: fourier() of each ratio at 16
#: frequencies plus a 32-wide sharpness code is what the geometry has to read as 96.
GEOMETRY = dict(in_channels=24, channels=8, blocks=2, embed_dim=16, frequencies=16,
                tier_dim=32, temporal_kernel=5, temporal_blocks=2)

SIDE = 32
FRAMES = 5
HIDDEN = _av_params().hidden_size


def _net(**changed) -> MiniMaxH3LatentResizer2D:
    torch.manual_seed(0)
    return MiniMaxH3LatentResizer2D(H3ResizerGeometry(**{**GEOMETRY, **changed})).eval()


def _params(frames=FRAMES, height=SIDE, width=SIDE, fps=24, flow_shift=12.0, seed=3):
    return VideoSamplingParams(height=height, width=width, steps=2, seed=seed,
                               guidance_scale=1.0, sampler="euler", frames=frames,
                               flow_shift=flow_shift, fps=fps)


def _adapter(upscaler=None):
    """Enough adapter to run a pass: both codecs' shapes, a trunk small enough to step,
    and no weights. The codecs are only read for their shapes, which are class values."""
    torch.manual_seed(0)
    model = object.__new__(H3VideoModel)
    model.checkpoint_prefs = {}
    model.device, model.dtype = "cpu", torch.float32
    model.vae = SimpleNamespace(z_dim=AutoencoderKLH3Video.z_dim,
                                spatial_compression=AutoencoderKLH3Video.spatial_compression)
    model.audio_vae = SimpleNamespace(z_dim=AutoencoderKLH3Audio.z_dim,
                                      latents_per_second=AutoencoderKLH3Audio.latents_per_second)
    model.upscaler = upscaler
    model.dit = H3AVDiT(_av_params(latents_dim=model.vae.z_dim,
                                   audio_dim=model.audio_vae.z_dim)
                        ).eval().requires_grad_(False)
    model._reset_run()
    return model


def _standing_on(model, params):
    """The run state a step reads, without a controller having built it."""
    model._streams_ = model._streams(params)
    model._shift = float(params.flow_shift)
    model._seed = params.seed
    model._conditions = ()
    model._segment = Segment("dit", None, (), 1.0, params)
    return model._streams_


# ------------------------------------------------------------------ the resizer
def test_the_architecture_is_read_off_the_tensors():
    read = H3ResizerGeometry.of(_net().state_dict())
    assert read == H3ResizerGeometry(**GEOMETRY)


def test_a_sharpness_code_of_zero_is_read_as_no_code():
    """The released file carries one; a resizer without it is still buildable, and the
    conditioning width says which."""
    no_tier = _net(tier_dim=0)
    assert H3ResizerGeometry.of(no_tier.state_dict()).tier_dim == 0


@pytest.mark.parametrize(("state", "refusal"), [
    pytest.param(lambda net: {"backbone.blocks.0.conv.weight": torch.zeros(8, 24, 3, 3, 3)},
                 "not the MiniMax H3 2D latent resizer", id="the 3D net"),
    pytest.param(lambda net: dict(net, **{"resizer.learned_up.branches.2.conv.weight":
                                          torch.zeros(1)}),
                 "learned PixelShuffle", id="a learned upsampler"),
    pytest.param(lambda net: dict(net, **{"resizer.post_up.refine.0.weight": torch.zeros(1)}),
                 "post-upsample refinement", id="a refine stack"),
    pytest.param(lambda net: dict(net, **{"temporal_blocks.0.branches.0.0.weight":
                                          torch.zeros(1)}),
                 "multi-scale temporal", id="multi-scale temporal"),
    pytest.param(lambda net: dict(net, **{"resizer.in_blocks.0.se.fc.0.weight":
                                          torch.zeros(1)}),
                 "squeeze-excitation", id="squeeze-excitation"),
])
def test_a_backbone_nobody_built_is_refused_by_name(state, refusal):
    """A module the loader cannot build keeps its random initialisation and answers noise,
    so an unsupported variant has to stop at the door rather than load halfway.
    """
    with pytest.raises(ValueError, match=refusal):
        H3ResizerGeometry.of(state(_net().state_dict()))


def test_a_coord_conv_input_is_read_as_a_different_network():
    """Nothing in the key names says CoordConv; only conv_in being two channels wider
    than conv_out is deep does, and the released resizer reads and writes 24."""
    state = dict(_net().state_dict())
    state["resizer.conv_in.weight"] = torch.zeros(8, 26, 3, 3)
    with pytest.raises(ValueError, match="coordinate-plane"):
        H3ResizerGeometry.of(state)


def test_a_resizer_with_no_temporal_blocks_is_not_the_video_release():
    state = {key: value for key, value in _net().state_dict().items()
             if not key.startswith("temporal_blocks.")}
    with pytest.raises(ValueError, match="temporal"):
        H3ResizerGeometry.of(state)


def test_the_frames_are_kept_and_the_grid_grows():
    with torch.no_grad():
        grown = _net()(torch.randn(1, 24, FRAMES, 6, 8), (12, 16))
    assert grown.shape == (1, 24, FRAMES, 12, 16)


def test_a_latent_of_another_codecs_width_is_refused():
    with pytest.raises(ValueError, match="reads 24 channels"):
        _net()(torch.randn(1, 16, 2, 4, 4), (8, 8))


def test_the_chunk_context_is_the_whole_pass_not_one_kernel():
    """Twelve blocks, every other one temporal, a kernel of five: a chunk boundary needs
    the two frames each of the twelve applications would have read, which is the number
    the reference's own chunker was measured on — not the kernel, and not the looser
    figure its config states."""
    assert chunk_overlap(temporal_blocks=2, blocks=12, every=2, kernel=5) == 24


def test_a_chunked_clip_answers_the_whole_clip_frame_for_frame(monkeypatch):
    """The claim chunking makes. A boundary standing where a convolution would otherwise
    have read real neighbours fills them with zeros instead, and that is a seam a clip
    flickers with: the truncated context at the end is the failure this guards.
    """
    latent = torch.randn(1, 24, 10, 5, 5)
    with torch.no_grad():
        whole = _net()(latent, (10, 10))
        monkeypatch.setattr(h3_net, "CHUNK_FRAMES", 2)
        torch.testing.assert_close(_net()(latent, (10, 10)), whole, atol=1e-4, rtol=1e-3)

        monkeypatch.setattr(h3_net, "chunk_overlap", lambda *a, **k: 1)
        assert (_net()(latent, (10, 10)) - whole).abs().max() > 1e-1


# ------------------------------------------------------------------ offering it
def test_no_resizer_checkpoint_means_no_pass_to_offer_or_decline():
    """The checkpoint is the pass. `/health` answers false, a plan holds nothing, and
    asking for the pass says so instead of running one that doubles nothing.
    """
    model = _adapter()
    assert model.latent_pass() is None
    assert model.upscale_capability() is False

    clip = model.resolve_video(VideoSpec(prompt="moving fox", width=256, height=256))
    assert clip.plan.passes == () and clip.delivered == (256, 256)
    for asked in ({"upscale": True}, {"refine_steps": 2}, {"refine_denoise": 0.2}):
        with pytest.raises(ValueError, match="has no latent upscale pass"):
            model.resolve_video(VideoSpec(prompt="moving fox", width=256, height=256,
                                          **asked))


def test_the_pass_is_asked_for_and_cleans_itself_on_the_way_out():
    """Nothing runs it unprompted, and a run that does run it gets the cleaning the weights
    ship with rather than whatever ladder the clip chose.
    """
    model = _adapter(_net())
    assert model.upscale_capability()["default"] is False

    plain = model.resolve_video(VideoSpec(prompt="moving fox", width=256, height=256))
    assert plain.plan.passes == () and plain.delivered == (256, 256)

    clip = model.resolve_video(VideoSpec(prompt="moving fox", width=256, height=256,
                                         upscale=True))
    assert clip.delivered == (512, 512)
    assert clip.plan.pre_decode[0].refine == Refine(ladder=(0.20, 0.0), steps=4,
                                                    sampler="euler")


# ------------------------------------------------------------------ around the pack
def test_the_pass_grows_the_picture_and_leaves_the_sound_alone():
    """The pack is flat and the split is a count, so a transform of "the latent" is one
    slice of it: the sound's rows sit after the picture's and are not a picture.
    """
    model = _adapter(_net())
    params = _params()
    pack = model.init_latents(params)
    streams = _standing_on(model, params)

    grown = STRATEGIES["h3:resizer2d"].build(model, model.LATENT_UPSCALE)(pack)

    assert (grown.shape[1] - streams.audio_rows) == 4 * streams.video_rows
    assert torch.equal(grown[:, streams.video_rows * 4:], pack[:, streams.video_rows:])
    assert not torch.equal(grown[:, :streams.video_rows * 4],
                           pack[:, :streams.video_rows])


def test_the_cleaning_re_noises_the_grown_pack_on_the_canvas_it_landed_on():
    """The pass hands the cleaning a latent of the canvas it grew to while the run's own
    state still describes the one pass one sampled — and the pack's split is a count, so a
    cleaning that reads the geometry from the run counts a quarter of the picture and the
    rows stop adding up. The sound is already at the end of its own ladder, and no step is
    coming to fix it, so it is held rather than re-noised.
    """
    model = _adapter(_net())
    sampled = _params()
    pack = model.init_latents(sampled)
    small = _standing_on(model, sampled)
    grown = STRATEGIES["h3:resizer2d"].build(model, model.LATENT_UPSCALE)(pack)
    canvas = replace(sampled, height=2 * SIDE, width=2 * SIDE)

    noised = model.renoise(grown, 0.2, torch.Generator(device="cpu").manual_seed(11),
                           canvas)

    rows = model._streams(canvas).video_rows
    assert rows == 4 * small.video_rows
    assert noised.shape == grown.shape
    assert torch.equal(noised[:, rows:], grown[:, rows:])
    assert not torch.equal(noised[:, :rows], grown[:, :rows])


class _Trunk:
    """The AV trunk as a recorder: it notes what it was told about each stream and hands
    back a velocity for both."""

    def __init__(self):
        self.read = {}

    def __call__(self, video, audio, sigma, audio_sigma, context, layout, keyframes,
                 *, audio_conditions, tags, seed, sample_sigmas, rope, attention):
        self.read = {"audio": audio, "sigma": sigma, "audio_sigma": audio_sigma}
        return torch.ones_like(video), torch.full_like(audio, 0.5)


def _stepped(model, pack, params, *, refining):
    model._shift = float(params.flow_shift)
    model._keyframes, model._condition_audio = [], []
    model._sample_sigmas, model._attention = None, "eager"
    model._refining = params if refining else None
    model.dit = trunk = _Trunk()
    return trunk, model._velocity(pack, 0.5, None, None, None)


def test_a_cleaning_holds_the_sound_still_while_the_picture_descends():
    """The trunk is told the sound is clean, and its answer for those rows is dropped so
    the solver has nothing to move them with — no restore, no saved copy.
    """
    model = _adapter(_net())
    params = _params()
    pack = model.init_latents(params)
    streams = _standing_on(model, params)
    carried = pack[:, streams.video_rows:].reshape((1, *streams.audio))
    shift = float(params.flow_shift)

    trunk, velocity = _stepped(model, pack, params, refining=False)
    assert trunk.read["audio_sigma"] == pytest.approx(
        h3_sampling.audio_sigma(0.5, shift=shift))
    audio = velocity[:, streams.video_rows:]
    assert not torch.equal(audio, torch.zeros_like(audio))

    trunk, velocity = _stepped(model, pack, params, refining=True)
    assert trunk.read["audio_sigma"] == 0.0
    # Read as the clean latent of its own stream: the carried slice at σ=0 is the stream's
    # own value divided by the shift ratio it travelled by.
    assert torch.equal(trunk.read["audio"], carried / h3_sampling.shift_ratio(shift))
    silence = velocity[:, streams.video_rows:]
    assert silence.numel() == carried.numel()
    assert torch.equal(silence, torch.zeros_like(silence))


# ------------------------------------------------------------------ the cleaning's canvas
def test_the_cleaning_repacks_at_the_canvas_it_walks():
    """The trunk reads its geometry from run state, so entering the cleaning rebuilds the
    layout rather than stretching it: a keyframe is a frame *of the clip* and is encoded
    again at the new canvas, from the pixels the request pinned.
    """
    model = _adapter(_net())
    params = _params()
    small = _standing_on(model, params)
    grown = _params(height=2 * SIDE, width=2 * SIDE)
    seen = []

    def encode(pixels):
        seen.append(tuple(pixels.shape))
        return torch.zeros(1, model.vae.z_dim, 1, grown.height // 16, grown.width // 16)

    model.vae = SimpleNamespace(z_dim=model.vae.z_dim, spatial_compression=16,
                                encode_pixels_to_latents=encode)
    cond = SimpleNamespace(cond=torch.zeros(1, 4, HIDDEN), null=None)
    latent = torch.zeros(1, small.video_rows + small.audio_rows)
    pinned = torch.zeros(3, SIDE, SIDE)

    out = model.enter_refine(latent, cond, grown, frames=(pinned,))

    assert seen == [(1, 3, 1, 2 * SIDE, 2 * SIDE)]
    assert torch.equal(out, latent)
    assert model.step_params.height == 2 * SIDE
    assert len(model._keyframes) == 1
    assert model._keyframes[0].shape == (1, model.vae.z_dim, 1, 4, 4)
    # And the sound is still in the pack the cleaning steps over.
    assert model._streams_.audio_rows == small.audio_rows

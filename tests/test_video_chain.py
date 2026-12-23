"""Chain continuation: the hand-off file, and links that continue from one another.

The render tests run Wan I2V-A14B — the concatenating route, where a continuation
lays the SVI conditioning: the chain's anchor at frame 0 under a mask of one, the
parent's tail raw under a mask of zero — on the small stubbed components the Wan
suite already stands in for real weights. The route is only truly taught by the
SVI LoRAs; the geometry is the engine's half and is stub-testable without them.
"""
from __future__ import annotations

import io
import types
from pathlib import Path

import pytest
import torch
from conftest import write_wan_dit, write_wan_vae
from PIL import Image

from thenoise.jobs import Cancellation
from thenoise.models.config import ModelConfig
from thenoise.models.wan_video import Wan22Model
from thenoise.video.chain import CarryPlan, ChainState, dump_chain, load_chain
from thenoise.video.controller import VideoPipelineController
from thenoise.video.spec import Continuation, VideoSpec

# a causal codec's ladder: latent frame 0 is one pixel frame, each later one four
FIRST_FRAME, FRAMES_PER_LATE = 1, 4


# ------------------------------------------------------------- the container

def test_a_hand_off_round_trips_both_streams_and_every_fact():
    state = ChainState(latents=torch.randn(1, 16, 3, 4, 5),
                       anchor=torch.randn(1, 16, 1, 4, 5),
                       audio=torch.randn(1, 8, 40),
                       model="wan22", variant="i2v_14b",
                       width=480, height=320, frames=9, fps=16,
                       seed=7, prompt="the fox runs",
                       role="mid", tail_drop=4)
    read = load_chain(dump_chain(state))
    assert (read.model, read.variant) == ("wan22", "i2v_14b")
    assert (read.width, read.height, read.frames, read.fps, read.seed) == (
        480, 320, 9, 16, 7)
    assert read.prompt == "the fox runs"
    assert (read.role, read.tail_drop) == ("mid", 4)
    torch.testing.assert_close(read.latents, state.latents)
    torch.testing.assert_close(read.anchor, state.anchor)
    torch.testing.assert_close(read.audio, state.audio)


def test_a_silent_model_leaves_the_sound_slot_empty():
    read = load_chain(dump_chain(ChainState(latents=torch.zeros(1, 16, 2, 2, 2),
                                            model="wan22")))
    assert read.audio is None
    assert read.anchor is None


@pytest.mark.parametrize("tamper", [
    {},                                        # no chain section at all
    {"chain": '{"v": "99"}'},                  # a version this build cannot read
    {"chain": '{"v": "1"}'},                   # version 1, no latent
])
def test_a_file_that_is_no_hand_off_is_refused(tamper):
    from safetensors.torch import save_file

    path = Path("/tmp/tampered.chain.safetensors")
    tensors = ({"other": torch.zeros(1, 16, 1, 2, 2)} if tamper
               else {"latents": torch.zeros(1, 16, 1, 2, 2)})
    save_file(tensors, str(path), metadata=tamper)
    with pytest.raises(ValueError):
        load_chain(path.read_bytes())


def test_a_file_that_is_no_safetensors_at_all_is_refused():
    with pytest.raises(ValueError, match="not a chain state file"):
        load_chain(b"certainly not a header")


def test_the_window_ladder_lands_on_whole_latent_frames():
    plan = CarryPlan(temporal=4, default_head=2)
    assert [plan.head_pixels(n) for n in (1, 2, 3)] == [1, 5, 9]
    # A request snaps up, never down: a torn frame is not a frame.
    assert [plan.latents_for(px) for px in (1, 4, 5, 8, 9)] == [1, 2, 2, 3, 3]
    assert plan.clip_latent_frames(9) == 3


def test_a_cycled_ladder_is_the_codecs_own_walk():
    from thenoise.dit.h3.layout import FRAME_PER_TOKEN, pixel_frames
    from thenoise.vae.h3 import TIME_RATIO, TemporalPlan
    from thenoise.video.chain import CycleCarryPlan

    plan = CycleCarryPlan(temporal=TIME_RATIO, default_head=2,
                          schedule=FRAME_PER_TOKEN)
    # plan, rope geometry and codec are three readings of one decode schedule
    for t in range(1, 41):
        assert plan.head_pixels(t) == pixel_frames(t) == TemporalPlan.of(t).frames
        assert plan.latents_for(plan.head_pixels(t)) == t
    # snap up, as ever: a window that would tear takes the whole rung
    assert [plan.latents_for(px) for px in (1, 2, 5, 6, 17, 18, 22, 23)] == [
        1, 2, 2, 3, 5, 6, 7, 8]
    # the release's clip ladder inverts exactly
    assert [plan.clip_latent_frames(px) for px in (5, 22, 39, 124)] == [2, 7, 12, 37]
    with pytest.raises(ValueError, match="at least one frame"):
        plan.latents_for(0)
    # a cycle without a schedule is one codec's numbers unclaimed
    with pytest.raises(ValueError, match="frame schedule"):
        CycleCarryPlan(temporal=4, default_head=2)


def test_the_sound_window_lands_on_whole_audio_latents():
    from thenoise.dit.h3.layout import FRAME_RESCALE

    plan = CarryPlan(temporal=4, default_head=2, sound_rescale=FRAME_RESCALE)
    assert plan.sound_latents_for(18) == 30
    # a fractional reach extends the window rather than stopping mid-step
    assert plan.sound_latents_for(17) == 29
    with pytest.raises(ValueError, match="at least one frame"):
        plan.sound_latents_for(0)


def test_a_silent_plan_refuses_to_size_a_sound_window():
    with pytest.raises(ValueError, match="no sound"):
        CarryPlan(temporal=4, default_head=2).sound_latents_for(18)


# ---------------------------------------------------------------- the harness

def _idle(*_args):
    pass


def _red() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, format="PNG")
    return buf.getvalue()


def _fake_wan(tmp_path, monkeypatch, *, channels: int, spatial: int,
              experts: bool):
    """A Wan adapter on stub components; the real headers decide the variant.

    Latent channels follow the codec; the transformer answers with the latent
    width, the way the real one strips the concatenated conditioning on the way
    out.
    """
    root = tmp_path / "model"
    root.mkdir()
    calls: list = []
    muxed: list = []
    latent_channels = channels if channels == 48 else 16
    dit_channels = channels if channels == 48 else 36

    class VAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))
            self.cache_clears = 0

        @property
        def dtype(self):
            return self.weight.dtype

        def clear_cache(self):
            self.cache_clears += 1

        z_dim = latent_channels
        pixel_channels = 3
        spatial_compression = spatial
        temporal_compression = 4

        def encode_pixels_to_latents(self, pixels):
            calls.append("vae_encode")
            frames = 1 + max(0, (pixels.shape[2] - 1)) // 4
            return torch.zeros(pixels.shape[0], self.z_dim, frames,
                               pixels.shape[-2] // self.spatial_compression,
                               pixels.shape[-1] // self.spatial_compression)

        def decode_to_pixel_frames(self, z):
            calls.append("vae_decode")
            s = self.spatial_compression
            try:
                for i in range(z.shape[2]):
                    n = FIRST_FRAME if i == 0 else 4
                    yield torch.zeros(z.shape[0], 3, n,
                                      z.shape[3] * s, z.shape[4] * s)
            finally:
                self.clear_cache()

    class DiT(torch.nn.Module):
        def __init__(self, tag):
            super().__init__()
            self.tag = tag
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float16))
            self.params = types.SimpleNamespace(patch_size=(1, 2, 2), head_dim=128)

        @property
        def dtype(self):
            return self.weight.dtype

        def forward(self, x, timestep, encoder_hidden_states, sol=None):
            calls.append(("dit", self.tag, x.shape[1]))
            return torch.zeros_like(x[:, :latent_channels])

        def fuse_text(self, context):
            return context

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))

        def forward(self, ids, mask):
            return torch.zeros(1, 16, 32, dtype=self.weight.dtype)

    class Tokenizer:
        def encode(self, prompt):
            return (torch.ones(1, 16, dtype=torch.long),
                    torch.ones(1, 16, dtype=torch.bool))

    monkeypatch.setattr("thenoise.models.wan_video.load_wan_video_vae",
                        lambda _path, _device: VAE())
    monkeypatch.setattr("thenoise.models.wan_video.load_wan_native_transformer",
                        lambda header, _device: DiT(Path(header.path).stem))
    monkeypatch.setattr("thenoise.models.wan_video.load_wan_text_encoder",
                        lambda _path, _device: (Text(), Tokenizer()))

    def stub_encode_video(frames, spec, _token, dest, _progress, **_kw):
        muxed.append((sum(1 for _ in frames), spec.mode, spec.frame_count,
                      spec.carry_head))
        dest.write_bytes(b"video")

    monkeypatch.setattr("thenoise.video.controller.encode_video", stub_encode_video)

    high = write_wan_dit(root / "dit.safetensors", channels=dit_channels)
    paths = {"": high}
    if experts:
        paths["low"] = write_wan_dit(root / "dit_low.safetensors",
                                     channels=dit_channels)
    video = Wan22Model(config=ModelConfig(
        dit_paths=paths,
        vae_path=str(write_wan_vae(root / "vae.safetensors", channels=latent_channels)),
        text_encoder_path=str(root), device="cpu", offload_device="cpu"))
    return video, VideoPipelineController(video), calls, muxed


@pytest.fixture
def i2v_video(tmp_path, monkeypatch):
    """Wan I2V-A14B: the concatenating route, its two experts, no weights."""
    return _fake_wan(tmp_path, monkeypatch, channels=16, spatial=8, experts=True)


@pytest.fixture
def ti2v_video(tmp_path, monkeypatch):
    """TI2V-5B: a model with no carry route at all."""
    return _fake_wan(tmp_path, monkeypatch, channels=48, spatial=16, experts=False)


def _request(**kwargs) -> VideoSpec:
    base = dict(prompt="fox", width=480, height=320, frames=9, steps=4,
                guidance_scale=1.0)
    base.update(kwargs)
    return VideoSpec(**base)


# ------------------------------------------------------------------- renders

def test_an_asked_render_leaves_a_hand_off_beside_the_clip(i2v_video, tmp_path):
    _video, controller, _calls, muxed = i2v_video
    out = tmp_path / "one.mp4"
    controller.render(controller.resolve(_request(image=_red(), continuation=Continuation(role="first"))),
                      Cancellation(), _idle, out)
    assert muxed[-1][:2] == (9, "i2v")
    state = load_chain((tmp_path / "one.chain.safetensors").read_bytes())
    assert (state.model, state.variant) == ("wan22", "i2v_14b")
    assert (state.width, state.height, state.frames) == (480, 320, 9)
    assert state.fps == 16  # the variant's own, and the chain's tempo from here on
    assert state.role == "first" and state.tail_drop == 0  # Wan's is unmeasured
    # the picture's own latent frame: the keystone every later link starts from
    assert state.anchor.shape == (1, 16, 1, 40, 60)


def test_a_render_leaves_no_hand_off_unless_asked(i2v_video, tmp_path):
    _video, controller, _calls, _muxed = i2v_video
    for name, spec in (("default", _request(image=_red())),
                       ("explicit", _request(image=_red()))):
        out = tmp_path / f"{name}.mp4"
        controller.render(controller.resolve(spec), Cancellation(), _idle, out)
        assert out.read_bytes() == b"video"
        assert not (tmp_path / f"{name}.chain.safetensors").exists()


def test_a_link_continues_the_parents_tail(i2v_video, tmp_path):
    _video, controller, calls, muxed = i2v_video
    controller.render(controller.resolve(_request(image=_red(), continuation=Continuation(role="first"))),
                      Cancellation(), _idle, tmp_path / "one.mp4")
    parent = load_chain((tmp_path / "one.chain.safetensors").read_bytes())

    calls.clear()
    spec = controller.resolve(_request(prompt="run", continuation=Continuation(from_=dump_chain(parent))))
    assert (spec.mode, spec.carry_head) == ("carry", 2)
    assert spec.carry_sound_t == 0  # Wan has no sound to carry, asked or not
    assert (spec.width, spec.height) == (parent.width, parent.height)
    controller.render(spec, Cancellation(), _idle, tmp_path / "two.mp4")

    # anchor and tail entered as latents; the codec saw neither
    assert "vae_encode" not in calls
    # The mux receives the delivered length: the head decoded, warmed the codec,
    # and was cut.
    assert muxed[-1] == (4, "carry", 4, 2)
    # and the chain hands on: the next link continues clip two, still under
    # the same anchor — one VAE trip for the whole chain, at its first frame.
    grandchild = load_chain((tmp_path / "two.chain.safetensors").read_bytes())
    assert grandchild.frames == 9
    assert grandchild.role == "mid"  # it goes on, so it says so
    torch.testing.assert_close(grandchild.anchor, parent.anchor)


def test_last_ends_the_line_without_a_hand_off(i2v_video, tmp_path):
    _video, controller, _calls, muxed = i2v_video
    controller.render(controller.resolve(_request(image=_red(), continuation=Continuation(role="first"))),
                      Cancellation(), _idle, tmp_path / "one.mp4")
    parent = (tmp_path / "one.chain.safetensors").read_bytes()
    controller.render(controller.resolve(_request(continuation=Continuation(from_=parent, role="last"))),
                      Cancellation(), _idle, tmp_path / "two.mp4")
    assert muxed[-1][1] == "carry"  # it continued; it just ends the line
    assert not (tmp_path / "two.chain.safetensors").exists()


def test_a_link_that_hands_the_chain_on_gives_up_its_tail(i2v_video, tmp_path,
                                                         monkeypatch):
    """A model whose clip winds down at the end drops those frames from every
    delivery that a later link will continue; the number is the plan's."""
    video, controller, _calls, muxed = i2v_video
    monkeypatch.setattr(video, "carry_plan",
                        lambda: CarryPlan(temporal=4, default_head=2, tail_drop=4))
    controller.render(controller.resolve(_request(image=_red(), continuation=Continuation(role="first"))),
                      Cancellation(), _idle, tmp_path / "one.mp4")
    assert muxed[-1] == (5, "i2v", 5, 0)  # 9 sampled, 4 given up to the wind-down
    state = load_chain((tmp_path / "one.chain.safetensors").read_bytes())
    assert (state.role, state.tail_drop) == ("first", 4)


def test_the_head_rides_the_expert_boundary(i2v_video, tmp_path):
    """Both experts walk the clip; the conditioning is set once, before the first,
    and the second span must see it exactly as the first did."""
    _video, controller, calls, _muxed = i2v_video
    controller.render(controller.resolve(_request(image=_red(), continuation=Continuation(role="first"))),
                      Cancellation(), _idle, tmp_path / "one.mp4")
    parent = dump_chain(load_chain((tmp_path / "one.chain.safetensors").read_bytes()))
    calls.clear()
    controller.render(controller.resolve(_request(continuation=Continuation(from_=parent, role="mid"))),
                      Cancellation(), _idle, tmp_path / "two.mp4")

    forwards = [call for call in calls if call[0] == "dit"]
    assert {tag for _k, tag, _ch in forwards} == {"dit", "dit_low"}
    # 16 channels of clip plus 20 of conditioning, every step of both spans.
    assert {ch for _k, _tag, ch in forwards} == {36}


# ------------------------------------------------------------- carry geometry

def test_the_carry_lays_anchor_and_raw_motion_the_svi_way(i2v_video):
    video, *_ = i2v_video
    tail = torch.arange(16 * 4 * 2 * 3, dtype=torch.float32).reshape(1, 16, 4, 2, 3)
    anchor = torch.full((1, 16, 1, 2, 3), 0.5)
    parent = ChainState(latents=tail, anchor=anchor, model="wan22")
    clip = video.carry_condition(parent, head_t=3, sound_t=0, total_t=5)

    # pure noise steps alongside: nothing is pinned, no token is told its timestep
    assert clip.first_frame is None and clip.timestep_mask is None
    channels = clip.channels
    assert channels.shape == (1, 20, 5, 2, 3)
    mask, content = channels[:, :4], channels[:, 4:]
    # the anchor is the only frame marked given; the motion context sits under
    # a mask of zero, a hint the LoRAs read, not a promise the mask would enforce
    assert mask[:, :, 0].eq(1).all() and mask[:, :, 1:].eq(0).all()
    torch.testing.assert_close(content[:, :, :1], anchor)
    torch.testing.assert_close(content[:, :, 1:3], tail[:, :, -2:])
    assert content[:, :, 3:].eq(0).all()


def test_a_hand_off_without_an_anchor_continues_nothing(i2v_video, tmp_path):
    _video, controller, _calls, _muxed = i2v_video
    hand_off = dump_chain(ChainState(latents=torch.zeros(1, 16, 3, 40, 60),
                                     model="wan22", variant="i2v_14b",
                                     width=480, height=320, frames=9, fps=16, seed=1))
    # whether a hand-off needs an anchor is the route's question, not the
    # container's: resolve admits it, the concatenating route refuses it
    spec = controller.resolve(_request(continuation=Continuation(from_=hand_off, role="mid")))
    assert spec.mode == "carry"
    with pytest.raises(ValueError, match="no anchor"):
        controller.render(spec, Cancellation(), _idle, tmp_path / "two.mp4")


def test_a_mismatched_anchor_is_refused(i2v_video):
    video, *_ = i2v_video
    parent = ChainState(latents=torch.zeros(1, 16, 4, 2, 3),
                        anchor=torch.zeros(1, 16, 2, 2, 3), model="wan22")
    with pytest.raises(ValueError, match="not one 16-channel frame"):
        video.carry_condition(parent, head_t=2, sound_t=0, total_t=5)


def test_a_head_with_no_room_to_grow_is_refused(i2v_video):
    video, *_ = i2v_video
    parent = ChainState(latents=torch.zeros(1, 16, 4, 2, 3),
                        anchor=torch.zeros(1, 16, 1, 2, 3), model="wan22")
    with pytest.raises(ValueError, match="leaves no clip to continue|leaves nothing"):
        video.carry_condition(parent, head_t=4, sound_t=0, total_t=4)


# ----------------------------------------------------------------- refusals

def test_the_continuation_refuses_the_positions_it_cannot_play():
    from pydantic import ValidationError

    # a hand-off names its role itself: continuing without one is mid
    assert _request(continuation=Continuation(from_=b"x")).chain_role == "mid"
    with pytest.raises(ValidationError, match="first starts a chain"):
        _request(continuation=Continuation(from_=b"x", role="first"))
    with pytest.raises(ValidationError, match="never given"):
        _request(continuation=Continuation(role="mid"))
    with pytest.raises(ValidationError, match="never given"):
        _request(continuation=Continuation(role="last"))
    # the old on/off grammar is gone, not translated
    with pytest.raises(ValidationError):
        _request(continuation=Continuation(role="on"))
    # the sound window describes a continuation like the head does
    with pytest.raises(ValidationError, match="continues nothing"):
        _request(continuation=Continuation(sound=18))


def test_a_sound_window_on_a_silent_route_is_refused(i2v_video):
    _video, controller, _calls, _muxed = i2v_video
    hand_off = dump_chain(ChainState(latents=torch.zeros(1, 16, 3, 40, 60),
                                     anchor=torch.zeros(1, 16, 1, 40, 60),
                                     model="wan22", variant="i2v_14b",
                                     width=480, height=320, frames=9, fps=16, seed=1))
    with pytest.raises(ValueError, match="no sound"):
        controller.resolve(_request(continuation=Continuation(from_=hand_off, sound=18)))


def test_a_model_without_a_carry_route_refuses_a_hand_off(ti2v_video):
    _video, controller, _calls, _muxed = ti2v_video
    hand_off = dump_chain(ChainState(latents=torch.zeros(1, 48, 3, 4, 6),
                                     model="wan22", variant="ti2v_5b",
                                     width=480, height=320, frames=9, fps=16, seed=1))
    with pytest.raises(ValueError, match="no carry route"):
        controller.resolve(_request(continuation=Continuation(from_=hand_off, role="mid")))


def test_a_hand_off_belongs_to_its_model(i2v_video):
    _video, controller, _calls, _muxed = i2v_video
    hand_off = dump_chain(ChainState(latents=torch.zeros(1, 16, 3, 4, 6),
                                     model="h3video", width=480, height=320,
                                     frames=9, fps=16, seed=1))
    with pytest.raises(ValueError, match="belongs to its model"):
        controller.resolve(_request(continuation=Continuation(from_=hand_off, role="mid")))


def test_a_chain_keeps_its_canvas(i2v_video):
    _video, controller, _calls, _muxed = i2v_video
    hand_off = dump_chain(ChainState(latents=torch.zeros(1, 16, 3, 40, 60),
                                     anchor=torch.zeros(1, 16, 1, 40, 60),
                                     model="wan22", variant="i2v_14b",
                                     width=480, height=320, frames=9, fps=16, seed=1))
    with pytest.raises(ValueError, match=r"480x320 clip at 640x640"):
        controller.resolve(_request(continuation=Continuation(from_=hand_off, role="mid"),
                                    width=640, height=640))


def test_a_join_has_one_tempo(i2v_video):
    _video, controller, _calls, _muxed = i2v_video
    hand_off = dump_chain(ChainState(latents=torch.zeros(1, 16, 3, 40, 60),
                                     anchor=torch.zeros(1, 16, 1, 40, 60),
                                     model="wan22", variant="i2v_14b",
                                     width=480, height=320, frames=9, fps=16, seed=1))
    with pytest.raises(ValueError, match="one tempo"):
        controller.resolve(_request(continuation=Continuation(from_=hand_off, role="mid"), fps=24))


def test_a_carry_is_not_an_image(i2v_video):
    with pytest.raises(ValueError, match="no opening image"):
        _request(continuation=Continuation(from_=b"anything"), image=_red())


def test_a_continuation_may_still_look_at_things(i2v_video):
    from thenoise.video.spec import Guide

    spec = _request(continuation=Continuation(from_=b"anything"),
                    references=[Guide(media=b"png")])
    assert spec.mode == "carry"


def test_end_image_closes_only_the_last_link():
    with pytest.raises(ValueError, match="role is last"):
        _request(continuation=Continuation(from_=b"anything", role="mid"),
                 end_image=b"x")
    _request(continuation=Continuation(from_=b"anything", role="last"),
             end_image=b"x")


def test_a_wan_hand_off_takes_no_conditions(i2v_video):
    from thenoise.video.spec import Guide

    _video, controller, _calls, _muxed = i2v_video
    hand_off = dump_chain(ChainState(latents=torch.zeros(1, 16, 3, 40, 60),
                                     anchor=torch.zeros(1, 16, 1, 40, 60),
                                     model="wan22", variant="i2v_14b",
                                     width=480, height=320, frames=9, fps=16,
                                     seed=1))
    with pytest.raises(ValueError, match="anywhere to put them"):
        controller.resolve(_request(continuation=Continuation(from_=hand_off, role="mid"),
                                    references=[Guide(media=b"png")]))

def test_a_window_without_a_parent_is_refused():
    with pytest.raises(ValueError, match="continues nothing"):
        _request(continuation=Continuation(frames=5))


def test_a_head_must_leave_frames_to_deliver(i2v_video):
    _video, controller, _calls, _muxed = i2v_video
    hand_off = dump_chain(ChainState(latents=torch.zeros(1, 16, 3, 40, 60),
                                     anchor=torch.zeros(1, 16, 1, 40, 60),
                                     model="wan22", variant="i2v_14b",
                                     width=480, height=320, frames=9, fps=16, seed=1))
    with pytest.raises(ValueError, match="nothing to deliver"):
        controller.resolve(_request(continuation=Continuation(from_=hand_off, frames=9)))

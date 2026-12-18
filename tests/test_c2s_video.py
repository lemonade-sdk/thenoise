"""Coarse-to-fine on the video side: plan shape, the pack bridge, h3_video's moves."""
from types import SimpleNamespace

import torch

from thenoise.dit.h3.layout import Keyframe, Reference
from thenoise.models import h3_video as hv
from thenoise.models.h3_video import H3VideoModel, _Streams
from thenoise.samplers import Step
from thenoise.utils import c2s

SUPPORT = H3VideoModel.c2s_support(None)


def _streams(t=4, h=12, w=16, c=4, ca=2, audio_t=5):
    return _Streams(video=(c, t, h, w), audio=(ca, 2, audio_t))


class TestPlan:
    def test_frame_axis_stays_locked(self):
        sigmas = [1.0 - i / 12 for i in range(13)]
        grids = c2s.coarse_grids(sigmas, (4, 84, 96), SUPPORT.spectrum,
                                 SUPPORT.delta,
                                 spatial_align=SUPPORT.spatial_align)
        assert all(g[0] == 4 for g in grids)
        assert all(g[1] % 2 == 0 and g[2] % 2 == 0 for g in grids)
        assert grids[-1] == (4, 84, 96)
        assert grids[0][1] < 84   # the point of the whole exercise
        hs = [g[1] for g in grids]
        assert hs == sorted(hs)   # grids never shrink


class TestPackView:
    def _view(self, streams):
        model = object.__new__(H3VideoModel)
        model._streams = lambda params: streams
        return model.c2s_view(None)

    def test_round_trip(self):
        streams = _streams()
        video = torch.randn(1, 4, 4, 12, 16)
        audio = torch.randn(1, 2, 2, 5)
        flat = streams.join(video, audio)
        view = self._view(streams)
        assert view.target == (4, 12, 16)
        assert torch.equal(view.to_frame(view.to_canvas(flat, (4, 12, 16))), flat)

    def test_audio_passes_through_a_move_untouched(self):
        streams = _streams()
        video = torch.randn(1, 4, 4, 12, 16)
        audio = torch.randn(1, 2, 2, 5)
        flat = streams.join(video, audio)
        view = self._view(streams)
        moved = view.to_frame(c2s.spectral_downsample(
            view.to_canvas(flat, (4, 12, 16)), (4, 6, 8)))
        _, moved_audio = _streams(t=4, h=6, w=8).split(moved)
        assert torch.equal(moved_audio, audio)


class TestH3VideoMoves:
    def _model(self, pinned_refs, ahead_refs):
        model = object.__new__(H3VideoModel)
        model.dtype = torch.float32
        cleared: list = []
        model.dit = SimpleNamespace(
            pe_embedder=SimpleNamespace(clear=lambda: cleared.append("clear")),
            prepare_rope=lambda layout, dtype, name="cond": None)
        model._streams_ = _streams()
        model._c2s_coarse = False
        model._c2s_refs = [*pinned_refs, *ahead_refs]
        model._c2s_pinned_videos = len(pinned_refs)
        model._c2s_layout_args = (
            [Keyframe(frame=0)],
            [Reference(kind="image", latent_t=1, latent_h=r.shape[-2],
                       latent_w=r.shape[-1]) for r in ahead_refs],
            7, None)
        model._c2s_full_grid = (4, 12, 16)
        return model

    def test_pinned_ride_and_ahead_stay_native(self):
        gen = torch.Generator().manual_seed(3)
        pinned = torch.randn(1, 4, 1, 12, 16, generator=gen)
        ahead = torch.randn(1, 4, 1, 12, 16, generator=gen)
        model = self._model([pinned], [ahead])

        model.on_c2s_grid((4, 6, 8), None)
        assert model._keyframes[1] is ahead       # disjoint: native, untouched
        assert model._keyframes[0].shape == (1, 4, 1, 6, 8)
        assert model._streams_.video == (4, 4, 6, 8)
        assert model._streams_.audio == (2, 2, 5)  # the sound never moves
        assert model._layout.latents == (4, 6, 8)
        assert model._c2s_coarse is True

        model.on_c2s_grid((4, 12, 16), None)      # landing returns the original
        assert model._keyframes[0] is pinned
        assert model._streams_.video == (4, 4, 12, 16)
        assert model._c2s_coarse is False

    def test_coarse_steps_ask_the_trunk_for_dense_attention(self):
        model = self._model([], [])
        model.device = "cpu"
        model._shift = 12.0
        model._seed = 0
        model._refining = None
        model._sample_sigmas = None
        model._condition_audio = []
        seen: list = []

        def trunk(video, audio, sigma, audio_sigma, context, layout, keyframes, **kw):
            seen.append(kw.get("dense"))
            return torch.zeros_like(video), torch.zeros_like(audio)

        trunk.pe_embedder = SimpleNamespace(clear=lambda: None)
        trunk.prepare_rope = lambda *a, **k: None
        model.dit = trunk
        model.on_c2s_grid((4, 6, 8), None)
        flat = model._streams_.join(torch.randn(1, 4, 4, 6, 8),
                                    torch.randn(1, 2, 2, 5))
        model._velocity(flat, 0.9, torch.zeros(1, 7, 4), model._layout, None)
        assert seen == [True]
        model.on_c2s_grid((4, 12, 16), None)
        flat = model._streams_.join(torch.randn(1, 4, 4, 12, 16),
                                    torch.randn(1, 2, 2, 5))
        model._velocity(flat, 0.4, torch.zeros(1, 7, 4), model._layout, None)
        assert seen == [True, False]

    def test_pinned_keep_native_amplitude(self):
        # grid_refs owns that promise; this pins the wiring to the shared
        # helper rather than to a plain resize.
        gen = torch.Generator().manual_seed(5)
        src = torch.nn.functional.avg_pool2d(
            torch.randn(1, 4, 12, 16, generator=gen), 3, stride=1, padding=1)
        model = self._model([src], [])
        model.on_c2s_grid((4, 6, 8), None)
        base = src.float().std(dim=(-2, -1))
        got = model._keyframes[0].float().std(dim=(-2, -1))
        assert torch.allclose(got, base, rtol=0.02)

    def test_transition_moves_the_pack_and_not_the_sound(self):
        streams_full = _streams()
        video = torch.randn(1, 4, 4, 12, 16)
        audio = torch.randn(1, 2, 2, 5)
        flat = streams_full.join(video, audio)
        model = self._model([], [])
        model._streams = lambda params: streams_full
        view = model.c2s_view(None)
        transition = c2s.C2STransition([1.0, 0.5, 0.0], (4, 12, 16), SUPPORT,
                                       seed=11, view=view,
                                       on_grid=model.on_c2s_grid)
        coarse = transition.grids[0]
        assert coarse != (4, 12, 16), "a target this small needs its own plan"
        x = transition.open(flat)
        coarse_streams = _Streams(video=(4, *coarse), audio=(2, 2, 5))
        assert x.shape == (1, coarse_streams.video_rows
                           + coarse_streams.audio_rows)
        assert model._streams_.video == (4, *coarse)
        _, sound = coarse_streams.split(x)
        # Step 0 downsamples the noise field; the audio rows are that same
        # field's audio, so they are exactly what they were.
        assert torch.equal(sound, audio)

    def test_a_whole_plan_walks_the_pack(self):
        # open moves once; every later move goes through enter, which hands
        # to_canvas the grid the walk stands on — not the run's.
        streams_full = _streams(h=24, w=32)
        video = torch.randn(1, 4, 4, 24, 32)
        audio = torch.randn(1, 2, 2, 5)
        flat = streams_full.join(video, audio)
        model = self._model([], [])
        model._streams = lambda params: streams_full
        sigmas = [1.0 - i / 8 for i in range(9)]
        transition = c2s.C2STransition(sigmas, (4, 24, 32), SUPPORT, seed=3,
                                       view=model.c2s_view(None),
                                       on_grid=model.on_c2s_grid)
        assert transition.grids[0] != (4, 24, 32)
        x = transition.open(flat)
        for i, g in enumerate(transition.grids):
            x, _, _ = transition.enter(
                x, Step(t=torch.tensor(sigmas[i]),
                        delta=torch.tensor(sigmas[i] - sigmas[i + 1])), i)
            assert x.shape == (1, 4 * g[0] * g[1] * g[2]
                               + streams_full.audio_rows), f"grid {g}"
        assert model._streams_.video == (4, 4, 24, 32)   # landed on the canvas
        _, sound = streams_full.split(x)
        assert torch.equal(sound, audio)                 # the sound never moved


class TestWanMoves:
    """Grid moves on the plain-5D walk: only the pinned condition is rebuilt."""

    def _model(self, clip, full=(4, 12, 16)):
        from thenoise.models.wan_video import Wan22Model
        model = object.__new__(Wan22Model)
        model.dtype = torch.float32
        model.dit = SimpleNamespace(params=SimpleNamespace(patch_size=(1, 2, 2)))
        model._clip = clip
        model._c2s_clip = clip
        model._c2s_full_grid = full
        model._c2s_coarse = False
        return model

    def test_first_frame_rides_and_the_token_mask_follows(self):
        from thenoise.models.wan_video import ClipReference
        src = torch.randn(1, 4, 1, 12, 16)
        model = self._model(ClipReference(first_frame=src,
                                         timestep_mask=torch.ones(1, 4 * 6 * 8)))
        model.on_c2s_grid((4, 6, 8), None)
        assert model._c2s_coarse is True
        assert model._clip.first_frame.shape == (1, 4, 1, 6, 8)
        assert model._clip.timestep_mask.shape == (1, 4 * 3 * 4)
        assert model._clip.timestep_mask[0, :12].eq(0).all()   # frame 0 pinned
        assert model._clip.timestep_mask[0, 12:].eq(1).all()

        model.on_c2s_grid((4, 12, 16), None)                   # landing
        assert model._clip.first_frame is src
        assert model._c2s_coarse is False

    def test_channels_ride_whole(self):
        from thenoise.models.wan_video import ClipReference
        model = self._model(ClipReference(channels=torch.randn(1, 20, 4, 12, 16)))
        src = model._clip.channels
        model.on_c2s_grid((4, 10, 14), None)
        assert model._clip.channels.shape == (1, 20, 4, 10, 14)
        model.on_c2s_grid((4, 12, 16), None)
        assert model._clip.channels is src

    def test_a_run_without_a_reference_moves_untouched(self):
        model = self._model(None)
        model.on_c2s_grid((4, 6, 8), None)
        assert model._clip is None
        assert model._c2s_coarse is True

    def test_a_first_span_plan_is_the_whole_plan_prefix(self):
        # The controller hosts the coarse phase in the first expert's span;
        # that only means the same thing if grids depend on no future sigma.
        sigmas = [1.0 - i / 20 for i in range(21)]
        support = SUPPORT
        full = c2s.coarse_grids(sigmas, (4, 64, 64), support.spectrum,
                                support.delta,
                                spatial_align=support.spatial_align)
        head = c2s.coarse_grids(sigmas[:11], (4, 64, 64), support.spectrum,
                                support.delta,
                                spatial_align=support.spatial_align)
        assert len(set(full)) > 1
        assert head == full[:10]

    def test_a_two_expert_turbo_plan_lands_at_the_handoff(self):
        # The 14B turbo recipe: four steps at shift 5, sigma 0.875 boundary —
        # two steps per expert. Without a forced landing the first span ends
        # coarse and the low-noise expert inherits an off-grid walk.
        sigmas = [1.0, 0.9375, 0.8333, 0.625, 0.0]
        target = (8, 88, 160)
        support = c2s.C2SSupport(c2s.Spectrum(A_sp=423.09, beta_sp=2.359),
                                 name="wan_video")
        span0 = sigmas[:3]
        bare = c2s.coarse_grids(span0, target, support.spectrum, support.delta,
                                spatial_align=support.spatial_align)
        assert bare[-1] != target          # the hole this guards
        transition = c2s.C2STransition(span0, target, support, seed=1,
                                       land_at_end=True)
        assert transition.grids == [bare[0], target]
        x = torch.randn(1, 4, *target)
        x = transition.open(x)
        assert tuple(x.shape[-3:]) == transition.grids[0]
        x, _, jumped = transition.enter(
            x, Step(t=torch.tensor(span0[1]),
                    delta=torch.tensor(span0[1] - span0[2])), 1)
        assert jumped and tuple(x.shape[-3:]) == target
        # A single span never needs the forcing: the descent lands by itself.
        whole = c2s.C2STransition(sigmas, target, support, seed=1,
                                  land_at_end=True)
        assert whole.grids[-1] == target


# ----------------------------------------------------------- LTX video moves


class _LTXTrunk:
    """Stands in for the LTX transformer, recording the geometry that reaches it."""

    def __init__(self):
        self.config = SimpleNamespace(timestep_scale_multiplier=1.0,
                                      use_keyframes_abs_pos_embedding=False)
        self.dtype = torch.float32
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        video = kw["hidden_states"]
        audio = kw["audio_hidden_states"]
        return torch.zeros_like(video), torch.zeros_like(audio)


def _ltx_params(frames=33, height=96, width=128):
    return SimpleNamespace(frames=frames, height=height, width=width, fps=24)


def _ltx_model():
    from thenoise.models.ltx_video import LTXVideo
    model = LTXVideo.__new__(LTXVideo)
    model._device = "cpu"
    model.device = "cpu"
    model.vae = SimpleNamespace(temporal_compression_ratio=8,
                                spatial_compression_ratio=32,
                                latent_channels=128)
    model.dit = _LTXTrunk()
    model._segment = SimpleNamespace(params=_ltx_params())
    return model


class TestLTXMoves:
    FULL = (5, 3, 4)  # frames=33, 96x128 canvas at the 32x codec
    AUDIO_ROWS = 9

    def test_view_round_trip(self):
        from thenoise.models.ltx_video import _pack
        model = _ltx_model()
        params = _ltx_params()
        audio = torch.randn(1, self.AUDIO_ROWS, 128)
        canvas = torch.randn(1, 128, *self.FULL)
        x = torch.cat((_pack(canvas), audio), dim=1)

        view = model.c2s_view(params)
        assert view.target == self.FULL
        back = view.to_frame(view.to_canvas(x, self.FULL))
        assert torch.equal(back, x)

    def test_a_whole_plan_walks_the_pack(self):
        # open moves once; every later move goes through enter, which hands
        # to_canvas the grid the walk stands on -- not the run's.
        from thenoise.models.ltx_video import LTXVideo, _pack
        model = _ltx_model()
        target = (9, 24, 32)
        model._c2s_full_grid = target  # prepare_latent records this each run
        params = _ltx_params(frames=65, height=768, width=1024)
        audio = torch.randn(1, self.AUDIO_ROWS, 128)
        canvas = torch.randn(1, 128, *target)
        x = torch.cat((_pack(canvas), audio), dim=1)

        sigmas = [1.0 - i / 8 for i in range(9)]
        plan = c2s.C2STransition(sigmas, target, LTXVideo.c2s_support(None),
                                 seed=3, view=model.c2s_view(params),
                                 on_grid=model.on_c2s_grid)
        assert plan.grids[0] != target
        x = plan.open(x)
        for i, g in enumerate(plan.grids):
            x, _, _ = plan.enter(
                x, Step(t=torch.tensor(sigmas[i]),
                        delta=torch.tensor(sigmas[i] - sigmas[i + 1])), i)
            assert x.shape == (1, g[0] * g[1] * g[2] + self.AUDIO_ROWS, 128)
        assert model._c2s_grid is None                    # landed on the canvas
        assert torch.equal(x[:, target[0] * target[1] * target[2]:], audio)

    def test_pins_ride_the_grid_and_land_untouched(self):
        from thenoise.models.ltx_video import Clip, Frame
        model = _ltx_model()
        start = torch.randn(1, 128, 1, 3, 4)
        clip = Clip(start=Frame(low=start))
        model._c2s_full_grid = self.FULL
        model._c2s_clip = clip
        model._clip = clip

        model.on_c2s_grid((5, 2, 4), None)
        assert model._c2s_grid == (5, 2, 4)
        assert model._clip.start.low.shape == (1, 128, 1, 2, 4)
        assert model._clip.start.low is not start

        model.on_c2s_grid((5, 3, 4), None)
        assert model._c2s_grid is None
        assert model._clip.start.low is start  # the encode's own tensor again

    def test_velocity_follows_the_walk(self):
        from thenoise.models.ltx_video import Clip, Frame, _pack
        model = _ltx_model()
        start = torch.randn(1, 128, 1, 3, 4)
        clip = Clip(start=Frame(low=start))
        model._c2s_full_grid = self.FULL
        model._c2s_clip = clip
        model._clip = clip
        model.on_c2s_grid((5, 2, 4), None)

        nv = 5 * 2 * 4
        x = torch.randn(1, nv + self.AUDIO_ROWS, 128)
        out = model._velocity(x, torch.tensor(0.5), "vcond", "acond", None)

        call = model.dit.calls[-1]
        assert call["hidden_states"].shape == (1, nv, 128)
        assert call["audio_hidden_states"].shape == (1, self.AUDIO_ROWS, 128)
        assert (call["num_frames"], call["height"], call["width"]) == (5, 2, 4)
        # The pinned first frame carries the resampled picture, and its
        # per-token timestep is zero so the solver leaves it alone.
        assert torch.allclose(call["hidden_states"][:, :8],
                              _pack(model._clip.start.low))
        assert torch.count_nonzero(call["timestep"][:, :8]) == 0
        assert out.shape == x.shape

    def test_a_small_canvas_refuses_the_plan(self):
        # A canvas under the physical floor (16 cells per side -- ~512px at
        # this codec) has no legal coarse grid, so the plan there is no plan
        # and the run stays bit-identical to a dense one.
        from thenoise.models.ltx_video import LTXVideo
        sigmas = [1.0 - i / 8 for i in range(9)]
        plan = c2s.C2STransition(sigmas, self.FULL,
                                 LTXVideo.c2s_support(None), seed=1)
        assert all(g == self.FULL for g in plan.grids)

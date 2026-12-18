"""C2S schedule math and spectral transitions.

The numbers are pinned three ways: against hand-computed values of the paper's
equations, against internal identities (the cutoff must invert the activation
time; the expansion must land the flow marginal exactly), and against the
vendored reference implementation of the ComfyUI C2S node — an oracle drift
must be a decision in, not an accident.
"""
import math

import pytest
import torch

from conftest import cuda_only
from fixtures.c2s_node_schedule import (
    SPECTRUM_PRESETS,
    C2SConfig,
    build_resolution_schedule,
    compute_sparse_window,
)
from thenoise.samplers.base import Step
from thenoise.utils import c2s


def _spectrum(name: str) -> c2s.Spectrum:
    p = SPECTRUM_PRESETS[name]
    return c2s.Spectrum(p["A_sp"], p["beta_sp"], p["A_tm"], p["beta_tm"])


IMAGE = _spectrum("Image (FLUX / Ideogram)")
WAN = _spectrum("Video (WAN 2.2)")
H3 = _spectrum("Video (MiniMax H3 / FastH3)")


def _sigmas(n: int) -> list[float]:
    return torch.linspace(1.0, 0.0, n + 1)[:-1].tolist() + [0.0]


# ------------------------------------------------------- activation/cutoff math


class TestCutoff:
    def test_inverts_activation_time(self):
        """The closed-form cutoff must agree with the Eq. 5 it inverts."""
        delta = 1e-4
        for omega in (0.5, 1.0, 4.0, 17.0, 60.0, 220.0):
            t = IMAGE.activation_time(omega, delta)
            assert IMAGE.cutoff(t, delta) == pytest.approx(omega, rel=1e-6)

    def test_edges(self):
        assert IMAGE.cutoff(1.0, 1e-4) == 0.0
        assert IMAGE.cutoff(0.0, 1e-4) == math.inf
        assert IMAGE.activation_time(1e-9, 1e-4) == pytest.approx(1.0, abs=1e-3)

    def test_monotone_increasing_along_the_walk(self):
        """t falls as denoising proceeds; resolvability (the cutoff) only grows."""
        cuts = [IMAGE.cutoff(t, 3e-4) for t in _sigmas(12)]
        assert cuts == sorted(cuts)

    def test_no_temporal_spectrum_is_unlockable(self):
        """A zero spectral band means infinite cutoff: nothing to reserve, stay full."""
        assert IMAGE.cutoff(0.5, 1e-4, temporal=True) == math.inf
        assert IMAGE.resolved_frequency(0.5, 0.3, temporal=True) == 0.0

    def test_resolved_frequency_hand_computed(self):
        # t = 0.5 puts sigma_t at 1, so omega_eta is just (A*eta/(1-eta))^(1/beta).
        s = c2s.Spectrum(A_sp=4.0, beta_sp=2.0)
        assert s.resolved_frequency(0.5, 0.5) == pytest.approx(2.0)
        assert s.resolved_frequency(1.0, 0.5) == 0.0
        assert s.resolved_frequency(0.0, 0.5) == math.inf

    def test_resolved_frequency_monotone(self):
        vals = [WAN.resolved_frequency(t, 0.3) for t in _sigmas(12)]
        assert vals == sorted(vals)


# ------------------------------------------------------------------ coarse grids


class TestCoarseGrids:
    def test_image_shape_bounds_and_ordering(self):
        grids = c2s.coarse_grids(_sigmas(12), (64, 64), IMAGE, 3e-4)
        assert len(grids) == 12
        hs = [h for h, _ in grids]
        ws = [w for _, w in grids]
        assert hs == sorted(hs) and ws == sorted(ws)
        assert all(h <= 64 and w <= 64 and h % 2 == 0 and w % 2 == 0 for h, w in grids)
        assert grids[0] == (32, 32)  # t = 1: the floor is all that survives

    def test_tiny_delta_stays_dense(self):
        grids = c2s.coarse_grids(_sigmas(8), (64, 48), IMAGE, 1e-7)
        # t = 1.0 is pure noise under any tolerance: only that first step is
        # coarse; every resolvable step runs full-res.
        assert grids[0] == (32, 24)
        assert grids[1:] == [(64, 48)] * 7

    def test_video_temporal_locked_by_default(self):
        grids = c2s.coarse_grids(_sigmas(8), (8, 32, 32), WAN, 3e-4)
        assert all(g[0] == 8 for g in grids)

    def test_video_temporal_unlocks_with_floor_and_spectrum(self):
        grids = c2s.coarse_grids(_sigmas(8), (8, 32, 32), WAN, 3e-4,
                                 min_temporal_scale=0.5)
        ts = [g[0] for g in grids]
        assert ts == sorted(ts)
        assert ts[0] >= 4 and ts[0] < 8
        assert ts[-1] == 8

    def test_image_target_rank(self):
        with pytest.raises(ValueError, match="target"):
            c2s.coarse_grids(_sigmas(4), (2, 64, 64, 8), IMAGE, 3e-4)


# ------------------------------------------------------------- oracle parity


ORACLE_CASES = [
    pytest.param("Image (FLUX / Ideogram)", (64, 64), 3e-4, 0.5, 1.0, False,
                 id="ideogram-image"),
    pytest.param("Video (WAN 2.2)", (5, 32, 32), 2e-3, 0.5, 0.5, False,
                 id="wan-video"),
    pytest.param("Video (MiniMax H3 / FastH3)", (9, 16, 16), 1.5e-4, 0.5, 1.0, True,
                 id="h3-temporal-locked"),
]


@pytest.mark.parametrize(("preset", "target", "delta", "mss", "mts", "h3"),
                         ORACLE_CASES)
@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_matches_node_resolution_schedule(preset, target, delta, mss, mts, h3, mode):
    sigmas = _sigmas(12)
    cfg = C2SConfig(**SPECTRUM_PRESETS[preset], delta=delta,
                    min_spatial_scale=mss, min_temporal_scale=mts,
                    spatial_align=2, temporal_align=1, is_minimax_h3=h3,
                    stage_mode=mode,
                    discrete_spatial_scales=(0.5, 0.75, 1.0),
                    discrete_temporal_scales=(0.5, 0.75, 1.0))
    node = build_resolution_schedule(sigmas, target[-2], target[-1],
                                     target[0] if len(target) == 3 else 1, cfg)
    ours = c2s.coarse_grids(sigmas, target, _spectrum(preset), delta,
                            min_spatial_scale=mss, min_temporal_scale=mts,
                            spatial_align=2, temporal_align=1,
                            scales=(0.5, 0.75, 1.0) if mode == "discrete" else None)
    ours3 = [g if len(g) == 3 else (1, *g) for g in ours]
    assert ours3 == node


@pytest.mark.parametrize(("preset", "target", "delta", "mss", "mts", "h3"),
                         ORACLE_CASES)
def test_matches_node_sparse_window(preset, target, delta, mss, mts, h3):
    sigmas = _sigmas(12)
    cfg = C2SConfig(**SPECTRUM_PRESETS[preset], delta=delta, eta=0.30,
                    min_spatial_scale=mss, min_temporal_scale=mts,
                    spatial_align=2, temporal_align=1, is_minimax_h3=h3)
    full = target if len(target) == 3 else (1, *target)
    grids = c2s.coarse_grids(sigmas, target, _spectrum(preset), delta,
                             min_spatial_scale=mss, min_temporal_scale=mts,
                             spatial_align=2)
    ours = c2s.sparse_windows(sigmas, grids, target, _spectrum(preset), 0.30,
                              min_spatial_scale=mss, min_temporal_scale=mts)
    for i, sigma in enumerate(sigmas[:-1]):
        g_t, g_h, g_w = grids[i] if len(grids[i]) == 3 else (1, *grids[i])
        wt, ws = compute_sparse_window(float(sigma), g_t, g_h, g_w, *full, cfg)
        assert ours[i] == ((wt, ws, ws) if len(target) == 3 else (ws, ws))


class TestSparseWindows:
    def test_stay_legal_and_net_shrink(self):
        """Absolute windows may grow with the grid; the kept fraction shrinks.

        The window is recomputed per step as ``g(t)/omega_eta(t)`` — grid growth
        can outpace the shrinking ratio (the reference node does not clamp
        monotonicity either), so what is pinned is legality, a dense start, and
        a clearly sparser end.
        """
        target = (8, 32, 32)
        sigmas = _sigmas(10)
        grids = c2s.coarse_grids(sigmas, target, WAN, 3e-4, min_temporal_scale=0.5)
        wins = c2s.sparse_windows(sigmas, grids, target, WAN, 0.30,
                                  min_temporal_scale=0.5)
        assert len(wins) == 10
        for (wt, wh, ww), (gt, gh, gw) in zip(wins, grids):
            assert 1 <= wt <= gt and 1 <= wh <= gw and 1 <= ww <= gw
        wt, wh, _ = wins[0]
        gt, gh, _ = grids[0]
        assert (wt, wh) == (gt, gh)  # dense while uncertain
        wt, wh, _ = wins[-1]
        gt, gh, _ = grids[-1]
        assert wt <= gt // 2 and wh <= gh // 2  # local once confident

    def test_dense_end_and_tiny_eta(self):
        """At t -> 1 the window is the whole grid regardless of eta."""
        target = (64, 64)
        grids = [(64, 64)]
        wins = c2s.sparse_windows([1.0, 0.0], grids, target, IMAGE, 0.30)
        assert wins == [(64, 64)]

    def test_early_dense_late_local(self):
        target = (64, 64)
        sigmas = _sigmas(12)
        grids = c2s.coarse_grids(sigmas, target, IMAGE, 3e-4)
        wins = [w[0] for w in
                c2s.sparse_windows(sigmas, grids, target, IMAGE, 0.30)]
        assert wins[0] == grids[0][0]  # dense while uncertain
        assert wins[-1] < grids[-1][0] or grids[-1][0] == 1


# ---------------------------------------------------------------- DCT machinery


def _bandlimited(b, c, coarse, fine, seed=0):
    """A latent whose spectrum lives in the coarse band: unchanged (up to scale)
    by down/up-sampling, so transition identities are exact."""
    g = torch.Generator().manual_seed(seed)
    spec = torch.zeros(b, c, *fine)
    spec[..., :coarse[0], :coarse[1]] = torch.randn(b, c, *coarse, generator=g)
    return c2s._dct_nd(spec, (-2, -1), inverse=True)


class TestSpectralTransitions:
    def test_down_up_roundtrip_on_true_lowpass(self):
        """Down then up must return a DCT-lowpass latent at native amplitude.

        The signal is low-pass by construction (:func:`spectral_upsample` of a
        coarse field), so the crop keeps every coefficient; what the roundtrip
        must recover is the content at the input's std — clean-latent
        amplitude is the renormalization's job, not the crop's.
        """
        small = torch.randn(1, 2, 4, 6, generator=torch.Generator().manual_seed(3))
        x = c2s.spectral_upsample(small, (8, 12))
        coarse = c2s.spectral_downsample(x, (4, 6))
        back = c2s.spectral_upsample(coarse, (8, 12))
        assert back.shape == x.shape
        # Each resample keeps ITS OWN input's std; the crop rides the area
        # ratio, so the roundtrip amplitude is the coarse latent's.
        assert back.std().item() == pytest.approx(coarse.std().item(), rel=0.02)
        corr = torch.nn.functional.cosine_similarity(
            back.flatten()[None], x.flatten()[None])
        assert corr.item() > 0.999

    def test_upsample_preserves_constant_fields(self):
        x = torch.full((1, 4, 16, 16), 6.0)
        assert c2s.spectral_upsample(x, (32, 32)) == pytest.approx(6.0)

    def test_downsample_preserves_noise_variance(self):
        g = torch.Generator().manual_seed(1)
        x = torch.randn(8, 8, 32, 32, generator=g)
        small = c2s.spectral_downsample(x, (12, 12))
        assert small.var().item() == pytest.approx(1.0, rel=0.05)

    def test_crop_scales_constant_fields_by_sqrt_area_ratio(self):
        # Coefficient-preserving crops keep coefficient values and swap bases,
        # so any constant rides them at sqrt(n_old/n_new). Frame-changing
        # affines (latent shift/scale) must therefore run outside the resampler.
        x = torch.full((1, 4, 32, 32), 3.0)
        small = c2s.spectral_downsample(x, (16, 16))
        gain = math.sqrt((32 * 32) / (16 * 16))
        assert small.mean().item() == pytest.approx(3.0 * gain, rel=1e-5)

    def test_model_frame_order_defeats_the_latent_shift(self):
        # Regression: opening before prepare_latent downsampled the canonical
        # frame, whose per-channel mean is -shift/scale; the crop's DC gain
        # left a -(sqrt(n_old/n_new)-1)*shift offset in the loop field, and
        # the model spent the walk being faithful to it.
        from thenoise.dit.ideogram46.latent import LATENT_SHIFT, from_dit, to_dit

        noise = torch.randn(1, 128, 64, 48, generator=torch.Generator().manual_seed(3))
        shifted = torch.tensor(LATENT_SHIFT, dtype=torch.float32).view(1, 128, 1, 1)

        wrong = to_dit(c2s.spectral_downsample(from_dit(noise), (32, 24)))
        ghost = wrong.mean(dim=(0, 2, 3))
        assert torch.nn.functional.cosine_similarity(
            ghost, -shifted[0, :, 0, 0], dim=0) > 0.9

        right = c2s.spectral_downsample(to_dit(from_dit(noise)), (32, 24))
        assert right.mean(dim=(0, 2, 3)).abs().max() < 0.1
        assert torch.nn.functional.cosine_similarity(
            right.mean(dim=(0, 2, 3)), -shifted[0, :, 0, 0], dim=0) < 0.5

    def test_grow_shrunk_axes_raise(self):
        x = torch.randn(1, 1, 8, 8)
        with pytest.raises(ValueError, match="exceeds"):
            c2s.spectral_downsample(x, (12, 12))
        with pytest.raises(ValueError, match="below"):
            c2s.spectral_noise_expansion(x, (4, 4), 0.5)


class TestNoiseExpansion:
    def test_low_band_is_exact_and_high_band_is_marginal(self):
        b, c = 2, 2
        coarse, fine = (6, 8), (12, 16)
        alpha = math.sqrt(12 * 16 / (6 * 8))  # 2
        t = 0.4
        t_a = alpha * t / (1 + (alpha - 1) * t)
        denom = t + (1 - t) / alpha

        x0 = _bandlimited(b, c, (4, 6), coarse, seed=2)
        low_power = 0.0
        high_sum = 0.0
        k = 64
        kept_count = b * c * coarse[0] * coarse[1]
        new_count = b * c * (fine[0] - coarse[0]) * (fine[1] - coarse[1])
        for i in range(k):
            g = torch.Generator().manual_seed(100 + i)
            x = (1 - t) * x0 + t * torch.randn(b, c, *coarse, generator=g)
            out, t_out = c2s.spectral_noise_expansion(x, fine, t, generator=g)
            assert t_out == pytest.approx(t_a)
            spec = c2s._dct_nd(out, (-2, -1))
            low = spec[..., :coarse[0], :coarse[1]]
            # Deterministic part: the whole kept band is the input spectrum / denom.
            spec_in = c2s._dct_nd(x, (-2, -1))
            assert low == pytest.approx(spec_in / denom, abs=2e-3)
            low_power += low.pow(2).sum().item()
            high_sum += (spec[..., coarse[0]:, coarse[1]:]).pow(2).sum().item()

        p0 = c2s._dct_nd(x0, (-2, -1)).pow(2).sum().item()
        # Kept band: signal at its upsampled amplitude plus the input's own noise,
        # both restated at t_aligned; new corner: pure noise at t_aligned.
        expect_low = ((1 - t_a) * alpha) ** 2 * (p0 / kept_count) + t_a**2
        assert low_power / k / kept_count == pytest.approx(expect_low, rel=0.15)
        assert high_sum / k / new_count == pytest.approx(t_a**2, rel=0.15)

    def test_deterministic_under_seed(self):
        x = torch.randn(1, 2, 8, 8)
        a, ta = c2s.spectral_noise_expansion(x, (16, 16), 0.5,
                                             generator=torch.Generator().manual_seed(7))
        b, tb = c2s.spectral_noise_expansion(x, (16, 16), 0.5,
                                             generator=torch.Generator().manual_seed(7))
        assert torch.equal(a, b) and ta == tb

    def test_noop_expansion_returns_input(self):
        x = torch.randn(1, 1, 8, 8)
        out, t = c2s.spectral_noise_expansion(x, (8, 8), 0.5)
        assert out is x and t == 0.5

    def test_locked_axis_does_not_leak(self):
        """Expanding only H, W transforms only H, W: frames are independent.

        Same seed, two inputs differing in one frame: the other frames' outputs
        must be bit-identical (identical noise draw, per-frame DCT).
        """
        g = torch.Generator().manual_seed(3)
        x = torch.randn(1, 1, 3, 6, 8, generator=g)
        out1, _ = c2s.spectral_noise_expansion(x, (3, 12, 16), 0.5,
                                               generator=torch.Generator().manual_seed(6))
        x2 = x.clone()
        x2[:, :, 0] += 5.0
        out2, _ = c2s.spectral_noise_expansion(x2, (3, 12, 16), 0.5,
                                               generator=torch.Generator().manual_seed(6))
        assert torch.equal(out1[:, :, 1], out2[:, :, 1])
        assert torch.equal(out1[:, :, 2], out2[:, :, 2])
        assert not torch.equal(out1[:, :, 0], out2[:, :, 0])

    def test_unaligned_expansion_stays_at_t(self):
        x = torch.randn(1, 1, 8, 8)
        _, t_a = c2s.spectral_noise_expansion(x, (16, 16), 0.5, align_timestep=False)
        assert t_a == 0.5


class TestRenoiseLockedStream:
    def test_coefficients_land_on_marginal(self):
        t_old, t_new = 0.6, 0.9
        r = (1 - t_new) / (1 - t_old)
        std2 = t_new**2 - (r * t_old) ** 2
        assert r * (1 - t_old) == pytest.approx(1 - t_new)
        assert r**2 * t_old**2 + std2 == pytest.approx(t_new**2)

    def test_statistics(self):
        g = torch.Generator().manual_seed(5)
        x0 = torch.ones(4096)
        x = 0.4 * x0 + 0.6 * torch.randn(4096, generator=g)
        out = c2s.renoise_locked_stream(x, 0.6, 0.9, generator=g)
        assert out.mean().item() == pytest.approx(0.1, abs=0.05)
        assert out.std().item() == pytest.approx(0.9, rel=0.1)

    def test_backward_is_noop(self):
        x = torch.randn(4, 4)
        assert c2s.renoise_locked_stream(x, 0.9, 0.6, generator=None) is x


# ------------------------------------------------------------------- spectrum fit


class TestFitSpectrum:
    def test_recovers_power_law(self):
        n, beta, amp = 64, 2.0, 100.0
        g = torch.Generator().manual_seed(11)
        fy = torch.fft.fftfreq(n, d=1.0 / n)
        rad = torch.sqrt(fy[:, None] ** 2 + fy[None, :] ** 2).clamp(min=1.0)
        shape = (amp * rad ** (-beta)) ** 0.5
        # fft2 of a real draw is already Hermitian, so shaping it in frequency
        # space gives an exactly-real field with per-bin power amp * r^-beta.
        # Radial binning pulls the fitted intercept a little low and the slope
        # a little flat at small r — the estimator's own bias (Sec. B.1),
        # hence the tolerances.
        white = torch.fft.fft2(torch.randn(4, 2, n, n, generator=g), norm="ortho")
        spec = white * shape
        x = torch.fft.ifft2(spec, dim=(-2, -1), norm="ortho").real
        fit = c2s.fit_spectrum(x)
        assert fit.beta_sp == pytest.approx(beta, abs=0.25)
        assert fit.A_sp == pytest.approx(amp, rel=0.5)
        assert fit.A_tm == 0.0  # image latents give a temporal lock

    def test_video_fits_temporal_band(self):
        t, h, w, beta = 16, 16, 16, 1.5
        g = torch.Generator().manual_seed(12)
        white = torch.randn(2, 2, t, h, w, generator=g)
        ft = torch.fft.fftfreq(t, d=1.0 / t)
        shape = (9.0 * torch.abs(ft).clamp(min=1.0) ** (-beta)) ** 0.5
        spec = torch.fft.fft(white, dim=2, norm="ortho") * shape.view(1, 1, t, 1, 1)
        x = torch.fft.ifft(spec, dim=2, norm="ortho").real
        fit = c2s.fit_spectrum(x)
        assert fit.beta_tm == pytest.approx(beta, abs=0.4)


# ------------------------------------------------------------------- on device


class TestRunGlue:
    """C2S answers the ``optimizations`` seam: plan, open, enter."""

    SIGMAS = [1.0, 0.5, 0.25, 0.0]
    SUPPORT = c2s.C2SSupport(IMAGE, delta=0.01, name="glue")

    def _transition(self):
        return c2s.C2STransition(self.SIGMAS, (8, 8), self.SUPPORT, 7)

    def test_coarse_phase_is_an_optimization(self):
        from thenoise.utils.optimizations import COARSE_PHASE, OPTIMIZATIONS
        assert COARSE_PHASE in OPTIMIZATIONS

    def test_viewless_jump_notifies_the_model_with_the_resampled_x(self):
        # The 4D models no longer poll the shape in denoise_step; the transition
        # drives them. on_grid fires on open's park and on enter's expansion,
        # with the grid and the field resampled onto it, and not on a held step.
        seen: list[tuple[tuple[int, int], int]] = []
        t = c2s.C2STransition(self.SIGMAS, (8, 8), self.SUPPORT, 7,
                              on_grid=lambda grid, x: seen.append(
                                  (tuple(grid), tuple(x.shape[-2:]))))
        opened = t.open(torch.randn(1, 1, 8, 8))
        assert seen == [((4, 4), (4, 4))]        # parked on the coarse grid
        step = Step(t=torch.tensor(0.5), delta=torch.tensor(0.5))
        out, _, jumped = t.enter(opened, step, 0)   # still on the coarse grid
        assert not jumped and seen == [((4, 4), (4, 4))]
        out, _, jumped = t.enter(opened, step, 1)   # expands to the target
        assert jumped and seen == [((4, 4), (4, 4)), ((8, 8), (8, 8))]
        assert tuple(out.shape[-2:]) == (8, 8)       # the x handed over is the new field

    def test_plan_open_and_enter(self):
        t = self._transition()
        assert [tuple(g) for g in t.grids] == [(4, 4), (8, 8), (8, 8)]
        g = torch.Generator().manual_seed(0)
        x = torch.randn(1, 1, 8, 8, generator=g)
        coarse = t.open(x)
        assert coarse.shape == (1, 1, 4, 4)
        # Exact invariant, not a statistic: orthonormal crop keeps the band's energy.
        band = c2s._dct_nd(x, (-2, -1))[..., :4, :4]
        assert coarse.pow(2).mean().item() == pytest.approx(
            band.pow(2).sum().item() / 16)
        grid = torch.tensor([1.0, 0.5])
        steps = [Step(t=grid[0], delta=0.5), Step(t=grid[1], delta=0.5)]
        out, step, jumped = t.enter(coarse, steps[0], 0)
        assert not jumped and out is coarse
        out, step, jumped = t.enter(coarse, steps[1], 1)
        assert jumped and out.shape == (1, 1, 8, 8)
        t_eff = float(step.t)
        alpha = 2.0
        assert t_eff == pytest.approx(alpha * 0.5 / (1 + (alpha - 1) * 0.5))
        # The solver must travel from the aligned timestep to the same next rung.
        assert float(step.delta) == pytest.approx(t_eff - 0.0)

    def test_enter_is_deterministic_in_the_run_seed(self):
        a = self._transition()
        b = self._transition()
        x = torch.randn(1, 1, 4, 4)
        step = Step(t=torch.tensor(0.5), delta=torch.tensor(0.5))
        xa, sa, _ = a.enter(x, step, 1)
        xb, sb, _ = b.enter(x, step, 1)
        assert torch.equal(xa, xb) and float(sa.t) == float(sb.t)

    def test_overrides_shape_the_plan(self):
        t = c2s.C2STransition(self.SIGMAS, (8, 8),
                              c2s.C2SSupport(IMAGE, delta=0.01,
                                             min_spatial_scale=0.75, name="g"), 7)
        assert t.grids[0] == (6, 6)
        t = c2s.C2STransition(
            self.SIGMAS, (8, 8),
            c2s.C2SSupport(c2s.Spectrum(100.0, 2.0), delta=0.01, name="g"), 7,
            use_timestep_alignment=False)
        assert t.grids[0] == (4, 4)  # delta unchanged; new spectrum still coarse early
        x = torch.randn(1, 1, 4, 4)
        _, step, jumped = t.enter(x, Step(t=torch.tensor(0.5), delta=torch.tensor(0.5)), 1)
        assert jumped and float(step.t) == 0.5  # no_align: the sample stays at t

    def test_ideogram46_states_the_fitted_spectrum(self):
        from thenoise.models.ideogram46 import Ideogram46Model
        from thenoise.vae.flux2 import FLUX2_VAE_SPECTRUM
        support = object.__new__(Ideogram46Model).c2s_support()
        assert support.spectrum is FLUX2_VAE_SPECTRUM
        assert support.spatial_align == 2


class TestC2SView:
    """A token-frame model walks ``[B, N, C]``; a view bridges the grid."""

    SIGMAS = [1.0, 0.5, 0.25, 0.0]
    SUPPORT = c2s.C2SSupport(IMAGE, delta=0.01, name="view")

    @staticmethod
    def _view():
        def to_canvas(x, grid):
            assert x.dim() == 3 and x.shape[1] == grid[0] * grid[1]
            return x.permute(0, 2, 1).reshape(1, 2, *grid)

        def to_frame(canvas):
            return canvas.flatten(2).transpose(1, 2)

        return c2s.C2SView((8, 8), to_canvas, to_frame)

    def _transition(self, recorder):
        return c2s.C2STransition(self.SIGMAS, (8, 8), self.SUPPORT, 7,
                                 view=self._view(),
                                 on_grid=lambda grid, x: recorder.append(grid))

    def test_open_parks_tokens_on_the_coarse_grid(self):
        rec: list = []
        g = torch.Generator().manual_seed(0)
        tokens = torch.randn(1, 64, 2, generator=g)
        opened = self._transition(rec).open(tokens)
        assert opened.shape == (1, 16, 2)
        assert rec == [(4, 4)]
        canvas = self._view().to_canvas(tokens, (8, 8))
        got = self._view().to_canvas(opened, (4, 4))
        assert torch.equal(got, c2s.spectral_downsample(canvas, (4, 4)))

    def test_enter_expands_notifies_and_reframes(self):
        rec: list = []
        t = self._transition(rec)
        opened = t.open(torch.randn(1, 64, 2))
        step = Step(t=torch.tensor(0.5), delta=torch.tensor(0.5))
        out, _, jumped = t.enter(opened, step, 1)
        assert jumped and out.shape == (1, 64, 2)
        assert rec == [(4, 4), (8, 8)]
        out2, _, jumped2 = t.enter(out, step, 1)
        assert not jumped2 and out2 is out

    def test_viewless_models_keep_reading_the_shape(self):
        # The default path must not consult the view machinery at all.
        t = c2s.C2STransition(self.SIGMAS, (8, 8), self.SUPPORT, 7)
        x = torch.randn(1, 2, 8, 8)
        opened = t.open(x)
        assert opened.shape == (1, 2, 4, 4)


class TestWiredModels:
    """The wired models: stated spectra, offered names, jump rebuilds."""

    def test_stated_spectra_and_offer(self):
        from thenoise.models.fibo2 import Fibo2Model
        from thenoise.models.flux_klein import FluxKleinModel
        from thenoise.models.ideogram46 import Ideogram46Model
        from thenoise.models.moss_image import MossImageModel
        from thenoise.models.qwen_image21 import QwenImage21Model
        from thenoise.vae.flux2 import FLUX2_VAE_SPECTRUM
        # One encoder behind klein, fibo2, moss and ideogram46 — the small and
        # full decoder variants share it — so one fit and one object.
        for cls, name in {FluxKleinModel: "flux_klein", Fibo2Model: "fibo2",
                          MossImageModel: "moss_image",
                          Ideogram46Model: "ideogram46"}.items():
            support = object.__new__(cls).c2s_support()
            assert support.spectrum is FLUX2_VAE_SPECTRUM
            assert support.name == name
        # the 2.1 checkpoint's wan22 codec is a different one, fitted in its
        # own scaled frame, so it carries its own number
        support = object.__new__(QwenImage21Model).c2s_support()
        assert (support.spectrum.A_sp, support.spectrum.beta_sp) == (423.09, 2.359)

    def test_klein_view_roundtrips_and_rebuilds_the_rope_table(self):
        from types import SimpleNamespace
        from thenoise.models.flux_klein import FluxKleinModel
        model = object.__new__(FluxKleinModel)
        model.device = "cpu"
        model.dtype = torch.float32
        model.vae = SimpleNamespace(spatial_compression=16)
        stored = {}
        model.dit = SimpleNamespace(pe_embedder=SimpleNamespace(
            store=lambda name, ids, dtype=None: stored.__setitem__(name, ids)))
        cleared = []
        model._kv_caches = {"cond": SimpleNamespace(clear=lambda: cleared.append(True))}
        model._c2s_refs = []
        model._c2s_ref_method = "index"
        model._c2s_full_grid = (4, 8)
        view = model.c2s_view(SimpleNamespace(height=64, width=128))
        assert view.target == (4, 8)
        tokens = torch.randn(1, 32, 128)
        canvas = view.to_canvas(tokens, (4, 8))
        assert canvas.shape == (1, 128, 4, 8)
        assert torch.equal(view.to_frame(canvas), tokens)
        model.on_c2s_grid((2, 4), tokens)
        assert stored["img"].shape == (1, 8, 4)
        assert model._img_ids is stored["img"]
        assert cleared == [True]   # an edit run's cached K/V follows the grid

    def test_moss_rebuilds_branch_tables_on_jump(self):
        from types import SimpleNamespace
        from thenoise.models.moss_image import MossImageModel
        model = object.__new__(MossImageModel)
        model._txt, model._un_txt = "ctx", "neg"
        calls = []
        model._prepare_branch = lambda branch, ctx, h, w: (
            calls.append((branch, h, w)) or f"state-{branch}")
        cleared = []
        model.dit = SimpleNamespace(pe_embedder=SimpleNamespace(
            clear=lambda: cleared.append(True)))
        model.on_c2s_grid((6, 4), torch.empty(1, 1, 6, 4))
        assert cleared == [True]
        assert calls == [("cond", 6, 4), ("uncond", 6, 4)]
        assert model._txt_states == {"cond": "state-cond", "uncond": "state-uncond"}
        model._un_txt = None
        model.on_c2s_grid((6, 4), torch.empty(1, 1, 6, 4))
        assert model._txt_states == {"cond": "state-cond", "uncond": None}

    def test_qwen21_rebuilds_sequences_on_jump(self):
        from types import SimpleNamespace
        from thenoise.models.qwen_image21 import QwenImage21Model
        model = object.__new__(QwenImage21Model)
        model.dtype = torch.float32
        model._c2s_refs = None
        model._c2s_full_grid = (4, 6)
        model._c2s_cond = SimpleNamespace(cond="c", null="n",
                                          cond_slots=None, null_slots=None)
        cleared = []
        model._kv_caches = {"cond": SimpleNamespace(clear=lambda: cleared.append("cond"))}
        built = []

        def build_sequence(x, text, refs, slots, name, dtype):
            built.append((name, tuple(x.shape[-2:])))
            return f"seq:{name}"

        model.dit = SimpleNamespace(build_sequence=build_sequence)
        model.on_c2s_grid((4, 6), torch.empty(1, 1, 4, 6))
        assert built == [("seq", (4, 6)), ("seq_uncond", (4, 6))]
        assert model._seqs == {"cond": "seq:seq", "uncond": "seq:seq_uncond"}
        assert cleared == ["cond"]   # the old-grid K/V buffers are dropped

    def test_fibo2_rebuilds_tables_and_refills_on_jump(self):
        from types import SimpleNamespace
        from thenoise.models.fibo2 import Fibo2Model
        model = object.__new__(Fibo2Model)
        ctx, neg = "cond-ctx", "neg"
        model._c2s_contexts = {"cond": ctx, "uncond": neg}
        model._refs = model._c2s_refs = []
        model._c2s_full_grid = (6, 4)
        calls = []
        model._prepare_branch = lambda branch, c, h, w: (
            calls.append((branch, c, h, w)) or f"table-{branch}")
        pe_clears, kv_clears = [], []
        model.dit = SimpleNamespace(pe_embedder=SimpleNamespace(
            clear=lambda: pe_clears.append(True)))
        model._kv_caches = {"cond": SimpleNamespace(clear=lambda: kv_clears.append(True))}
        model.on_c2s_grid((6, 4), torch.empty(1, 16, 6, 4))
        assert calls == [("cond", ctx, 6, 4), ("uncond", neg, 6, 4)]
        assert model._branches == {"cond": (ctx, "table-cond"),
                                   "uncond": (neg, "table-uncond")}
        assert pe_clears == [True] and kv_clears == [True]

    def test_h3_image_states_its_own_fit_and_rebuilds_on_jump(self):
        from types import SimpleNamespace
        from thenoise.dit.h3.layout import PATCH_SIZE
        from thenoise.models.h3_image import H3ImageModel
        model = object.__new__(H3ImageModel)
        model.dtype = torch.float32
        support = model.c2s_support()
        assert (support.spectrum.A_sp, support.spectrum.beta_sp) == (127.16, 1.987)
        assert support.name == "h3_image"
        assert support.spatial_align == PATCH_SIZE[1]
        # Content-addressed references: edits must stay off the coarse ladder.
        assert support.coarse_with_refs is False
        built, cleared = [], []
        model.dit = SimpleNamespace(
            pe_embedder=SimpleNamespace(clear=lambda: cleared.append(True)),
            prepare_rope=lambda layout, dtype, name="cond": built.append((name, layout)))
        model._cond_len = 4
        model._null_len = 2
        model._c2s_refs = []
        model._c2s_full_grid = (16, 24)
        refills = []
        model.refill_kv_caches = lambda: refills.append(True)
        model.on_c2s_grid((16, 24), torch.zeros(1, 16, 16, 24))
        assert [name for name, _ in built] == ["cond", "uncond"]
        assert cleared == [True]
        assert refills == [True]                # cached ref keys re-anchor per move
        assert built[0][1].latents == (1, 16, 24)
        assert built[0][1].seq_len > 4          # text and target spans coexist
        # references ride the grid: at half height the reference plane halves
        ref = torch.randn(1, 16, 16, 24)
        model._c2s_refs = [ref]
        model.on_c2s_grid((8, 24), torch.zeros(1, 16, 8, 24))
        assert model._refs[0].shape == (1, 16, 8, 24)
        assert model._c2s_refs[0] is ref        # originals kept for the landing
        # an unaligned reference resamples clean and pads after: the zero band
        # is never in the spectrum that gets cropped
        model._c2s_refs = [torch.randn(1, 16, 15, 24)]
        model.on_c2s_grid((8, 24), torch.zeros(1, 16, 8, 24))
        assert model._refs[0].shape == (1, 16, 8, 24)

    def test_ming_image_view_and_rope_follow_the_grid(self):
        from types import SimpleNamespace
        from thenoise.models.ming_image import MingImageModel
        model = object.__new__(MingImageModel)
        model.dtype = torch.float32
        model.vae = SimpleNamespace(spatial_compression=8)
        rope = []
        model.dit = SimpleNamespace(
            patch_size=2,
            prepare_rope=lambda xs, cs, br, key=None, clear=True: rope.append(
                (key, tuple(xs[0].shape), clear)))
        support = model.c2s_support()
        assert (support.spectrum.A_sp, support.spectrum.beta_sp) == (142.63, 1.426)
        assert support.spatial_align == 2
        view = model.c2s_view(SimpleNamespace(height=64, width=128))
        assert view.target == (8, 16)
        walk = torch.randn(1, 16, 1, 8, 16)
        assert view.to_canvas(walk, (8, 16)).shape == (1, 16, 8, 16)
        assert view.to_frame(torch.randn(1, 16, 8, 16)).shape == (1, 16, 1, 8, 16)
        model._cond0 = torch.zeros(4, 8)
        model._branch = None
        model._null0 = torch.zeros(2, 8)
        model._null_branch = None
        model.on_c2s_grid((8, 16), walk)
        assert [key for key, _, _ in rope] == [None, "_neg"]
        assert rope[0][1] == (16, 1, 8, 16)
        assert rope[0][2] is True and rope[1][2] is False

    def test_fibo2_references_ride_the_coarse_grid(self):
        # Image and references share 0-based spatial axes: a coarse target
        # with full-extent references coordinate-matches the source's
        # top-left region, and the edit copies it.
        from types import SimpleNamespace
        from thenoise.dit.fibo2.models import gist_count
        from thenoise.models.fibo2 import Fibo2Model
        model = object.__new__(Fibo2Model)
        model.device = "cpu"
        model.dtype = torch.float32
        model.params = SimpleNamespace(max_gist_tokens=4)
        gist = gist_count(3, 4)
        stored = {}
        refills = []
        model.dit = SimpleNamespace(
            pe_embedder=SimpleNamespace(
                clear=lambda: None,
                store=lambda name, pos, dtype=None: stored.__setitem__(name, pos)),
            gist_tokens=lambda context: torch.zeros(2, 8),
            blocks=[])
        model.refill_kv_caches = lambda: refills.append(True)
        model._c2s_contexts = {"cond": torch.zeros(1, 3, 8)}
        ref = torch.randn(1, 4, 16, 16)
        model._c2s_refs = [ref]
        model._c2s_full_grid = (16, 16)
        # a coarse park: the reference resamples to the grid ratio, and the
        # table shrinks with it — gist 2 + 8*8 image + 8*8 ref tokens.
        model.on_c2s_grid((8, 8), torch.zeros(1, 4, 8, 8))
        assert model._refs[0].shape == (1, 4, 8, 8)
        assert model._refs[0] is not ref          # resampled, originals intact
        assert model._c2s_refs[0] is ref
        assert stored["cond"].shape[1] == gist + 64 + 64
        # landing: the originals again, byte-identical, as a run that never
        # left full resolution.
        model.on_c2s_grid((16, 16), torch.zeros(1, 4, 16, 16))
        assert model._refs[0] is ref
        assert stored["cond"].shape[1] == gist + 256 + 256

    def test_klein_references_repack_on_the_coarse_grid(self):
        from types import SimpleNamespace
        from thenoise.models.flux_klein import FluxKleinModel
        model = object.__new__(FluxKleinModel)
        model.device = "cpu"
        model.dtype = torch.float32
        stored = {}
        model.dit = SimpleNamespace(pe_embedder=SimpleNamespace(
            store=lambda name, ids, dtype=None: stored.__setitem__(name, ids)))
        refills = []
        model.refill_kv_caches = lambda: refills.append(True)
        model._c2s_refs = [torch.randn(1, 128, 16, 16)]
        model._c2s_ref_method = "index"
        model._c2s_full_grid = (16, 16)
        model.on_c2s_grid((16, 16), torch.zeros(1, 128, 16, 16))
        full = model._ref_token_count
        model.on_c2s_grid((8, 8), torch.zeros(1, 128, 8, 8))
        assert model._ref_token_count == full // 4
        assert stored["ref"].shape[1] == full // 4
        assert model._c2s_refs[0].shape == (1, 128, 16, 16)   # originals kept
        model.on_c2s_grid((16, 16), torch.zeros(1, 128, 16, 16))
        assert model._ref_token_count == full                 # landing restores
        assert refills == [True, True, True]

    def test_qwen21_references_ride_the_coarse_grid(self):
        from types import SimpleNamespace
        from thenoise.models.qwen_image21 import QwenImage21Model
        model = object.__new__(QwenImage21Model)
        model.dtype = torch.float32
        seen = []

        def build_sequence(x, text, refs, slots, name, dtype):
            seen.append((name, [tuple(r.shape[-2:]) for r in refs] if refs is not None
                         and len(refs) else None))
            return f"seq:{name}"

        model.dit = SimpleNamespace(build_sequence=build_sequence)
        refills = []
        model.refill_kv_caches = lambda: refills.append(True)
        model._c2s_cond = SimpleNamespace(cond="c", null=None,
                                          cond_slots=None, null_slots=None)
        ref = torch.randn(1, 16, 16, 16)
        model._c2s_refs = [ref]
        model._c2s_full_grid = (16, 16)
        model.on_c2s_grid((8, 8), torch.zeros(1, 16, 8, 8))
        assert seen[0] == ("seq", [(8, 8)])
        assert model._c2s_refs[0] is ref
        model.on_c2s_grid((16, 16), torch.zeros(1, 16, 16, 16))
        assert seen[1] == ("seq", [(16, 16)])   # landing hands back the original

    def test_ideogram_references_ride_the_coarse_grid(self):
        from types import SimpleNamespace
        from thenoise.models.ideogram46 import Ideogram46Model
        model = object.__new__(Ideogram46Model)
        model.dtype = torch.float32
        model.dit = SimpleNamespace(pe_embedder=SimpleNamespace(clear=lambda: None))
        seen = []
        model._branch = lambda ctx, grid, refs, name: (
            seen.append((name, [tuple(r.shape[-2:]) for r in refs])) or "seq")
        model._c2s_cond = SimpleNamespace(cond="c", null="n")
        ref = torch.randn(1, 4, 16, 16)
        model._c2s_refs = [ref]
        model._c2s_full_grid = (16, 16)
        model.on_c2s_grid((8, 8), torch.zeros(1, 4, 8, 8))
        assert seen == [("joint", [(8, 8)]), ("joint_uncond", [(8, 8)])]
        assert model._c2s_refs[0] is ref
        model.on_c2s_grid((16, 16), torch.zeros(1, 4, 16, 16))
        assert seen[-2:] == [("joint", [(16, 16)]), ("joint_uncond", [(16, 16)])]

    def test_anima_and_krea2_share_the_qwen_spectrum(self):
        # One codec, one fit, one number — the corpus is identical by design.
        # spatial_align comes from each DiT's patch, not a literal.
        from types import SimpleNamespace
        from thenoise.models.anima import AnimaModel
        from thenoise.models.krea2 import Krea2Model
        from thenoise.vae.qwen_image import QWEN_IMAGE_VAE_SPECTRUM
        anima = object.__new__(AnimaModel)
        anima.dit = SimpleNamespace(patch_spatial=2)
        krea = object.__new__(Krea2Model)
        krea.dit = SimpleNamespace(config=SimpleNamespace(patch=2))
        for model in (anima, krea):
            support = model.c2s_support()
            assert support.spectrum is QWEN_IMAGE_VAE_SPECTRUM
            assert support.spatial_align == 2

    def test_anima_view_drops_the_frame_axis_and_rebuilds_rope(self):
        from types import SimpleNamespace
        from thenoise.models.anima import AnimaModel
        model = object.__new__(AnimaModel)
        model.dtype = torch.float32
        model.vae = SimpleNamespace(spatial_compression=8)
        stored, cleared = {}, []
        model.dit = SimpleNamespace(
            patch_spatial=2,
            pos_embedder=SimpleNamespace(
                clear=lambda: cleared.append(True),
                store=lambda name, shape, device, dtype=None: stored.__setitem__(
                    name, tuple(shape))))
        view = model.c2s_view(SimpleNamespace(height=64, width=128))
        assert view.target == (8, 16)
        walk = torch.randn(1, 4, 1, 8, 16)
        canvas = view.to_canvas(walk, (8, 16))
        assert canvas.shape == (1, 4, 8, 16)          # the field the spectra run on
        assert view.to_frame(canvas).shape == (1, 4, 1, 8, 16)
        model.on_c2s_grid((8, 16), walk)
        assert cleared == [True] and stored["emb"] == (1, 4, 1, 8, 16)

    def test_krea2_view_roundtrips_and_rebuilds_pos_mask(self):
        from types import SimpleNamespace
        from thenoise.models.krea2 import Krea2Model
        model = object.__new__(Krea2Model)
        model.dtype = torch.float32
        model.vae = SimpleNamespace(spatial_compression=8)
        stored, cleared = {}, []
        model.dit = SimpleNamespace(
            config=SimpleNamespace(patch=2),
            posemb=SimpleNamespace(clear=lambda: cleared.append(True),
                                   store=lambda name, pos, dtype=None: stored.__setitem__(name, pos)))
        model._patch = 2
        model._txt = torch.zeros(1, 3, 8)
        model._txtmask = torch.ones(1, 3, dtype=torch.bool)
        model._untxt = model._untxtmask = None
        x = torch.randn(1, 6, 16)                     # 2x3 tokens, 4ch * 2 * 2
        view = model.c2s_view(SimpleNamespace(height=32, width=48))
        assert view.target == (4, 6)
        canvas = view.to_canvas(x, (4, 6))
        assert canvas.shape == (1, 4, 4, 6)
        assert torch.equal(view.to_frame(canvas), x)
        model.on_c2s_grid((4, 6), x)
        assert cleared == [True]
        assert stored["cond"].shape[1] == 6 + 3       # image tokens lead, text trails
        assert model._mask.shape[1] == 9              # mask widened with the image span

    def test_kv_cache_refills_after_a_grid_jump(self):
        # The mechanism the crash hinged on: capacity is pinned at fill, the
        # jump clears, and the refill re-allocates at the grown length.
        from thenoise.dit.kvcache import KVCache
        kv = KVCache("test", "prefix")
        bufs = kv.allocate(("block", 0), (1, 2, 20, 4), torch.float32,
                           torch.device("cpu"))
        bufs.write(torch.randn(1, 2, 20, 4), torch.randn(1, 2, 20, 4))
        kv.set_filled()
        with pytest.raises(RuntimeError):
            kv.get(("block", 0), 40)          # the coarse run's expansion: too big
        kv.clear()
        assert not kv.filled                  # next forward takes the fill mode
        grown = kv.allocate(("block", 0), (1, 2, 40, 4), torch.float32,
                            torch.device("cpu"))
        grown.write(torch.randn(1, 2, 40, 4), torch.randn(1, 2, 40, 4))
        assert kv.get(("block", 0), 40).capacity == 40


class TestGridRefs:
    """References riding the coarse grid (edits across the image models)."""

    @staticmethod
    def _natural(b, c, h, w, seed=7):
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(b, c, h, w, generator=gen)
        return torch.nn.functional.avg_pool2d(x, 3, stride=1, padding=1)

    def test_resampled_to_half_grid(self):
        refs = [self._natural(1, 4, 32, 32), self._natural(1, 4, 32, 16)]
        out = c2s.grid_refs(refs, (32, 32), (16, 16))
        assert [tuple(r.shape) for r in out] == [(1, 4, 16, 16), (1, 4, 16, 8)]

    def test_5d_reference_keeps_its_frame_axis(self):
        frames = [self._natural(1, 4, 64, 48, seed=s) for s in (1, 2)]
        src = torch.stack(frames, dim=2)   # (1, 4, 2, 64, 48)
        out = c2s.grid_refs([src], (64, 48), (32, 24))[0]
        assert out.shape == (1, 4, 2, 32, 24)
        assert not torch.equal(out[:, :, 0], out[:, :, 1])  # both frames moved

    def test_landing_returns_the_original_objects(self):
        refs = [self._natural(1, 4, 16, 16)]
        assert c2s.grid_refs(refs, (16, 16), (16, 16))[0] is refs[0]

    def test_none_passes_through(self):
        assert c2s.grid_refs(None, (16, 16), (8, 8)) is None
        assert c2s.grid_refs([], (16, 16), (8, 8)) == []

    def test_align_to_the_patch(self):
        # A trunk that patchifies references (h3) needs even ref dims.
        refs = [self._natural(1, 4, 48, 48)]
        for grid in [(21, 21), (22, 22), (43, 22)]:
            out = c2s.grid_refs(refs, (48, 48), grid, align=2)[0]
            assert out.shape[-2] % 2 == 0 and out.shape[-1] % 2 == 0
            assert out.shape[-2] >= 2 and out.shape[-1] >= 2

    def test_keeps_native_amplitude(self):
        # A native VAE encode is calibrated near unit statistics at any
        # resolution; a resampled reference must keep its per-channel
        # amplitude, or a confidence-weighted reader treats it as weak
        # conditioning and composes from the prompt instead.
        ref = self._natural(1, 6, 64, 48)
        out = c2s.grid_refs([ref], (64, 48), (32, 24))[0]
        base = ref.float().std(dim=(-2, -1))
        got = out.float().std(dim=(-2, -1))
        assert torch.allclose(got, base, rtol=0.02)

    def test_renormalization_keeps_content(self):
        ref = self._natural(2, 3, 48, 48)
        out = c2s.grid_refs([ref], (48, 48), (24, 24))[0]
        coarse = c2s.spectral_downsample(ref.float(), (24, 24))
        corr = torch.nn.functional.cosine_similarity(
            out.float().flatten(2), coarse.flatten(2), dim=-1)
        assert (corr > 0.999).all()

    def test_dtype_follows_the_reference(self):
        # Trunks feed their projection layers straight from the ref list; a
        # resample that silently promotes bf16 to fp32 crashes them.
        ref = self._natural(1, 3, 32, 32).to(torch.bfloat16)
        assert c2s.grid_refs([ref], (32, 32), (16, 16))[0].dtype == torch.bfloat16

    def test_resample_does_not_alias(self):
        # Content above the target grid's Nyquist must be discarded, not
        # folded into it: a box filter leaves it as spurious low-frequency
        # ghosts, while the coefficient-discarding DCT crop drops it outright.
        # The crop's mild ringing off hard edges (Gibbs) is accepted; aliased
        # copies are not.
        j = torch.arange(64, dtype=torch.float32) + 0.5  # DCT-II basis phase
        x = torch.cos(math.pi * 32 * j / 64).expand(1, 1, 64, 64)
        crop = c2s.spectral_downsample(x, (22, 22))
        pooled = torch.nn.functional.adaptive_avg_pool2d(x, (22, 22))
        assert x.std() > 0.3
        assert crop.std() < 0.01
        assert pooled.std() > 0.05  # the ghost the crop prevents


@cuda_only
class TestDevice:
    def test_expansion_bf16_roundtrip(self):
        g = torch.Generator(device="cuda").manual_seed(9)
        x = torch.randn(1, 3, 8, 8, device="cuda", dtype=torch.bfloat16)
        out, t_a = c2s.spectral_noise_expansion(x, (16, 16), 0.5, generator=g)
        assert out.dtype == torch.bfloat16 and out.shape == (1, 3, 16, 16)
        assert torch.isfinite(out).all()
        assert t_a == pytest.approx(math.sqrt(4) * 0.5 / (1 + (math.sqrt(4) - 1) * 0.5))
        spec = c2s._dct_nd(out.float(), (-2, -1))
        high = spec[:, :, 8:, 8:]
        assert high.pow(2).mean().item() == pytest.approx(t_a**2, rel=0.35)

    def test_downsample_dtype(self):
        x = torch.randn(1, 4, 16, 16, device="cuda", dtype=torch.bfloat16)
        assert c2s.spectral_downsample(x, (8, 8)).dtype == torch.bfloat16

    def test_na3d_accepts_emitted_windows(self):
        """The sparse schedule's window sizes must be kernel-legal on the grid."""
        import comfy_kitchen

        target = (2, 4, 4)  # (T, H, W) voxels
        sigmas = _sigmas(4)
        grids = c2s.coarse_grids(sigmas, target, WAN, 3e-4, min_temporal_scale=0.5,
                                 spatial_align=1, temporal_align=1)
        windows = c2s.sparse_windows(sigmas, grids, target, WAN, 0.30,
                                     min_temporal_scale=0.5)
        g = torch.Generator(device="cuda").manual_seed(4)
        q = torch.randn(1, 2, 4, 4, 2, 64, device="cuda", dtype=torch.bfloat16,
                        generator=g)
        for (wt, wh, ww) in windows[:3]:
            out = comfy_kitchen.na3d(q, q, q, kernel_size=[wt, wh, ww])
            assert out.shape == q.shape and torch.isfinite(out).all()


class TestViewWholePlans:
    """Whole-plan walks on the image models that bridge the walk to a canvas.

    ``enter`` hands ``to_canvas`` the grid the walk stands on, not the run's;
    h3_video once priced a coarse walk against the full-grid shape. The
    image-side bridges must not regress that way either.
    """

    def _bridge_models(self):
        from types import SimpleNamespace
        from thenoise.models.anima import AnimaModel
        from thenoise.models.krea2 import Krea2Model
        from thenoise.models.ming_image import MingImageModel

        anima = object.__new__(AnimaModel)
        anima.vae = SimpleNamespace(spatial_compression=8)
        anima.dit = SimpleNamespace(patch_spatial=2)
        krea2 = object.__new__(Krea2Model)
        krea2.vae = SimpleNamespace(spatial_compression=8)
        krea2.dit = SimpleNamespace(config=SimpleNamespace(patch=2))
        ming = object.__new__(MingImageModel)
        ming.vae = SimpleNamespace(spatial_compression=8)
        ming.dit = SimpleNamespace(patch_size=2)
        return [anima, krea2, ming]

    def test_every_plan_grid_reaches_the_frame(self):
        from types import SimpleNamespace
        for model in self._bridge_models():
            params = SimpleNamespace(height=128 * 8, width=128 * 8)
            view = model.c2s_view(params)
            support = model.c2s_support()
            sigmas = [1.0 - i / 10 for i in range(11)]
            transition = c2s.C2STransition(sigmas, view.target, support, seed=7,
                                           view=view)
            grids = transition.grids
            assert len(set(grids)) > 1, type(model).__name__
            tokens = view.target[0] * view.target[1]
            if type(model).__name__ == "Krea2Model":
                x = torch.randn(1, tokens // 4, 16 * 4)
            else:
                x = torch.randn(1, 16, 1, view.target[0], view.target[1])
            x = transition.open(x)
            for i, g in enumerate(grids):
                x, _, _ = transition.enter(
                    x, Step(t=torch.tensor(sigmas[i]),
                            delta=torch.tensor(sigmas[i] - sigmas[i + 1])), i)
                assert tuple(view.to_canvas(x, g).shape[-2:]) == g, (
                    type(model).__name__, g)
            assert tuple(view.to_canvas(x, grids[-1]).shape[-2:]) == view.target


class TestLandingDebt:
    TARGET = (44, 60)
    SUPPORT = c2s.C2SSupport(c2s.Spectrum(A_sp=123.43, beta_sp=1.969),
                             name="test")

    def _plan(self, sigmas, **kw):
        return c2s.C2STransition(sigmas, self.TARGET, self.SUPPORT, seed=1, **kw)

    def test_two_step_schedule_refuses_the_plan(self):
        # One full step after a landing under-resolves the injected noise
        # into a frozen overlay; two steps cannot afford a landing at all.
        plan = self._plan([1.0, 0.923, 0.0])
        assert all(g == self.TARGET for g in plan.grids)

    def test_three_step_schedule_lands_with_two_full_steps(self):
        plan = self._plan([1.0, 0.923, 0.8, 0.0])
        assert plan.grids[-2] == self.TARGET
        assert plan.grids[0] != self.TARGET   # the coarse step survives

    def test_longer_plans_are_untouched(self):
        # The rule only binds ladders that would land too late; every plan
        # that lands early -- all validated ones -- passes through unchanged.
        sigmas = [1.0 - i / 8 for i in range(9)]
        bare = c2s.coarse_grids(sigmas, self.TARGET, self.SUPPORT.spectrum,
                                self.SUPPORT.delta,
                                min_spatial_scale=self.SUPPORT.min_spatial_scale,
                                spatial_align=self.SUPPORT.spatial_align)
        assert self._plan(sigmas).grids == bare

    def test_truncated_span_answers_to_its_continuation(self):
        # A hand-off span lands at the boundary; the steps that repair the
        # injection belong to the receiving span and are all full-grid.
        sigmas = [1.0, 0.9375, 0.8333]
        plan = self._plan(sigmas, land_at_end=True)
        assert plan.grids[-1] == self.TARGET
        assert any(g != self.TARGET for g in plan.grids[:-1])

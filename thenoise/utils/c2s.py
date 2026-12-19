"""Coarse-to-Sparse (C2S) diffusion acceleration (arXiv:2612.10446).

Two trajectories driven by one power-law noise model ``P(omega) = A * |omega|^-beta``
of the clean latent's spectrum:

* **Coarse**: the latents denoise at a timestep-dependent fraction of their final
  grid — only frequencies the current noise level can still resolve are represent-
  able, so the rest of the grid is wasted compute (``Spectrum.cutoff``,
  ``coarse_grids``). Resolution never decreases across the walk.
* **Sparse**: attention windows sized ``G / omega_eta(t)`` (``resolved_frequency``,
  ``sparse_windows``) — dense while uncertain, local once confident. The schedule
  alone is what preserves quality; sparse without coarse buys little, and coarse
  carries nearly all of the wall clock.

Resolution transitions resample the latent in the orthonormal DCT-II domain
(mirror boundaries, zero pixel shift) and re-enter the sampler on the flow
marginal: ``spectral_downsample`` / ``spectral_noise_expansion`` return the
timestep the expanded sample actually sits on, which is not the one requested.

The fitted spectra are per-model and per-token-domain; the paper's and the
ComfyUI-C2S node's presets do not transfer between engines. Derive ours with
``fit_spectrum`` on real latents before trusting any schedule.

Latents use this engine's canonical layout: ``[B, C, H, W]`` images,
``[B, C, T, H, W]`` video. Grids are the trailing dims of those shapes.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch

from thenoise.samplers.base import Step

#: Node-author stage heuristics (not from the paper), kept so schedules agree
#: with the reference node; see tests/test_c2s.py against the vendored oracle.
FULL_SNAP_AREA = 0.92
MIN_GROWTH_AREA = 1.08

_T_EPS = 1e-6


@dataclass(frozen=True)
class Spectrum:
    """Power-law latent spectra, spatial and temporal (fit per model).

    ``A_tm = 0`` (or ``beta_tm = 0``) means "no usable temporal spectrum": the
    temporal cutoff is then infinite and the temporal axis stays locked full-res
    through every schedule below.
    """

    A_sp: float
    beta_sp: float
    A_tm: float = 0.0
    beta_tm: float = 0.0

    def _AB(self, temporal: bool) -> tuple[float, float]:
        return (self.A_tm, self.beta_tm) if temporal else (self.A_sp, self.beta_sp)

    def activation_time(self, omega: float, delta: float, *, temporal: bool = False) -> float:
        """Eq. (5): the timestep at which frequency ``omega`` becomes resolvable.

        ``delta`` is the tolerance on the added denoising error at activation.
        """
        A, beta = self._AB(temporal)
        if omega <= 0.0 or A <= 0.0 or beta <= 0.0:
            return 1.0
        delta = min(max(delta, 1e-8), 1.0 - 1e-8)
        p = A * omega**-beta
        denom = p * (1.0 + p - delta)
        if denom <= 0.0:
            return 0.0
        return 1.0 / (1.0 + math.sqrt(delta / denom))

    def cutoff(self, t: float, delta: float, *, temporal: bool = False) -> float:
        """Eq. (5)/(6) inverted: highest frequency resolvable at timestep ``t``.

        Closed form: with ``sigma_t = t/(1-t)``, the critical power solves
        ``p^2 + (1-delta)p - delta*sigma_t^2 = 0`` (positive root), and the cutoff
        is where the power law meets it. ``inf`` at ``t -> 0`` (everything is lost
        in noise), ``0`` at ``t -> 1``.
        """
        A, beta = self._AB(temporal)
        if A <= 0.0 or beta <= 0.0:
            return math.inf
        if t >= 1.0 - _T_EPS:
            return 0.0
        if t <= _T_EPS:
            return math.inf
        delta = min(max(delta, 1e-8), 1.0 - 1e-8)
        sigma_t = t / (1.0 - t)
        d = 1.0 - delta
        p_crit = 0.5 * (-d + math.sqrt(d * d + 4.0 * delta * sigma_t * sigma_t))
        if p_crit <= 0.0:
            return math.inf
        return (A / p_crit) ** (1.0 / beta)

    def resolved_frequency(self, t: float, eta: float, *, temporal: bool = False) -> float:
        """Eq. (10): frequency whose posterior uncertainty crosses ``eta`` at ``t``.

        Drives the sparse window, ``a(t) = G / omega_eta(t)``: below the crossing
        the posterior mean is trustworthy over that span, above it only local
        context is. ``0`` at ``t -> 1`` (window dense), ``inf`` at ``t -> 0``.
        """
        A, beta = self._AB(temporal)
        if A <= 0.0 or beta <= 0.0:
            return 0.0
        if t >= 1.0 - _T_EPS:
            return 0.0
        if t <= _T_EPS:
            return math.inf
        eta = min(max(eta, 1e-6), 1.0 - 1e-6)
        sigma_t = t / (1.0 - t)
        return ((A * eta) / (sigma_t * sigma_t * (1.0 - eta))) ** (1.0 / beta)


# ---------------------------------------------------------------- coarse grids


def _snap_dim(target: int, scale: float, align: int, minimum: int) -> int:
    raw = max(int(math.ceil(target * scale)), minimum)
    if align > 1:
        raw = int(math.ceil(raw / align) * align)
    return min(raw, target)


def coarse_grids(
    sigmas: Sequence[float],
    target: tuple[int, ...],
    spectrum: Spectrum,
    delta: float,
    *,
    min_spatial_scale: float = 0.5,
    min_temporal_scale: float = 1.0,
    spatial_align: int = 2,
    temporal_align: int = 1,
    scales: Optional[Sequence[float]] = None,
) -> list[tuple[int, ...]]:
    """Eq. (7): the latent grid ``(T?, H, W)`` to denoise at for every step.

    ``sigmas`` is the full descending schedule (``steps + 1`` entries, last one
    terminal); one grid is returned per actual step. Grids never shrink, never
    exceed ``target``, and are multiples of the aligns — ``2`` because a 2x2
    patchifier cannot carry an odd token grid.

    ``min_temporal_scale=1.0`` (the default, and right for every model here: H3
    keeps audio in a separate tensor and its temporal spectrum is near-white)
    locks the frame axis. A spectral ``A_tm``/``beta_tm`` of zero locks it too.

    ``scales`` switches from the continuous scale to the coarsest candidate the
    current cutoff still fits (feature-caching stages, Sec. C.6); 1.0 is always
    a candidate.
    """
    if len(target) not in (2, 3):
        raise ValueError(f"target must be (H, W) or (T, H, W), got {target}")
    temporal = len(target) == 3
    t_n, h_n, w_n = target if temporal else (1, *target)

    min_h = max(spatial_align, int(math.ceil(h_n * min_spatial_scale)))
    min_w = max(spatial_align, int(math.ceil(w_n * min_spatial_scale)))
    min_t = _snap_dim(t_n, min_temporal_scale, temporal_align, 1) if temporal else 1

    nyq_sp = min(h_n, w_n) / 2.0
    nyq_tm = t_n / 2.0

    grids: list[tuple[int, ...]] = []
    prev = (min_t, min_h, min_w)
    for idx, sigma in enumerate(sigmas[:-1]):
        t = float(sigma)
        s_sp = _scale_for(spectrum.cutoff(t, delta), nyq_sp,
                          min_spatial_scale, scales)
        cur_h = _snap_dim(h_n, s_sp, spatial_align, min_h)
        cur_w = _snap_dim(w_n, s_sp, spatial_align, min_w)
        if temporal:
            s_tm = _scale_for(spectrum.cutoff(t, delta, temporal=True), nyq_tm,
                              min_temporal_scale, scales)
            cur_t = _snap_dim(t_n, s_tm, temporal_align, min_t)
            cur_t = max(cur_t, prev[0]) if idx else cur_t
        else:
            cur_t = 1
        if idx:
            cur_h = max(cur_h, prev[1])
            cur_w = max(cur_w, prev[2])
        if (cur_h, cur_w) != (h_n, w_n) and cur_h * cur_w >= FULL_SNAP_AREA * h_n * w_n:
            cur_h, cur_w = h_n, w_n
        if idx and (cur_h, cur_w) not in ((h_n, w_n), (prev[1], prev[2])) \
                and cur_h * cur_w < MIN_GROWTH_AREA * prev[1] * prev[2]:
            cur_h, cur_w = prev[1], prev[2]
        prev = (cur_t, cur_h, cur_w)
        grids.append(prev if temporal else (cur_h, cur_w))
    return grids


def _scale_for(omega_max: float, nyquist: float, floor: float,
               scales: Optional[Sequence[float]]) -> float:
    if not math.isfinite(omega_max) or nyquist <= 0.0:
        return 1.0
    if scales is not None:
        for s in sorted(s for s in scales if s >= floor - 1e-6):
            if omega_max < s * nyquist:
                return s
        return 1.0
    return min(max(omega_max / nyquist, floor), 1.0)


# ------------------------------------------------------------- sparse windows


def sparse_windows(
    sigmas: Sequence[float],
    grids: Sequence[tuple[int, ...]],
    target: tuple[int, ...],
    spectrum: Spectrum,
    eta: float,
    *,
    min_spatial_scale: float = 0.5,
    min_temporal_scale: float = 1.0,
) -> list[tuple[int, ...]]:
    """Eq. (12): attention window ``(T?, H, W)`` per step, in grid units.

    A window equal to the grid means dense attention. The floors tie the minimum
    window to the coarse stage that could produce this grid (Sec. B.2); a
    temporal floor of 1.0 — or a locked spectral band — keeps temporal attention
    dense. Dense early, local late: absolute windows can grow with the grid, the
    kept fraction is what shrinks.
    """
    temporal = len(target) == 3
    t_n, h_n, w_n = target if temporal else (1, *target)
    min_h = max(1, int(math.ceil(h_n * min_spatial_scale)))
    min_w = max(1, int(math.ceil(w_n * min_spatial_scale)))
    min_t = 1 if t_n <= 1 else max(1, int(math.ceil(t_n * min_temporal_scale)))

    windows: list[tuple[int, ...]] = []
    for idx, sigma in enumerate(sigmas[:-1]):
        t = float(sigma)
        g_t, g_h, g_w = grids[idx] if temporal else (1, *grids[idx])
        if g_t <= 1:
            # A locked (or collapsed) frame axis rides the image rule; the plan's
            # own shape decides the tuple, as below.
            win_sp = _image_window(t, g_h, g_w, min_h, min_w, spectrum, eta)
            windows.append((1, win_sp, win_sp) if temporal else (win_sp, win_sp))
            continue
        g_sp = min(g_h, g_w)
        win_sp = _window_for(t, spectrum.resolved_frequency(t, eta), g_sp)
        win_sp = max(win_sp, min(min_h, min_w))
        win_t = _window_for(t, spectrum.resolved_frequency(t, eta, temporal=True),
                            g_t)
        win_t = max(win_t, min_t)
        win_sp = min(win_sp, max(g_h, g_w))
        win_t = min(win_t, g_t)
        windows.append((win_t, win_sp, win_sp))
    return windows


def _image_window(t: float, g_h: int, g_w: int, min_h: int, min_w: int,
                  spectrum: Spectrum, eta: float) -> int:
    """One image step's square window side, in grid units."""
    g_sp = min(g_h, g_w)
    win_sp = _window_for(t, spectrum.resolved_frequency(t, eta), g_sp)
    # The floor keeps the window's area over the smallest legal coarse grid
    # (node heuristic), so a step with no coarse plan beneath it still has an
    # honest floor to route at.
    win_sp = max(win_sp, int(math.ceil(min_h * min_w / max(1, g_sp))))
    return min(win_sp, max(g_h, g_w))


def spatial_window(t: float, grid: tuple[int, int], spectrum: Spectrum, eta: float,
                   *, min_spatial_scale: float = 0.5) -> int:
    """Eq. (12) for one image step at ``grid``: the square window's side, in grid
    units. A window equal to the grid means dense attention. The floor ties the
    smallest window to the smallest coarse grid the phase could have produced
    this one, which is what makes a step routed without any coarse plan
    beneath it still an honest measurement.
    """
    h_n, w_n = grid
    min_h = max(1, int(math.ceil(h_n * min_spatial_scale)))
    min_w = max(1, int(math.ceil(w_n * min_spatial_scale)))
    return _image_window(float(t), h_n, w_n, min_h, min_w, spectrum, eta)


def _window_for(t: float, omega_eta: float, g: int) -> int:
    if omega_eta <= 1e-6:
        return g
    if not math.isfinite(omega_eta):
        return 1
    return int(math.ceil(g / omega_eta))


# -------------------------------------------------------------- DCT machinery

# Orthonormal DCT-II basis C[n, n]: forward is x @ C, inverse is spec @ C.T.
# Real, symmetric boundary conditions, and it maps i.i.d. unit-variance noise
# to itself — which is what keeps the noise expansion exact at any non-dyadic
# resolution ratio (an FFT zero-pad would shift by half a pixel and wrap).
_DCT_CACHE: "OrderedDict[tuple[int, str], torch.Tensor]" = OrderedDict()
_DCT_CACHE_MAX = 64


def _dct_matrix(n: int, device: torch.device) -> torch.Tensor:
    key = (n, str(device))
    mat = _DCT_CACHE.get(key)
    if mat is None:
        i = torch.arange(n, dtype=torch.float64, device=device)
        w = torch.full((n,), math.sqrt(2.0 / n), dtype=torch.float64, device=device)
        w[0] = math.sqrt(1.0 / n)
        mat = (torch.cos(math.pi * (i[:, None] + 0.5) * i[None, :] / n)
               * w[None, :]).to(torch.float32)
        _DCT_CACHE[key] = mat
        while len(_DCT_CACHE) > _DCT_CACHE_MAX:
            _DCT_CACHE.popitem(last=False)
    return mat


def _dct_nd(x: torch.Tensor, dims: Sequence[int], *, inverse: bool = False) -> torch.Tensor:
    for d in dims:
        if x.shape[d] <= 1:
            continue
        c = _dct_matrix(x.shape[d], x.device)
        xm = x.movedim(d, -1)
        x = (xm @ c if not inverse else xm @ c.transpose(0, 1)).movedim(-1, d)
    return x


def _crop(spec: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    return spec.narrow(dim, 0, size)


def _pad(spec: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    if size == spec.shape[dim]:
        return spec
    d = _positive(dim, spec.ndim)
    zeros = torch.zeros((*spec.shape[:d], size - spec.shape[d], *spec.shape[d + 1:]),
                        dtype=spec.dtype, device=spec.device)
    return torch.cat([spec, zeros], dim=dim)


def _latent_dims(x: torch.Tensor) -> tuple[int, ...]:
    if x.ndim == 5:
        return (-3, -2, -1)
    if x.ndim == 4:
        return (-2, -1)
    raise ValueError(f"expected a 4D or 5D latent, got {x.ndim}D")


def _changed(x: torch.Tensor, target: tuple[int, ...]) -> list[tuple[int, int]]:
    dims = _latent_dims(x)
    return [(d, tgt) for d, tgt in zip(dims, target) if x.shape[d] != tgt]


def _keep_amplitude(src: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Affinely rescale a resample so its per-slice mean and std match the source's.

    A DCT crop/pad preserves coefficients: clean content rides the area
    ratio while noise variance stays put, whereas a native VAE encode is
    ~unit-statistics at any resolution. Renormalize per trailing slice (each
    leading channel/frame axis keeps its own); match the mean too, or a
    constant slice — a solid backdrop — is zeroed by a bare std ratio.
    """
    s = src.float()
    o = out.float()
    dims = (-2, -1)
    ratio = s.std(dim=dims, keepdim=True) / o.std(dim=dims, keepdim=True).clamp_min(1e-6)
    ratio = ratio.nan_to_num(1.0)
    return ((o - o.mean(dim=dims, keepdim=True)) * ratio
            + s.mean(dim=dims, keepdim=True)).to(src.dtype)


def spectral_downsample(x: torch.Tensor, target: tuple[int, ...]) -> torch.Tensor:
    """Crop the DCT spectrum: keep the low band that survives the shrink.

    ``target`` addresses the trailing latent dims (``(T, H, W)`` for 5D, ``(H, W)``
    for 4D) and must not exceed the current size anywhere. Unchanged dims are
    never transformed, so a locked axis has zero cross-frame leakage.

    The crop shifts per-token variance on natural signals (~1.25x at half
    scale), which suits the noise-carrying stream — it is re-noised every
    step anyway. Clean conditioning must keep native amplitude; see
    :func:`grid_refs`.
    """
    changed = _changed(x, target)
    if not changed:
        return x
    if any(tgt > x.shape[d] for d, tgt in changed):
        raise ValueError(f"target {target} exceeds the current grid {tuple(x.shape)}")
    dims = [d for d, _ in changed]
    spec = _dct_nd(x.float(), dims)
    for d, tgt in changed:
        spec = _crop(spec, d, tgt)
    out = _dct_nd(spec, dims, inverse=True)
    return out.to(x.dtype)


def grid_refs(refs: Sequence[torch.Tensor], full_grid: Sequence[int],
              grid: Sequence[int], *, align: int = 1) -> list:
    """Conditioning references resampled to the scale of ``grid``.

    Coordinate-bound reference streams share the target's spatial axes from 0
    and training always saw them over one extent: a target walking half the
    coordinates with full-extent references coordinate-matches every token to
    a corner of the source. Resampling therefore always derives from the
    originals, so the landing step hands back the untouched latents and reads
    as a run that never left full resolution. ``align`` keeps reference dims
    divisible by the patch a trunk patchifies them by. A run without
    references (``None``) passes through as one; a five-dimensional reference
    resamples spatially with its frame axis locked.

    The resample is the DCT crop — a sharp, coefficient-discarding cutoff
    that cannot alias — renormalized to native amplitude via
    :func:`_keep_amplitude`. A box filter was rejected: it leaves
    above-Nyquist content folded into the coarse grid as low-frequency
    ghosts, which content-addressed readers paint verbatim; the crop's mild
    Gibbs ringing is the lesser evil for conditioning latents.

    Only coordinate-bound models belong here: see
    :attr:`C2SSupport.coarse_with_refs` for the others.
    """
    if not refs:
        return refs
    if tuple(grid) == tuple(full_grid):
        return list(refs)
    h0, w0 = full_grid
    h, w = grid

    def scaled(orig: int, axis_new: int, axis_full: int) -> int:
        v = orig * axis_new / axis_full
        if align > 1 and orig % align == 0:
            return max(align, round(v / align) * align)
        return max(1, round(v))

    out = []
    for r in refs:
        target = (scaled(r.shape[-2], h, h0), scaled(r.shape[-1], w, w0))
        if r.dim() == 5:
            target = (r.shape[2],) + target   # frame axis locked; the crop
            # sees only the trailing two
        out.append(_keep_amplitude(
            r, spectral_downsample(r, target)))
    return out


def spectral_upsample(x: torch.Tensor, target: tuple[int, ...]) -> torch.Tensor:
    """Zero-pad of the DCT spectrum at native amplitude (previews, keyframes).

    Not for the noisy stream — that needs :func:`spectral_noise_expansion` so the
    added band is noise, not a hole.
    """
    changed = _changed(x, target)
    if not changed:
        return x
    if any(tgt < x.shape[d] for d, tgt in changed):
        raise ValueError(f"target {target} is below the current grid {tuple(x.shape)}")
    dims = [d for d, _ in changed]
    spec = _dct_nd(x.float(), dims)
    for d, tgt in changed:
        spec = _pad(spec, d, tgt)
    return _keep_amplitude(x, _dct_nd(spec, dims, inverse=True))


def spectral_noise_expansion(
    x: torch.Tensor,
    target: tuple[int, ...],
    t: float,
    *,
    generator: Optional[torch.Generator] = None,
    align_timestep: bool = True,
) -> tuple[torch.Tensor, float]:
    """Grow the grid and fill the new band with noise, landing on the flow marginal.

    Returns the expanded latent and the timestep it actually sits on: growing the
    sample space by ``alpha = sqrt(n_new/n_old)`` raises the signal side of
    ``x_t = (1-t) x0 + t eps`` unless the timestep moves to
    ``t_aligned = alpha*t / (1 + (alpha-1)*t)``, so callers must hand ``t_aligned``
    to the solver (and reset its history). With ``align_timestep=False`` the
    spectrum is amplitude-preserving (low band ``* alpha``, new noise at ``t``),
    inflated against the marginal — an ablation knob, not a deployment mode.

    The kept band scales by ``1/(t + (1-t)/alpha)`` so it equals
    ``(1-t_aligned) * alpha`` — exactly the upsampled clean signal's coefficient —
    and the new high band is pure new noise at ``t_aligned``; the input's own
    low-band noise rides along untouched. Deterministic under a seeded generator.
    """
    changed = _changed(x, target)
    if not changed:
        return x, min(max(float(t), _T_EPS), 1.0 - _T_EPS)
    if any(tgt < x.shape[d] for d, tgt in changed):
        raise ValueError(f"target {target} is below the current grid {tuple(x.shape)}")
    dims = [d for d, _ in changed]
    old_shape, new_shape = tuple(x.shape), list(x.shape)
    for d, tgt in changed:
        new_shape[d] = tgt
    new_shape = tuple(new_shape)

    n_old = math.prod(x.shape[d] for d in dims)
    n_new = math.prod(tgt for _, tgt in changed)
    alpha = math.sqrt(n_new / max(1, n_old))

    t = min(max(float(t), _T_EPS), 1.0 - _T_EPS)
    t_aligned = alpha * t / (1.0 + (alpha - 1.0) * t)
    spec_low = _dct_nd(x.float(), dims)
    for d, tgt in changed:
        spec_low = _pad(spec_low, d, tgt)

    rand = torch.randn(new_shape, dtype=torch.float32, device=x.device,
                       generator=generator)
    kept = _low_band_mask(new_shape, old_shape, dims, x.device)
    spec_noise = _dct_nd(rand, dims).masked_fill(kept, 0.0)
    if align_timestep:
        spec = spec_low / (t + (1.0 - t) / alpha) + t_aligned * spec_noise
    else:
        spec = spec_low * alpha + t * spec_noise
    return _dct_nd(spec, dims, inverse=True).to(x.dtype), \
        (t_aligned if align_timestep else t)


def _low_band_mask(new_shape: tuple[int, ...], old_shape: tuple[int, ...],
                   dims: Sequence[int], device: torch.device) -> torch.Tensor:
    keep = [torch.arange(s, device=device) < old_shape[d]
            for d, s in zip(dims, (new_shape[d] for d in dims))]
    mesh = torch.meshgrid(*keep, indexing="ij")
    view = [1] * len(new_shape)
    for axis, d in enumerate(dims):
        view[_positive(d, len(new_shape))] = new_shape[d]
    mask = mesh[0]
    for m in mesh[1:]:
        mask = mask & m
    return mask.view(view)


def _positive(d: int, ndim: int) -> int:
    return d if d >= 0 else ndim + d


def renoise_locked_stream(x: torch.Tensor, t_old: float, t_new: float, *,
                          generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Re-noise an unexpanded stream onto the flow marginal at ``t_new > t_old``.

    For streams that stay at their own grid while the shared schedule advances —
    H3's audio riding the video sigmas across a timestep-aligned transition. The
    correction ``x_new = r*x + sqrt(t_new^2 - (r*t_old)^2) * eps`` with
    ``r = (1-t_new)/(1-t_old)`` is the exact inverse of "this sample still carries
    ``(1-t_old)`` of signal": signal and noise coefficients land on the marginal
    exactly, which rescaling alone cannot do.
    """
    t_old = min(max(float(t_old), _T_EPS), 1.0 - _T_EPS)
    t_new = min(max(float(t_new), _T_EPS), 1.0 - _T_EPS)
    if t_new <= t_old + 1e-6:
        return x
    r = (1.0 - t_new) / (1.0 - t_old)
    std = math.sqrt(max(0.0, t_new * t_new - (r * t_old) ** 2))
    out = r * x.float()
    if std > 0.0:
        out = out + std * torch.randn(x.shape, dtype=torch.float32, device=x.device,
                                      generator=generator)
    return out.to(x.dtype)


# ------------------------------------------------------------------ spectrum fit


def fit_spectrum(latents: torch.Tensor) -> Spectrum:
    """Sec. B.1: least-squares power-law fit of the spectrum, on clean latents.

    Batched ``[B, C, (T,) H, W]`` of *clean* (decoded-from-scratch) latents; radial
    frequency bins up to Nyquist, log-log regression. Returns ``A_tm = beta_tm = 0``
    for images or <4-frame inputs — i.e. a temporal lock. Fit per model on this
    engine's VAE latents; spectra do not transfer between token domains.
    """
    x = latents.detach().float()
    if x.ndim not in (4, 5):
        raise ValueError(f"expected 4D or 5D latents, got {x.shape}")
    video = x.ndim == 5
    x = x - x.mean(dim=(-3, -2, -1) if video else (-2, -1), keepdim=True)
    b, c, t_n, h_n, w_n = x.shape if video else (*x.shape[:2], 1, *x.shape[2:])

    fft2 = torch.fft.fft2(x.reshape(b * t_n, c, h_n, w_n), norm="ortho")
    power2 = (fft2.real**2 + fft2.imag**2).mean(dim=(0, 1))
    fy = torch.fft.fftfreq(h_n, d=1.0 / h_n, device=x.device)
    fx = torch.fft.fftfreq(w_n, d=1.0 / w_n, device=x.device)
    radial = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    a_sp, beta_sp = _fit(_radial_samples(radial, power2, min(h_n, w_n) // 2))

    a_tm = beta_tm = 0.0
    if video and t_n >= 4:
        fft1 = torch.fft.fft(x, dim=2, norm="ortho")
        power1 = (fft1.real**2 + fft1.imag**2).mean(dim=(0, 1, 3, 4))
        ft = torch.fft.fftfreq(t_n, d=1.0 / t_n, device=x.device).abs()
        a_tm, beta_tm = _fit(_radial_samples(ft.reshape(-1, 1), power1.reshape(-1, 1),
                                             t_n // 2))
    return Spectrum(a_sp, beta_sp, a_tm, beta_tm)


def _radial_samples(radial: torch.Tensor, power: torch.Tensor, nyquist: int) -> list[tuple[float, float]]:
    samples = []
    for r in range(1, max(2, nyquist + 1)):
        band = (radial >= r - 0.5) & (radial < r + 0.5)
        if band.any():
            val = power[band].mean().item()
            if val > 1e-12:
                samples.append((float(r), val))
    return samples


def _fit(samples: list[tuple[float, float]]) -> tuple[float, float]:
    if len(samples) < 2:
        return 100.0, 1.5
    lx = torch.tensor([math.log(f) for f, _ in samples], dtype=torch.float64)
    ly = torch.tensor([math.log(p) for _, p in samples], dtype=torch.float64)
    denom = ((lx - lx.mean()) ** 2).sum().item()
    if denom <= 1e-12:
        return math.exp(ly.mean().item()), 1.5
    slope = (((lx - lx.mean()) * (ly - ly.mean())).sum().item()) / denom
    return max(1e-3, math.exp(ly.mean().item() - slope * lx.mean().item())), \
        max(0.01, -slope)


# ------------------------------------------------------- the coarse run glue


@dataclass(frozen=True)
class C2SSupport:
    """What a model states about its own coarse schedule, fitted on its latents.

    A spectrum fitted for another engine's VAE or token domain is not a
    measurement of this one; a model that reports one without a refit says so
    where the preset lives.

    ``coarse_with_refs`` is False for models whose references are
    content-addressed rather than coordinate-bound — their own sizing rule
    decouples reference extent from the canvas, so training never paired a
    small canvas with a proportionally small reference and no resampled
    coarse-phase reference is in-distribution. Those models run edits dense;
    text-to-image keeps the coarse phase.
    """

    spectrum: Spectrum
    delta: float = 0.0003
    min_spatial_scale: float = 0.5
    spatial_align: int = 2
    name: str = ""
    coarse_with_refs: bool = True


@dataclass(frozen=True)
class C2SView:
    """The bridge for models whose walk tensor is not the resampled field.

    Token-packed frames (``[B, N, C]``) hide their grid, so the transition
    cannot slice spectra out of the tensor the way it does for a ``[B, C, H, W]`
    latent. ``to_canvas`` lifts a frame tensor at ``grid`` to the
    ``[B, C, *grid]`` field the spectral ops run on, and ``to_frame`` gives it
    back to the walk. With no view the walk tensor already *is* that field.
    ``target`` is the full grid of the canvas: the one the plan ends at and
    decode expects.

    Rebuilding anything the model derived from the grid is not this bridge's
    job: the transition calls the model's ``on_grid`` callback whenever the
    plan moves, view or none, so the notification does not depend on having a
    canvas to cross.
    """

    target: tuple[int, ...]
    to_canvas: Callable[[torch.Tensor, tuple[int, ...]], torch.Tensor]
    to_frame: Callable[[torch.Tensor], torch.Tensor]


class C2STransition:
    """The coarse plan of one denoising pass.

    ``open`` parks the initial latent on step 0's grid (downsampling the noise
    rather than regenerating it, so the seeded run stays the seeded run); the
    sampler calls ``enter`` before every step, and on a grid change ``enter``
    performs the noise expansion and hands back the step the solver must
    actually take: from ``t_aligned``, whose delta to the next rung is wider
    than the schedule's. ``jumped`` says when to flush any solver history —
    a previous denoise lives on the old grid.

    ``on_grid(grid, x)``, when given, is called on every grid move — ``open``
    and ``enter`` alike — with the plan's new grid and the walk tensor
    resampled onto it, before the step that consumes them. A model that
    stashed anything (rope tables, token ids, K/V buffers) built for the old
    grid rebuilds it there; the callback fires whether or not there is a view.

    Expansion noise is drawn per transition from the run seed, so a coarse run
    reproduces like a dense one.
    """

    def __init__(self, sigmas: Sequence[float], target: tuple[int, ...],
                 support: C2SSupport, seed: int, *,
                 use_timestep_alignment: bool = True,
                 view: Optional[C2SView] = None,
                 on_grid: Optional[Callable[[tuple[int, ...], torch.Tensor],
                                            None]] = None,
                 land_at_end: bool = False):
        self.grids = coarse_grids(sigmas, target, support.spectrum, support.delta,
                                  min_spatial_scale=support.min_spatial_scale,
                                  spatial_align=support.spatial_align)
        if land_at_end and self.grids:
            # A plan built on a truncated ladder has no sigma->0 step to pull
            # it home: force the landing so the walk is back on its canvas
            # when the ladder does end (an expert hand-off, a split schedule).
            self.grids[-1] = tuple(target)
        elif self.grids:
            # A landing needs two full-grid steps to resolve the noise it
            # injects; fewer leave it frozen as an overlay on the output.
            for i in range(max(0, len(self.grids) - 2), len(self.grids)):
                self.grids[i] = tuple(target)
        self.seed = seed
        self.use_timestep_alignment = use_timestep_alignment
        self.view = view
        self.on_grid = on_grid
        self._current = tuple(target)

    def _moved(self, target: tuple[int, ...], x: torch.Tensor) -> None:
        self._current = target
        if self.on_grid is not None:
            self.on_grid(target, x)

    def open(self, x: torch.Tensor) -> torch.Tensor:
        target = self.grids[0]
        if self.view is None:
            if tuple(x.shape[-len(target):]) == target:
                return x
            x = spectral_downsample(x, target)
        else:
            if self._current == target:
                return x
            x = self.view.to_frame(
                spectral_downsample(self.view.to_canvas(x, self._current), target))
        self._moved(target, x)
        return x

    def enter(self, x: torch.Tensor, step: Step,
              i: int) -> tuple[torch.Tensor, Step, bool]:
        target = self.grids[i]
        if self.view is None:
            jumped = tuple(x.shape[-len(target):]) != target
        else:
            jumped = self._current != target
        if jumped:
            gen = torch.Generator(device=x.device)
            gen.manual_seed((self.seed + i * 10007 + 17) & 0x7FFF_FFFF_FFFF_FFFF)
            t = float(step.t)
            field = x if self.view is None else self.view.to_canvas(x, self._current)
            x_new, t_eff = spectral_noise_expansion(
                field, target, t, generator=gen,
                align_timestep=self.use_timestep_alignment)
            dtype = getattr(step.t, "dtype", torch.float32)
            device = getattr(step.t, "device", torch.device("cpu"))
            step = Step(t=torch.as_tensor(t_eff, dtype=dtype, device=device),
                        delta=torch.as_tensor(t_eff - (t - float(step.delta)),
                                              dtype=dtype, device=device))
            x = x_new if self.view is None else self.view.to_frame(x_new)
            self._moved(target, x)
        return x, step, jumped


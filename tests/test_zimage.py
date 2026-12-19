"""Z-Image adapter tests (no real weights / no GPU needed).

The static step schedule, the single-file text-encoder validation, tokenizer-directory
discovery and the Flux latent-format wiring. Model defaults, detection, the schedule
contract and the upscale-format registration are covered catalog-wide in
``test_catalog.py`` / ``test_detect.py`` / ``test_schedules.py``.
"""
from __future__ import annotations

import pytest
import torch

from thenoise.dit.zimage.sampling import get_sigmas
from thenoise.dit.zimage.utils import load_zimage_text_encoder
from thenoise.utils.text_encoder import find_tokenizer_dir


def test_zimage_sigmas_are_a_static_shifted_grid_with_trailing_zero():
    """Static ``shift=3`` over ``linspace(1, 1/N, N)`` (no resolution dependence):
    ``sigma = 3*s / (1 + 2*s)``, evaluated here for s = 1 ... 1/8.
    """
    sigmas = get_sigmas(8, torch.device("cpu"))

    assert sigmas.tolist() == pytest.approx(
        [1.0, 0.9545455, 0.9, 0.8333333, 0.75, 0.6428571, 0.5, 0.3, 0.0], rel=1e-6
    )


def test_text_encoder_rejects_non_safetensors(tmp_path):
    (tmp_path / "text_encoder").mkdir()
    with pytest.raises(ValueError, match=".safetensors"):
        load_zimage_text_encoder(str(tmp_path / "text_encoder"), device="cpu", dtype=torch.bfloat16)


def test_find_tokenizer_dir(tmp_path):
    # Downloader layout: <out>/tokenizer/ + <out>/split_files/text_encoders/file.safetensors
    out = tmp_path / "models"
    (out / "tokenizer").mkdir(parents=True)
    te = out / "split_files" / "text_encoders" / "qwen_3_4b.safetensors"
    assert find_tokenizer_dir(str(te)) == str(out / "tokenizer")

    # Same layout without the tokenizer directory -> None (the caller fetches).
    (out / "tokenizer").rmdir()
    assert find_tokenizer_dir(str(te)) is None


def test_zimage_upscale_format_is_flux():
    """Z-Image uses the Flux VAE, so the affine latent format must carry that VAE's
    own shift/scale constants.
    """
    from thenoise.upscale import make_flux
    from thenoise.vae import AutoencoderKLFlux

    adaptor = make_flux()
    assert adaptor.scale == AutoencoderKLFlux.scaling_factor
    assert adaptor.shift == AutoencoderKLFlux.shift_factor


# --------------------------------------------------------------- coarse phase


def _bare_model():
    from types import SimpleNamespace

    from thenoise.models.zimage import ZImageModel

    model = object.__new__(ZImageModel)
    model.dit = SimpleNamespace(patch_size=2)
    model.vae = SimpleNamespace(spatial_compression=8)
    return model


def test_zimage_declares_its_fitted_coarse_spectrum():
    from thenoise.vae.flux import FLUX_VAE_SPECTRUM

    support = _bare_model().c2s_support()
    assert support.spectrum is FLUX_VAE_SPECTRUM
    assert support.name == "zimage"
    assert support.spatial_align == 2
    assert support.spectrum.A_tm == 0.0  # the single frame stays locked


def test_zimage_view_bridges_the_singleton_frame_axis():
    from types import SimpleNamespace

    canvas = torch.randn(1, 16, 34, 50)
    view = _bare_model().c2s_view(SimpleNamespace(height=272, width=400))
    assert view.target == (34, 50)
    assert torch.equal(view.to_canvas(canvas.unsqueeze(2), (34, 50)), canvas)
    assert torch.equal(view.to_frame(canvas), canvas.unsqueeze(2))


def test_zimage_coarse_plan_closes_by_the_ladder_end():
    """At the trained 1 MP point the fitted law opens a real coarse phase and
    lands full-res with room to resolve — properties of the plan, not its
    exact rungs."""
    from thenoise.dit.zimage.sampling import SHIFT
    from thenoise.utils import c2s

    support = _bare_model().c2s_support()
    sigmas = get_sigmas(8, torch.device("cpu"), SHIFT)
    grids = c2s.coarse_grids(sigmas, (128, 128), support.spectrum, support.delta,
                             min_spatial_scale=support.min_spatial_scale,
                             spatial_align=support.spatial_align)
    assert len(grids) == 8
    assert any(g != (128, 128) for g in grids)
    assert grids[-1] == grids[-2] == (128, 128)
    assert all(h % 2 == 0 and w % 2 == 0 for h, w in grids)
    assert all(a[0] <= b[0] and a[1] <= b[1] for a, b in zip(grids, grids[1:]))


def test_zimage_rebuilds_rope_when_the_grid_moves():
    from types import SimpleNamespace

    from thenoise.models.zimage import ZImageModel

    model = object.__new__(ZImageModel)
    calls = []
    model.dit = SimpleNamespace(
        prepare_rope=lambda x, cap_feats, key="", clear=True:
        calls.append((key, clear, tuple(x[0].shape))))
    model._c2s_cond = SimpleNamespace(cond=torch.zeros(1, 4, 2560),
                                      null=torch.zeros(1, 4, 2560))
    model.on_c2s_grid((64, 64), torch.zeros(1, 16, 1, 64, 64))
    assert calls == [("", False, (16, 1, 64, 64)),
                     ("_neg", False, (16, 1, 64, 64))]

    calls.clear()
    model._c2s_cond = SimpleNamespace(cond=torch.zeros(1, 4, 2560), null=None)
    model.on_c2s_grid((64, 64), torch.zeros(1, 16, 1, 64, 64))
    assert calls == [("", False, (16, 1, 64, 64))]


def test_zimage_offers_the_coarse_phase():
    """The phase must reach the offer list or the engine refuses to run it;
    asserted on the offer list alone so a promotion to the defaults keeps
    holding."""
    from thenoise.models.zimage import ZImageModel
    from thenoise.utils.optimizations import COARSE_PHASE

    assert COARSE_PHASE in object.__new__(ZImageModel).optimizations_offered()

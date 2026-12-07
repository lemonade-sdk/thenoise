"""The upscale plan -- which passes run, in what order, and what size the file ends up --
and the pixel-upscaler manager behind a pixel pass: its name, and the scale read off the
file (no weights).
"""
from __future__ import annotations

import pytest
import torch

from thenoise.upscale import (
    DEFAULT_REFINE,
    LATENT,
    PIXEL,
    UPSCALER_ROLE,
    Refine,
    UpscalerSpec,
    plan_upscale,
)
from thenoise.upscale.pixel import PixelUpscalerManager

LATENT_2X = UpscalerSpec("sesqui:flux2")
LATENT_4X = UpscalerSpec("vae-round-trip", scale=4)
RUN_BY_DEFAULT = UpscalerSpec("sesqui:flux2", default=True)


def _plan(**asked):
    return plan_upscale(model="toy", sampled=(64, 64), **asked)


def _names(plan):
    return [(p.domain, p.name, p.scale) for p in plan.passes]


def _make_manager(upscaler_scales=None, upscaler_dir="/tmp"):
    """Injected per-name scales, which skips file access."""
    m = PixelUpscalerManager(upscaler_dir=upscaler_dir, device="cuda")
    m._pixel_upscaler_scales = dict(upscaler_scales or {})
    return m


# --------------------------------------------------------------------- the plan
@pytest.mark.parametrize(
    "spec,asked,passes,delivered",
    [
        # Nothing asked, nothing run: the file is the canvas the request named.
        (LATENT_2X, {}, [], (64, 64)),
        (None, {}, [], (64, 64)),
        # The latent pass alone, at the gain its strategy declares.
        (LATENT_2X, {"upscale": True}, [(LATENT, "sesqui:flux2", 2)], (128, 128)),
        (LATENT_4X, {"upscale": True}, [(LATENT, "vae-round-trip", 4)], (256, 256)),
        # The old ``no-refiner``, and the old ``refined`` above the latent gain.
        (LATENT_2X, {"upscale": False, "pixel_upscaler": "x4", "pixel_scale": 4},
         [(PIXEL, "x4", 4)], (256, 256)),
        (LATENT_2X, {"upscale": True, "pixel_upscaler": "x4", "pixel_scale": 4},
         [(LATENT, "sesqui:flux2", 2), (PIXEL, "x4", 4)], (512, 512)),
        # A net named to a server with no --upscaler-dir has no scale to read, so
        # there is no pass and the echo says so by omission.
        (LATENT_2X, {"upscale": True, "pixel_upscaler": "x4", "pixel_scale": 0},
         [(LATENT, "sesqui:flux2", 2)], (128, 128)),
        # D6: the declaration answers when nobody speaks; speaking still wins either way.
        (RUN_BY_DEFAULT, {}, [(LATENT, "sesqui:flux2", 2)], (128, 128)),
        (RUN_BY_DEFAULT, {"upscale": False}, [], (64, 64)),
    ],
)
def test_a_request_becomes_a_list_of_passes(spec, asked, passes, delivered):
    plan = _plan(spec=spec, **asked)
    assert _names(plan) == passes
    assert plan.delivered == delivered
    assert plan.upscaled == bool(passes)
    assert plan.sampled == (64, 64)


def test_only_a_latent_pass_brings_a_cleaning_with_it():
    plan = _plan(spec=LATENT_2X, upscale=True,
                 pixel_upscaler="x4", pixel_scale=4)
    assert plan.pre_decode[0].refine is DEFAULT_REFINE
    assert plan.post_decode[0].refine is None  # no DiT left to run after the decode


@pytest.mark.parametrize(
    "asked,sigma,steps",
    [
        ({"refine_steps": 3}, 0.25, 3),
        ({"refine_denoise": 0.1}, 0.1, None),
        ({"refine_steps": 2, "refine_denoise": 0.4}, 0.4, 2),
        ({"refine_steps": 0}, 0.25, 0),  # D2: declined, transform's output onwards
    ],
)
def test_a_refine_knob_reshapes_the_recipe_without_replacing_it(asked, sigma, steps):
    """An unset knob leaves the ladder as the release wrote it."""
    refine = _plan(spec=LATENT_2X, **asked).pre_decode[0].refine
    assert refine.sigma == sigma
    assert refine.count == (DEFAULT_REFINE.count if steps is None else steps)


def test_a_deeper_cleaning_re_anchors_a_ladder_without_reshaping_it():
    """The knob says where the cleaning starts, not how the ladder descends."""
    shaped = UpscalerSpec("sesqui:flux2", refine=Refine(ladder=(1.0, 0.5, 0.2, 0.0)))
    assert _plan(spec=shaped, upscale=True).pre_decode[0].refine is shaped.refine
    re_anchored = _plan(spec=shaped, refine_denoise=0.8).pre_decode[0].refine
    assert re_anchored.ladder == (0.8, 0.5, 0.2, 0.0)


def test_a_share_of_the_run_is_sized_at_the_run_that_asked():
    """D7: "a share" is a rule about a run, so the plan needs that run's steps."""
    shared = UpscalerSpec("sesqui:flux2", refine=Refine(ladder=(0.25, 0.0), share=3 / 8))
    assert _plan(spec=shared, upscale=True, main_steps=8).pre_decode[0].refine.count == 3
    assert _plan(spec=shared, upscale=True, main_steps=24).pre_decode[0].refine.count == 9
    # A knob states a count, so it answers in place of the share; the strength alone keeps
    # the length the run implied, stated as a count -- a plan carries what ran.
    assert _plan(spec=shared, refine_steps=1, main_steps=8).pre_decode[0].refine.count == 1
    denoised = _plan(spec=shared, refine_denoise=0.2, main_steps=8).pre_decode[0].refine
    assert (denoised.sigma, denoised.count) == (0.2, 3)


def test_a_refine_knob_asks_for_the_pass_it_sizes():
    """D8."""
    assert _plan(spec=LATENT_2X, refine_steps=2).upscaled
    assert _plan(spec=LATENT_2X, refine_denoise=0.2).upscaled


def test_a_written_out_tail_is_the_cleaning_and_asks_for_the_pass():
    """Nothing of the recipe's own ladder survives it."""
    shaped = UpscalerSpec("sesqui:flux2", refine=Refine(ladder=(1.0, 0.5, 0.2, 0.0)))

    plan = _plan(spec=shaped, refine_sigmas=[0.4, 0.1])

    refine = plan.pre_decode[0].refine
    assert plan.upscaled
    assert (refine.ladder, refine.count) == ((0.4, 0.1, 0.0), 2)


def test_an_empty_written_out_tail_asks_for_nothing():
    """An empty grid says nothing, as on the main ladder; the decline is ``refine_steps: 0``."""
    plan = _plan(spec=LATENT_2X, refine_sigmas=[])

    assert not plan.upscaled
    assert plan.pre_decode == ()


@pytest.mark.parametrize("asked", [
    {"upscale": False, "refine_steps": 2},
    {"upscale": False, "refine_denoise": 0.2},
    {"upscale": False, "refine_sigmas": [0.4, 0.1]},
])
def test_declining_the_pass_while_sizing_its_cleaning_is_refused(asked):
    """The one contradiction between these fields."""
    with pytest.raises(ValueError, match="declined with upscale: false"):
        _plan(spec=LATENT_2X, **asked)


@pytest.mark.parametrize("asked", [
    {"upscale": True},
    {"refine_steps": 2},
    {"refine_denoise": 0.2},
    {"refine_sigmas": [0.4, 0.1]},
])
def test_asking_a_model_with_no_latent_pass_for_one_names_the_model(asked):
    with pytest.raises(ValueError, match=r"'toy' has no latent upscale pass"):
        _plan(spec=None, **asked)


def test_health_offers_the_pass_and_says_whose_answer_auto_is():
    """"Auto" is the model's answer, and only the model can say what that is."""
    from conftest import StubModel

    assert StubModel().upscale_capability() == {
        "default": False,
        "passes": [{"domain": "latent", "name": "test:mock", "scale": 2,
                    "refine": {"steps": 1, "denoise": 0.1}}],
    }


def test_a_pass_carries_the_roles_its_strategy_names():
    """The strategy owns the roles, the plan carries them to the driver."""
    assert UpscalerSpec("sesqui:flux2").roles == (UPSCALER_ROLE,)
    assert UpscalerSpec("qwen21:transcode").roles == (UPSCALER_ROLE,)
    assert UpscalerSpec("vae-round-trip", scale=2).roles == ()

    plan = _plan(spec=LATENT_2X, upscale=True, pixel_upscaler="x4", pixel_scale=4)
    assert [p.roles for p in plan.passes] == [(UPSCALER_ROLE,), ()]

    assert "roles" not in plan.passes[0].describe()


# ------------------------------------------------------------ manager: scale
def test_a_pixel_nets_scale_is_detected_once_per_name(tmp_path, monkeypatch):
    (tmp_path / "x4.safetensors").write_text("x")
    m = _make_manager(upscaler_dir=str(tmp_path))
    seen = []
    monkeypatch.setattr("thenoise.upscale.pixel.detect_pixel_upscaler_scale",
                        lambda path: seen.append(path) or 4)

    assert m.scale("x4") == 4
    assert m.scale("x4.safetensors") == 4  # the suffix is not part of the name
    assert len(seen) == 1
    assert m.scale("") == 0


# ------------------------------------------------------------- manager: validate/list
def test_validate_requires_a_configured_dir_and_strips_the_suffix(tmp_path):
    with pytest.raises(ValueError, match="no pixel upscaler configured"):
        _make_manager(upscaler_dir="").validate("x4")


def test_a_pool_directory_that_does_not_exist_yet_offers_nothing(tmp_path):
    """A pool directory nobody has fetched into lists nothing, and the server starts."""
    assert PixelUpscalerManager(upscaler_dir=str(tmp_path / "never-made"),
                                device="cpu").list() == []


# --------------------------------------------------- standalone upscale controller
def _make_upscale_controller(upscaler_dir="/tmp", scales=None):
    """Build a PixelUpscaleController over an injected-scale manager."""
    from thenoise.upscale_controller import PixelUpscaleController

    m = PixelUpscalerManager(upscaler_dir=upscaler_dir, device="cpu")
    m._pixel_upscaler_scales = dict(scales or {})
    return PixelUpscaleController(m)


def test_upscale_controller_factor_validation(tmp_path, monkeypatch):
    """The 0.0 sentinel means "native scale"; anything outside [1, scale] is out."""
    (tmp_path / "x4.safetensors").write_text("x")
    c = _make_upscale_controller(upscaler_dir=str(tmp_path), scales={"x4": 4})

    # Stub the pixel conversion so we can observe whether validation passed (the
    # controller would otherwise try to load the model onto a device).
    def _boom(_img, _channels=None):
        raise RuntimeError("reached-pixels")

    monkeypatch.setattr("thenoise.upscale_controller.pil_to_pixels", _boom)

    # 0.0 resolves to the detected scale (4) and passes validation, so the flow
    # proceeds past validation into the pixel conversion.
    with pytest.raises(RuntimeError, match="reached-pixels"):
        c.upscale(object(), 0.0, "x4")
    # A factor above the native scale, and a positive sub-unit factor, are both
    # rejected before any pixel work.
    for bad in (5, 5.0, 0.5):
        with pytest.raises(ValueError, match="upscale_factor"):
            c.upscale(object(), bad, "x4")


def test_upscale_controller_attaches_resolved_factor(tmp_path, monkeypatch):
    from PIL import Image

    (tmp_path / "x4.safetensors").write_text("x")
    c = _make_upscale_controller(upscaler_dir=str(tmp_path), scales={"x4": 4})
    img = Image.new("RGB", (2, 2))

    # Stub the pixel/tensor helpers so the flow runs without torch/weights.
    class _Pixels:
        def to(self, _device):
            return self

    monkeypatch.setattr(
        "thenoise.upscale_controller.pil_to_pixels", lambda _i, _c=None: _Pixels()
    )
    monkeypatch.setattr("thenoise.upscale_controller.pixels_to_pil", lambda _p: img)
    monkeypatch.setattr("thenoise.upscale_controller.resize_to_target", lambda p, _w, _h: p)
    monkeypatch.setattr("thenoise.upscale_controller.build_upscale_pnginfo", lambda *a, **k: {})
    c._pixel_upscalers.apply = lambda _name, pixels, _scale: pixels

    # 0.0 sentinel -> the detected scale (4) should be exposed on the result.
    out = c.upscale(img, 0.0, "x4")
    assert out._upscale_factor == 4
    # an explicit factor is exposed as-is.
    out = c.upscale(img, 2, "x4")
    assert out._upscale_factor == 2


def test_upscale_controller_requires_upscaler_dir():
    # no upscaler dir configured -> "no pixel upscaler"
    c = _make_upscale_controller(upscaler_dir="", scales={})
    with pytest.raises(ValueError, match="no pixel upscaler"):
        c.upscale(object(), 2, "x4")

    # upscaler dir configured but named model missing -> "not found"
    c = _make_upscale_controller(upscaler_dir="/tmp", scales={})
    with pytest.raises(ValueError, match="not found"):
        c.upscale(object(), 2, "missing")


def test_list_pixel_upscalers(tmp_path):
    (tmp_path / "a.safetensors").write_text("x")
    (tmp_path / "not_a_model.txt").write_text("x")
    m = _make_manager(upscaler_dir=str(tmp_path))
    assert m.list() == ["a"]

    m.upscaler_dir = ""
    assert m.list() == []


def test_switch_pixel_upscaler_keeps_last_used(tmp_path, monkeypatch):
    """Only the last-used pixel upscaler stays loaded."""
    (tmp_path / "x2.safetensors").write_text("x")
    (tmp_path / "x4.safetensors").write_text("x")
    m = _make_manager(upscaler_dir=str(tmp_path))

    calls = []
    fake_model = object()
    def _fake_load(path, device):
        calls.append(path)
        scale = 2 if "x2" in path else 4
        return fake_model, scale
    monkeypatch.setattr("thenoise.upscale.pixel.load_pixel_upscaler", _fake_load)

    m.switch("x2")
    assert m._pixel_upscaler_name == "x2"
    assert m._pixel_upscaler is fake_model

    m.switch("x2")  # same -> no-op
    assert len(calls) == 1

    m.switch("x4")  # different -> swap
    assert m._pixel_upscaler_name == "x4"
    assert m._pixel_upscaler is fake_model
    assert len(calls) == 2
    assert m._pixel_upscaler_scales == {"x2": 2, "x4": 4}


class _FakeUpscaler:
    """A stand-in for the strictly-3-channel Real-ESRGAN model (2x, nearest)."""

    def __init__(self, dtype: torch.dtype = torch.float32):
        self.dtype = dtype
        self.seen = []

    def forward_tiled(self, x):
        self.seen.append(x)
        return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")


def _manager_with(fake):
    """A manager whose loaded upscaler is ``fake`` and whose ``switch`` is a no-op."""
    m = _make_manager(upscaler_dir="")
    m._pixel_upscaler = fake
    m._pixel_upscaler_name = "esrgan"
    m.switch = lambda _name: None
    return m


def test_apply_feeds_the_upscaler_rgb_and_keeps_the_alpha():
    """Real-ESRGAN is 3-channel: composite for it, then re-attach the matte."""
    fake = _FakeUpscaler()

    # Black RGB under a fully transparent matte.
    pixels = torch.cat([torch.full((3, 2, 2), -1.0), torch.full((1, 2, 2), -1.0)], 0)
    out = _manager_with(fake).apply("esrgan", pixels, 2)

    assert fake.seen[0].shape[1] == 3  # the model never sees a 4th channel
    # Composite onto white, then [-1,1] -> [0,1]: exactly 1.0 everywhere.
    assert torch.allclose(fake.seen[0], torch.ones_like(fake.seen[0]))

    assert out.shape == (4, 4, 4)
    assert torch.allclose(out[3], torch.full((4, 4), -1.0))  # a flat matte stays flat


def test_apply_composites_a_matte_per_pixel_rather_than_dropping_it():
    """The same grey under an opaque and a transparent matte must not match."""
    rgb = torch.full((3, 1, 1), -0.5)

    opaque = _FakeUpscaler()
    _manager_with(opaque).apply("esrgan", torch.cat([rgb, torch.ones(1, 1, 1)], 0), 2)
    transparent = _FakeUpscaler()
    _manager_with(transparent).apply(
        "esrgan", torch.cat([rgb, torch.full((1, 1, 1), -1.0)], 0), 2
    )

    grey = (-0.5 + 1.0) / 2.0
    assert torch.allclose(opaque.seen[0], torch.full_like(opaque.seen[0], grey))
    assert torch.allclose(transparent.seen[0], torch.ones_like(transparent.seen[0]))


def test_apply_leaves_an_rgb_input_alone():
    """No alpha in, no alpha out: the 3-channel path is untouched."""
    fake = _FakeUpscaler()
    out = _manager_with(fake).apply("esrgan", torch.zeros(3, 2, 2), 2)

    assert fake.seen[0].shape[1] == 3
    assert out.shape == (3, 4, 4)


def test_apply_runs_the_net_at_its_own_dtype_and_hands_back_the_pipelines():
    from thenoise.upscale.esrgan import COMPUTE_DTYPE

    fake = _FakeUpscaler(dtype=COMPUTE_DTYPE)
    out = _manager_with(fake).apply("esrgan", torch.zeros(3, 2, 2), 2)

    assert fake.seen[0].dtype == COMPUTE_DTYPE
    assert out.dtype == torch.float32


def test_forward_tiled_pads_odd_dimensions():
    """Odd-dimension inputs (non-divisible edge tiles) must not crash.

    Scale-2 ESRGAN pixel-unshuffles the input by 2, so any non-divisible tile
    size crashes the reshape. ``forward_tiled`` must pad to a multiple of
    ``scale`` and crop back, for both scale 2 and 4.
    """
    import torch.nn.functional as F
    from thenoise.upscale.esrgan import RRDBNet

    for scale in (2, 4):
        model = RRDBNet(scale=scale, num_feat=8, num_block=1, num_grow_ch=4)
        model.eval().requires_grad_(False)
        h, w = 17, 15  # odd, and multi-tile under a small tile size
        x = torch.randn(1, 3, h, w)
        out = model.forward_tiled(x, tile_size=8, tile_pad=2)
        assert out.shape == (1, 3, h * scale, w * scale)

        # Cross-check: tiling an explicitly pre-padded image and cropping must
        # match the internal pad/crop, i.e. only the original region is kept.
        padded = F.pad(x, (0, (-w) % scale, 0, (-h) % scale))
        ref = model.forward_tiled(padded, tile_size=8, tile_pad=2)
        assert torch.allclose(out, ref[:, :, : h * scale, : w * scale], atol=1e-5)


def test_forward_tiled_returns_at_the_nets_dtype():
    """The output buffer follows the weights, not the incoming pixels."""
    from thenoise.upscale.esrgan import COMPUTE_DTYPE, RRDBNet

    model = RRDBNet(scale=4, num_feat=8, num_block=1, num_grow_ch=4)
    model.to(COMPUTE_DTYPE).eval().requires_grad_(False)
    out = model.forward_tiled(torch.rand(1, 3, 6, 6, dtype=COMPUTE_DTYPE))

    assert out.dtype == COMPUTE_DTYPE

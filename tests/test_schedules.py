"""Per-model schedules and size resolution, over the whole catalog.

One parametrized contract for every adapter: the step list is ``steps`` long, starts
at t=1, is strictly decreasing, ends on a grid whose last point is 0, and its
``delta`` is the step to the next grid point (that is what both solvers integrate).
Resolution dependence is asserted where a model's schedule has it and asserted
*absent* where it does not.

The adapters are built bare (``object.__new__``) with the couple of attributes
their kernel reads: no checkpoints, no device.
"""
from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import pytest
import torch

from conftest import CATALOG_IDS, IMAGE_CATALOG, IMAGE_CATALOG_IDS, MODEL_CATALOG
from thenoise.memory import MemoryManager
from thenoise.models import (
    AnimaModel,
    Fibo2Model,
    Flux3Model,
    FluxKleinModel,
    H3ImageModel,
    Krea2Model,
    LTX23Video,
    MageFlowModel,
    MingImageModel,
    MossImageModel,
    QwenImageModel,
    QwenImage21Model,
    ZImageModel,
)
from thenoise.models import base as model_base
from thenoise.models.base import (
    LATENT_REF_METHODS, VISION_REF_METHOD, DiffusionModel)
from thenoise.models.pixel_base import PixelModel
from thenoise.models.wan_video import VARIANTS
from thenoise.dit.h3 import sampling as h3_sampling
from thenoise.models.config import VideoSamplingParams
from thenoise.models.hunyuan3d21 import Hunyuan3D21ShapeModel
from thenoise.models.h3_image import PDD_SHIFT
from thenoise.samplers import sigma_ladder, sigma_steps
from thenoise.utils.optimizations import KVCACHE, set_run
from thenoise.upscale import STRATEGIES, Strategy
from thenoise.utils.math import round_up


def _bare(cls, **attrs):
    """An adapter instance without ``__init__`` (no weights, no device moves)."""
    model = object.__new__(cls)
    model.device = "cpu"
    model.dtype = torch.float32
    model.memory = MemoryManager("cpu", "cpu")
    for key, value in attrs.items():
        setattr(model, key, value)
    return model


def _params(steps=8, width=1024, height=1024, flow_shift=None):
    # The video subclass: the catalog holds video adapters, whose params carry the
    # schedule's shift. An image kernel ignores what the subclass adds.
    return VideoSamplingParams(
        height=height, width=width, steps=steps, seed=0, guidance_scale=1.0,
        sampler="euler", flow_shift=flow_shift,
    )


# The attributes each adapter's kernels read on a bare instance. Latent geometry
# comes from the VAE (``z_dim`` / ``spatial_compression``), so a stand-in stands in
# for it; the shipped configs all patchify 2x2 on an 8x-compressed latent -> a 16px
# pixel alignment (Flux.2's VAE is already 16x on a packed latent and its DiT does
# not patchify further).
def _vae(z_dim, spatial_compression, pixel_channels=3):
    return SimpleNamespace(
        z_dim=z_dim, spatial_compression=spatial_compression, pixel_channels=pixel_channels
    )


BARE = {
    "anima": {"vae": _vae(16, 8), "dit": SimpleNamespace(patch_spatial=2)},
    "krea2": {
        "vae": _vae(16, 8),
        "dit": SimpleNamespace(config=SimpleNamespace(patch=2)),
        "_compression": 8,
    },
    "zimage": {"vae": _vae(16, 8), "dit": SimpleNamespace(patch_size=2)},
    "ming_image": {"vae": _vae(16, 8, pixel_channels=4), "dit": SimpleNamespace(patch_size=2)},
    "flux_klein": {"vae": _vae(128, 16)},
    "flux3": {"vae": _vae(128, 16)},
    # The ladder reads nothing but the request; the VAE is only there for the size grid,
    # which rounds onto the 16-pixel cell one DiT token covers.
    "ideogram46": {"vae": _vae(128, 16)},
    "fibo2": {"vae": _vae(128, 16)},
    "moss_image": {"vae": _vae(128, 16)},
    "mage_flow": {"vae": _vae(128, 16), "dit": SimpleNamespace(patch_size=1)},
    # The PDD ladder walks the distilled sigma grid, which the adapter reads off the
    # checkpoint: the release's own non-uniform grid is the input that would catch a
    # schedule interpolating sigmas instead of grid indices.
    "h3_image": {
        "vae": _vae(24, 16),
        "params": SimpleNamespace(pdd_steps=6, pdd_sigmas=(
            1.0, 0.9675236940383911, 0.8875485062599182, 0.75,
            0.5327739119529724, 0.23200887441635132, 0.0,
        )),
    },
    "qwen_image": {"vae": _vae(16, 8), "dit": SimpleNamespace(patch_size=2)},
    "qwen_image21": {"vae": _vae(64, 16, pixel_channels=4)},
    # A clip's schedule reads its variant's flow shift and nothing else: no VAE, no
    # DiT, no frame count.
    "wan22": {"variant": VARIANTS["ti2v_5b"]},
    "ltx23": {},
    "ltx25": {},
    # The clip's ladder is the shifted-flow grid at the request's ``flow_shift``: no VAE,
    # no DiT and no frame count enters it. The audio stream rides the same steps.
    "h3_video": {},
    "hunyuan3d21": {"checkpoint_prefs": {}},
}

# The adapters whose step schedule shifts with the image token count. Krea 2 is
# NOT one of them: it pins ``mu=DEFAULT_MU`` (the distilled checkpoint was trained
# at a fixed shift), so its grid is resolution independent by design.
RESOLUTION_AWARE = {"flux_klein", "qwen_image", "qwen_image21", "ming_image", "ideogram46"}


# A released grid can start short of pure noise, at the noisiest level its checkpoint has
# training density inside. ``t`` is then the top rung the model is called at, not 1: the
# state a run starts from is unit-variance noise either way, so this is a fact about the
# ladder rather than a licence for a solver to add noise on top.
FIRST_RUNG = {
    # Ideogram 4.6's logSNR clamp, read in the flow timestep: sigmoid(18 / 2).
    "ideogram46": 0.999877,
}


@pytest.mark.parametrize("model_cls", MODEL_CATALOG, ids=CATALOG_IDS)
@pytest.mark.parametrize("steps", [1, 4, 8])
def test_schedule_contract(model_cls, steps):
    model = _bare(model_cls, **BARE[model_cls.name])
    schedule = model.schedule(_params(steps=steps))

    # One Step per denoise iteration (the solvers call denoise_step once each).
    assert len(schedule) == steps
    # The grid starts at pure noise, or at the rung the release says is its noisiest.
    assert float(schedule[0].t) == pytest.approx(
        FIRST_RUNG.get(model_cls.name, 1.0), abs=1e-6)
    # Strictly decreasing towards zero, with every positive step recorded.
    ts = [float(s.t) for s in schedule]
    deltas = [float(s.delta) for s in schedule]
    assert all(t > 0 for t in ts)
    assert all(d > 0 for d in deltas)
    assert all(a > b for a, b in zip(ts, ts[1:]))  # strictly decreasing
    # ``delta`` is the distance to the next grid point...
    assert deltas[:-1] == pytest.approx([a - b for a, b in zip(ts, ts[1:])])
    # ...and the last step lands on 0, i.e. the grid really runs 1 -> 0.
    assert deltas[-1] == pytest.approx(ts[-1])


@pytest.mark.parametrize("model_cls", MODEL_CATALOG, ids=CATALOG_IDS)
def test_schedule_resolution_dependence_matches_the_model(model_cls):
    small = _bare(model_cls, **BARE[model_cls.name]).schedule(_params(steps=8, width=512, height=512))
    large = _bare(model_cls, **BARE[model_cls.name]).schedule(_params(steps=8, width=1024, height=1024))

    ts_small = [float(s.t) for s in small]
    ts_large = [float(s.t) for s in large]
    if model_cls.name in RESOLUTION_AWARE:
        # A bigger image gets a stronger time shift, so the grids differ.
        assert ts_small != ts_large
    else:
        # A static schedule must not drift with resolution.
        assert ts_small == ts_large


# Pixel alignment each adapter rounds request sizes to. All the shipped models land
# on 16 except Qwen-Image 2.1, which needs 32 (one Qwen3-VL vision token), and
# H3-Image, whose reference band is measured in whole codec cells.
ALIGN = {"qwen_image21": 32, "h3_image": 32}
DEFAULT_ALIGN = 16


@pytest.mark.parametrize("model_cls", IMAGE_CATALOG, ids=IMAGE_CATALOG_IDS)
def test_image_sizes_round_up_to_the_patched_latent_grid(model_cls):
    """Odd sizes are rounded up to the model's pixel alignment.

    Video is not here because it rounds the same request *down* onto its 32 px cell:
    a clip is fitted to geometry the codec and the patch grid agree on rather than
    grown to satisfy a number. ``test_video_adapter`` pins 500x330 -> 480x320.
    """
    align = ALIGN.get(model_cls.name, DEFAULT_ALIGN)
    model = _bare(model_cls, **BARE[model_cls.name])
    assert model.resolve_size(100, 60) == (round_up(100, align), round_up(60, align))
    # An already-aligned size is untouched.
    assert model.resolve_size(1024, 512) == (1024, 512)


@pytest.mark.parametrize("model_cls", MODEL_CATALOG, ids=CATALOG_IDS)
def test_percent_to_sigma_stays_strictly_below_one(model_cls):
    """ER-SDE divides by ``1 - sigma``: sigma_0 must be nudged below 1, never on it.

    The fraction is read on the ladder the pass walks, so its ends land on the ladder's
    ends and a nudge lands between its first two rungs.
    """
    model = _bare(model_cls, **BARE[model_cls.name])
    schedule = model.schedule(_params(steps=8))
    model.begin_sampling(schedule)
    grid = [float(s.t) for s in schedule] + [0.0]

    assert model.percent_to_sigma(0.0) == pytest.approx(grid[0])
    assert model.percent_to_sigma(1.0) == pytest.approx(grid[-1])
    nudged = model.percent_to_sigma(1e-4)
    assert grid[1] < nudged < grid[0]


@pytest.mark.parametrize("model_cls", MODEL_CATALOG, ids=CATALOG_IDS)
def test_percent_to_sigma_refuses_a_pass_that_never_started(model_cls):
    """No schedule means no answer, so it is refused rather than guessed from a shift —
    which is what would happen on a model whose ladder is not a shift at all.
    """
    model = _bare(model_cls, **BARE[model_cls.name])
    with pytest.raises(ValueError, match="needs begin_sampling"):
        model.percent_to_sigma(1e-4)


def test_percent_to_sigma_follows_the_grid_the_pipeline_handed_over():
    """The whole point of reading the pass: an explicit grid is a ladder too, and the one
    the run walks is the one a fraction means something on.
    """
    model = _bare(AnimaModel, **BARE["anima"])
    model.begin_sampling(sigma_steps([1.0, 0.97, 0.94, 0.0], torch.device("cpu"),
                                     torch.float32))
    # Halfway down this grid, not halfway down anima's shift of 3.0 (which would be 0.75).
    assert model.percent_to_sigma(0.5) == pytest.approx(0.955)


# Keyed by adapter name and parametrized over the catalog's own ids, so a row can
# never be reported under another model's name — and a model added to the catalog
# fails this test by having no entry rather than by shifting the ones after it.
IMAGE_CAPABILITY_EXPECTATIONS = {
    "anima": (False, (), False),
    "krea2": (True, (VISION_REF_METHOD,), False),
    "zimage": (False, (), False),
    "ming_image": (False, (), False),
    "flux_klein": (True, LATENT_REF_METHODS, True),
    "flux3": (True, LATENT_REF_METHODS, False),
    # A reference latent, and only ``index``: its one AdaLN row covers the reference
    # tokens at the sampled ``t``, so there is no step-invariant prefix to freeze.
    "ideogram46": (True, ("index",), False),
    "h3_image": (True, ("index_timestep_zero", VISION_REF_METHOD), True),
    "mage_flow": (True, LATENT_REF_METHODS + (VISION_REF_METHOD,), False),
    "qwen_image": (True, LATENT_REF_METHODS + (VISION_REF_METHOD,), True),
    "qwen_image21": (True, LATENT_REF_METHODS + (VISION_REF_METHOD,), True),
    "moss_image": (True, (VISION_REF_METHOD,), False),
    "fibo2": (True, ("index_timestep_zero", VISION_REF_METHOD), True),
}


@pytest.mark.parametrize("name", IMAGE_CATALOG_IDS)
def test_image_model_capabilities_describe_the_adapter(name):
    model_cls = {cls.name: cls for cls in IMAGE_CATALOG}[name]
    i2i, ref_methods, kv_cache = IMAGE_CAPABILITY_EXPECTATIONS[name]
    """``CAPABILITIES`` and ``REF_METHODS`` must describe the adapter: the pipeline
    rejects what the model cannot serve and ``/health`` lets the UI grey it out.

      * ``image``    -> the whole group is answered, a still from text always and a
        reference by some method only where the adapter really has one.
      * ``ref_methods`` -> the ways it can take that reference, and its own default is
        one of them. A latent method implies the ``encode_reference`` kernel; the
        ``vision`` method belongs to the conditioner and implies no kernel at all,
        which is why the pipeline, not the base class, is where it is checked.
      * ``kv_cache`` -> the optimization is in the adapter's defaults exactly where
        the shared cache protocol really starts a run cache, and freezing reference
        K/V needs a reference latent, so it implies a latent method.

    A clip answers the group null, so video's vocabulary is pinned in
    ``test_video_shared.py`` instead.
    """
    model = _bare(model_cls, **BARE[model_cls.name])
    assert model.capability("image") == {"t2i": True, "i2i": i2i}
    assert model.REF_METHODS == ref_methods
    assert bool(ref_methods) is i2i
    # A model that can take a reference defaults to one of its own ways.
    assert not ref_methods or model.pref("ref_method") in ref_methods
    latent = bool(set(ref_methods) & set(LATENT_REF_METHODS))
    assert (KVCACHE in model.default_prefs["optimizations"]) is kv_cache
    assert not kv_cache or latent  # freezing reference K/V needs a reference latent
    # ``encode_reference`` is the kernel the pipeline calls for a latent. There is no
    # matching kernel for ``vision``: the conditioner takes the picture itself.
    assert (model_cls.encode_reference is not PixelModel.encode_reference) is latent
    set_run(model.default_prefs["optimizations"])
    model.start_kv_caches(True, True)
    assert (model._kv_caches is not None) is kv_cache


def test_unknown_capability_is_an_error():
    """An unlisted capability raises rather than quietly reading as "cannot do it"."""
    model = _bare(AnimaModel)
    with pytest.raises(KeyError, match="unknown capability"):
        model.capability("controlnet")


def test_base_encode_reference_is_not_implemented():
    """A non-editing adapter raises instead of returning a bogus latent."""
    anima = _bare(AnimaModel)
    with pytest.raises(NotImplementedError, match="does not support reference editing"):
        anima.encode_reference(torch.zeros(3, 8, 8))

    # The generic pack helper is a no-op marker (None = "no reference tokens").
    assert anima.pack_reference_latent(torch.zeros(1, 4, 4)) is None


def test_decode_normalizes_the_vae_output():
    """``decode`` accepts a 4D or legacy 5D VAE output, hands back fp32, and keeps
    every channel: an RGBA VAE's alpha must survive (dropping it would silently turn
    a model that can draw transparency into one that cannot).
    """
    model = _bare(AnimaModel)
    model.vae = _FakeVAE(out_5d=True, dtype=torch.bfloat16)
    pixels = model.decode(torch.zeros(1, 16, 4, 4))
    assert pixels.shape == (3, 8, 8)
    assert pixels.dtype == torch.float32  # the postprocess/convert tail expects fp32

    model.vae = _FakeVAE(out_5d=False, dtype=torch.bfloat16, channels=4)
    assert model.decode(torch.zeros(1, 64, 4, 4)).shape == (4, 8, 8)


def test_pixel_channels_is_read_off_the_vae():
    """The adapter reports its VAE's pixel width; with no VAE, RGB, not AttributeError."""
    model = _bare(QwenImage21Model, vae=SimpleNamespace(pixel_channels=4))
    assert model.pixel_channels == 4
    assert _bare(QwenImage21Model).pixel_channels == 3


class _FakeVAE(torch.nn.Module):
    """Returns a fixed pixel tensor, optionally with the legacy frame axis."""

    def __init__(self, out_5d: bool, dtype: torch.dtype, channels: int = 3):
        super().__init__()
        self.out_5d = out_5d
        self.dtype = dtype
        self.channels = channels
        self.seen = []

    def decode_to_pixels(self, latents):
        self.seen.append((tuple(latents.shape), latents.dtype))
        pixels = torch.zeros(1, self.channels, 8, 8, dtype=self.dtype)
        return pixels.unsqueeze(2) if self.out_5d else pixels


# ----------------------------------------------------------- base-class defaults


def test_base_fuse_text_and_prepare_latent_are_identities():
    """Adapters without a DiT-side text fusion or a latent reshape fall back to
    the identity, so the controller can call them uniformly."""
    model = _bare(ZImageModel)  # uses the base identity for fuse_text
    cond = "raw-cond"
    assert model.fuse_text(cond) == cond
    latents = torch.zeros(1, 4, 8, 8)
    # ZImage overrides ``prepare_latent``; exercise the base identity directly.
    assert DiffusionModel.prepare_latent(model, latents, cond, _params()) is latents


def test_get_upscaler_is_lazy_and_cached(monkeypatch):
    """A transform loads weights, so building it twice loads twice and building it
    eagerly taxes every plain generation.
    """
    built = []

    class _Built:
        """A transform with no weights of its own, which is what the stub builds."""

        components: dict = {}

    sentinel = _Built()
    monkeypatch.setitem(
        STRATEGIES, "sesqui:wan21",
        Strategy(2, lambda model, spec: built.append(model) or sentinel))

    model = _bare(AnimaModel, _upscaler=None)
    assert built == []  # constructing the adapter loads nothing
    assert model.get_upscaler() is sentinel
    assert model.get_upscaler() is sentinel
    assert len(built) == 1
    assert model.memory.component_names() == set()  # nothing offered, nothing registered


# ------------------------------------------------- the ladder a shift walks

MODEL_BY_NAME = {cls.name: cls for cls in MODEL_CATALOG}

#: The shift each adapter declares, pinned as the releases state it rather than read off
#: this code. krea2 and fibo2 state a μ, written here in the linear units the wire carries.
#: A model absent from the table declares no shift: its ladder is a published grid, a
#: uniform grid, or a derivation from the canvas.
DECLARED_SHIFT = {
    "anima": 3.0,
    "zimage": 3.0,
    "flux3": 6.93,
    "mage_flow": 6.0,
    "moss_image": 5.0,
    "krea2": math.exp(1.15),
    "fibo2": math.exp(1.15),
    "h3_video": 12.0,
}


def _grid(model, **asked):
    return [float(step.t) for step in model.schedule(_params(**asked))]


@pytest.mark.parametrize(("name", "shift"), sorted(DECLARED_SHIFT.items()))
def test_a_declared_shift_is_the_ladder_the_model_walks(name, shift):
    """Asking a model for the shift it already declares is asking for its own ladder."""
    model = _bare(MODEL_BY_NAME[name], **BARE[name])

    assert model.pref("flow_shift") == pytest.approx(shift)
    assert _grid(model) == pytest.approx(_grid(model, flow_shift=shift))


@pytest.mark.parametrize("name", sorted(DECLARED_SHIFT))
def test_a_shift_from_a_request_moves_a_declared_ladder(name):
    """The field is honoured, not ignored: another number is another ladder."""
    model = _bare(MODEL_BY_NAME[name], **BARE[name])

    assert _grid(model) != _grid(model, flow_shift=2.0)


@pytest.mark.parametrize("name", ["ming_image", "flux_klein", "qwen_image", "qwen_image21"])
def test_a_shift_from_a_request_replaces_a_derivation_from_the_canvas(name):
    """A pinned shift is one ladder at every canvas; unasked these models derive one per
    canvas, which is the ladder they were released on.
    """
    model = _bare(MODEL_BY_NAME[name], **BARE[name])

    assert _grid(model, width=512, height=512, flow_shift=2.0) == pytest.approx(
        _grid(model, width=1024, height=1024, flow_shift=2.0))
    assert _grid(model, width=512, height=512) != _grid(model, width=1024, height=1024)


def test_a_shift_walks_a_published_ladder_through_the_familys_one():
    """A ladder with no shift in it is honoured with the family's shifted one."""
    model = _bare(H3ImageModel, **BARE["h3_image"])

    # Its own ladder is the distilled grid under the text-only bend, not the grid itself.
    bent = h3_sampling.shifted_grid(BARE["h3_image"]["params"].pdd_sigmas, PDD_SHIFT)
    assert _grid(model, steps=4) == pytest.approx(sigma_ladder(bent, 4)[:-1])
    assert _grid(model, steps=4, flow_shift=2.0) == pytest.approx(
        [1.0, 0.857143, 0.666667, 0.4])


def test_the_text_only_ladder_is_bent_and_an_edits_is_not():
    """The bend answers what text-only conditioning does to the mid and late steps, so a
    run with reference rows walks the grid as distilled and both ends stay where they are.
    """
    model = _bare(H3ImageModel, **BARE["h3_image"])
    distilled = BARE["h3_image"]["params"].pdd_sigmas

    bent = _grid(model, steps=6)
    assert bent[0] == pytest.approx(1.0)
    assert bent > bent[1:]
    assert all(b > d for b, d in zip(bent[1:], distilled[1:-1]))

    model._refs = [object()]  # what prepare_latent leaves behind for a run with references
    assert _grid(model, steps=6) == pytest.approx(list(distilled[:-1]))


def test_only_the_steps_a_ratio_names_are_told_another_timestep():
    """The steps that set composition are told the sigma they stand at; the detail steps
    are told a noisier one, and a ladder the ratios were not tuned along is told nothing.
    """
    model = _bare(H3ImageModel, **BARE["h3_image"])
    schedule = model.schedule(_params(steps=6))
    model.begin_sampling(schedule)
    told = [float(step.t) + offset for step, offset in zip(schedule, model._trunk_offsets)]
    stood = [float(step.t) for step in schedule]

    assert told[:3] == stood[:3]
    assert all(noisier > own for noisier, own in zip(told[3:], stood[3:]))
    assert all(noisier < stood[i - 1] for i, noisier in enumerate(told[3:], start=3))

    for steps, refs in ((4, False), (6, True)):         # another ladder, or an edit
        model = _bare(H3ImageModel, **BARE["h3_image"])
        model._refs = [object()] if refs else ()
        schedule = model.schedule(_params(steps=steps))
        model.begin_sampling(schedule)
        assert set(model._trunk_offsets) == {0.0}


def test_a_shift_walks_a_half_ladder_on_the_whole_one():
    """A shift walks LTX on the full model's ladder, which keeps its terminal off clean."""
    model = _bare(LTX23Video)

    assert _grid(model, steps=4) == pytest.approx([1.0, 0.9875, 0.975, 0.725])
    assert _grid(model, steps=4, flow_shift=1.0) == pytest.approx([1.0, 0.7, 0.4, 0.1])
    assert _grid(model, steps=4, flow_shift=2.0) == pytest.approx([1.0, 0.785714, 0.5, 0.1])


def test_a_shape_walks_its_uniform_ladder_through_the_shift():
    """The shape sampler never shifted anything; a shift shifts its uniform ladder."""
    model = _bare(Hunyuan3D21ShapeModel, checkpoint_prefs={})

    assert _grid(model, steps=4) == pytest.approx([1.0, 0.75, 0.5, 0.25])
    assert _grid(model, steps=4, flow_shift=2.0) == pytest.approx(
        [1.0, 0.857143, 0.666667, 0.4])


def test_leaving_a_release_ladder_is_said_once(caplog, monkeypatch):
    """Leaving the released ladder is a decision, so it is a sentence — one per model,
    not one per step."""
    monkeypatch.setattr(model_base, "_off_release_warned", set())
    caplog.set_level(logging.WARNING, logger="thenoise.models.base")
    model = _bare(LTX23Video)

    for _ in range(2):
        model.schedule(_params(steps=4, flow_shift=2.0))

    assert caplog.text.count("flow_shift=2") == 1
    assert "not the ladder this model was released on" in caplog.text


def test_a_ladder_built_for_a_shift_stays_quiet_about_one(caplog):
    """The warning is about leaving a ladder, not about the field being used."""
    caplog.set_level(logging.WARNING, logger="thenoise.models.base")

    _bare(AnimaModel, **BARE["anima"]).schedule(_params(steps=4, flow_shift=2.0))

    assert caplog.text == ""

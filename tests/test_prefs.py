"""Generation preferences: checkpoint markers and the resolution precedence.

Preferences resolve as **request (API/CLI) > checkpoint marker > model default**
(``DiffusionModel.pref``). The marker layer is model-independent: one registry in
``thenoise.utils.checkpoint`` both implies preferences and drives the loader's
dropping of those keys, so no adapter names a checkpoint key.
"""
from __future__ import annotations

import pytest
import torch
from PIL import Image

from conftest import EditingStubModel, StubModel, write_safetensors
from thenoise.models.config import GenerateRequest
from thenoise.pipeline import PipelineController
from thenoise.upscale.pixel import PixelUpscalerManager
from thenoise.utils.checkpoint import (
    CHECKPOINT_MARKERS,
    checkpoint_bytes,
    detect_checkpoint_prefs,
)
from thenoise.utils.loader import drop_checkpoint_markers
from thenoise.utils.optimizations import DEFAULT_OPTIMIZATIONS, KVCACHE

ZERO_COND_KEY = "__index_timestep_zero__"


def _controller(model=None) -> PipelineController:
    manager = PixelUpscalerManager(upscaler_dir="", device="cpu")
    return PipelineController(model or StubModel(), manager)


def _request(**kwargs) -> GenerateRequest:
    return GenerateRequest(**{"prompt": "a fox", "seed": 1, **kwargs})


def _edit_request(**kwargs) -> GenerateRequest:
    return _request(image=Image.new("RGB", (64, 64), "white"), **kwargs)


# ----------------------------------------------------------- checkpoint markers


def test_marker_implies_a_preference(tmp_path):
    """An edit checkpoint carrying ``__index_timestep_zero__`` implies the method —
    raw or repackaged under the generic wrapper prefix.
    """
    plain = tmp_path / "plain.safetensors"
    write_safetensors(plain, {"img_in.weight": torch.zeros(1), "txt_in.weight": torch.zeros(1)})
    assert detect_checkpoint_prefs(str(plain)) == {}

    zero_cond = tmp_path / "zero_cond.safetensors"
    write_safetensors(zero_cond, {ZERO_COND_KEY: torch.zeros(1)})
    assert detect_checkpoint_prefs(str(zero_cond)) == {"ref_method": "index_timestep_zero"}

    wrapped = tmp_path / "wrapped.safetensors"
    write_safetensors(wrapped, {f"model.diffusion_model.{ZERO_COND_KEY}": torch.zeros(1)})
    assert detect_checkpoint_prefs(str(wrapped)) == {"ref_method": "index_timestep_zero"}


def test_unreadable_checkpoint_yields_no_prefs(tmp_path):
    """Markers are an optional hint: an unreadable file must not fail the load."""
    assert detect_checkpoint_prefs(str(tmp_path / "missing.safetensors")) == {}


@pytest.mark.parametrize("marker", CHECKPOINT_MARKERS, ids=lambda m: m.key)
def test_a_registered_marker_is_also_dropped_from_weights(marker):
    """One registry entry covers reading *and* dropping, so a marker can never leak
    into a strict ``load_state_dict`` for any model, raw or repackaged.
    """
    kept = {"img_in.weight": torch.zeros(1)}
    sd = {
        marker.key: torch.zeros(1),
        f"model.diffusion_model.{marker.key}": torch.zeros(1),
        **kept,
    }
    assert drop_checkpoint_markers(sd) == kept


# ---------------------------------------------------------------- precedence


def test_pref_falls_back_to_the_model_default():
    model = StubModel()
    assert model.checkpoint_prefs == {}
    assert model.pref("ref_method") == "index"


def test_pref_checkpoint_beats_default_and_request_beats_checkpoint():
    model = StubModel()
    # The official edit checkpoints are themselves unmarked, so a missing marker
    # must never veto a request.
    assert model.pref("ref_method", "index_timestep_zero") == "index_timestep_zero"
    assert model.pref("ref_method", None) == "index"  # auto -> default

    model.checkpoint_prefs = {"ref_method": "index_timestep_zero"}
    assert model.pref("ref_method") == "index_timestep_zero"  # layer 2 wins over 3
    assert model.pref("ref_method", "index") == "index"  # the request still wins


def test_pref_treats_an_empty_grid_as_a_value():
    """An empty grid is a value: a falsy request field is not the same as unset."""
    model = StubModel()
    assert model.pref("sigmas") is None
    assert model.pref("sigmas", []) == []


def test_pref_rejects_unknown_names():
    """Asking for an unregistered preference is a bug, not a silent default."""
    with pytest.raises(KeyError, match="unknown preference"):
        StubModel().pref("upscale_type")
    # The KV cache is an optimization name, never a preference.
    with pytest.raises(KeyError, match="unknown preference"):
        StubModel().pref("kv_cache")


# ------------------------------------------------------- pipeline resolution


class _KvCacheModel(EditingStubModel):
    """An editing adapter that ships the reference KV cache among its optimizations."""

    DEFAULT_PREFS = {
        **EditingStubModel.DEFAULT_PREFS,
        "optimizations": (*DEFAULT_OPTIMIZATIONS, KVCACHE),
    }


class _ZeroCondModel(_KvCacheModel):
    """An adapter conditioning its references at timestep zero (Qwen-Image 2.1)."""

    DEFAULT_PREFS = {
        **_KvCacheModel.DEFAULT_PREFS,
        "ref_method": "index_timestep_zero",
    }


def test_resolve_takes_the_reference_method_from_the_checkpoint():
    """The marker layer feeds the pipeline: no request field, method auto-detected.

    A generation reports no method at all, because a method describes a reference and
    a generation has none to describe.
    """
    model = EditingStubModel()
    model.checkpoint_prefs = {"ref_method": "index_timestep_zero"}
    controller = _controller(model)

    detected = controller._resolve_pipeline(_edit_request(), is_edit=True)
    assert detected.ref_method == "index_timestep_zero"
    assert controller._resolve_pipeline(_request(), is_edit=False).ref_method is None


def test_a_reference_method_without_a_picture_is_refused():
    """``ref_method`` picks how a picture is used, so naming one with no picture is a
    request the pipeline cannot run rather than a field to ignore.
    """
    with pytest.raises(ValueError, match="this request has none"):
        _controller(EditingStubModel())._resolve_pipeline(
            _request(ref_method="index"), is_edit=False)


def test_the_kv_cache_is_permitted_by_default_where_the_model_ships_it():
    """The optimization joins the run's permitted names wherever the model ships it,
    in either mode — whether it is actually taken is the model's own answer, given
    where the cache starts (``start_kv_caches``)."""
    r = _controller(_ZeroCondModel())._resolve_pipeline(_edit_request(), is_edit=True)
    assert KVCACHE in r.optimizations
    assert (KVCACHE in
            _controller(_KvCacheModel())._resolve_pipeline(_request(), is_edit=False).optimizations)
    # A model that ships no cache does not permit one on its own.
    assert KVCACHE not in _controller(EditingStubModel())._resolve_pipeline(
        _edit_request(), is_edit=True).optimizations


def test_a_permitted_kv_cache_a_model_does_not_ship_is_refused():
    """Naming an optimization the model cannot answer is a refusal, the cache like
    every other name: a request listing it expects to get it."""
    with pytest.raises(ValueError, match="does not ship 'kv_cache'"):
        _controller(EditingStubModel())._resolve_pipeline(
            _edit_request(optimizations=[KVCACHE]), is_edit=True
        )


def test_a_permitted_kv_cache_never_rewrites_the_reference_method():
    """A permission does not force: an explicit ``index`` stays ``index``, and the
    cache simply finds nothing step-invariant to freeze (the old knob silently
    swapped the method, and refused when the request insisted on ``index``)."""
    r = _controller(_KvCacheModel())._resolve_pipeline(
        _edit_request(optimizations=[KVCACHE], ref_method="index"), is_edit=True
    )
    assert r.ref_method == "index"
    assert KVCACHE in r.optimizations


def test_edit_passes_the_resolved_method_to_the_model():
    """The resolved preference — not the raw request — reaches ``prepare_latent``."""
    model = EditingStubModel()
    model.checkpoint_prefs = {"ref_method": "index_timestep_zero"}
    controller = _controller(model)
    controller.edit(_request(image=Image.new("RGB", (64, 64), "white"), steps=1))
    assert model.prepared[-1]["method"] == "index_timestep_zero"


# ------------------------------------------------------------ checkpoint size
def test_a_checkpoint_directory_sums_its_weight_files(tmp_path):
    """Sharded checkpoints arrive as a directory; the tokenizer is not weights."""
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"x" * 700)
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"x" * 300)
    (tmp_path / "tokenizer.json").write_bytes(b"x" * 9_000)
    (tmp_path / "sub").mkdir()
    assert checkpoint_bytes(str(tmp_path)) == 1000


def test_silence_about_a_path_counts_as_no_weights():
    """Admission falls back to the device's own figures, so a missing path is not a size."""
    assert checkpoint_bytes("") == 0
    assert checkpoint_bytes("/nonexistent/nope.safetensors") == 0

"""Pool discovery and residency: ``config.json`` -> kind, defaults, one resident.
Weight-free and CPU-only; the checkpoint kinds stand in via monkeypatched loaders.
"""
from __future__ import annotations

import json
import shutil

import pytest
import torch

from thenoise.controlmap import depth, pose
from thenoise.controlmap.manager import ControlMapManager
from thenoise.controlmap.options import DepthOptions, options_schema
from thenoise.store.hub import pool_dir


def _checkpoint_dir(tmp_path, name, model_type):
    directory = tmp_path / name
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({"model_type": model_type}))
    (directory / "model.safetensors").write_bytes(b"x")
    (directory / "preprocessor_config.json").write_text("{}")
    return directory


def _depth_dir(tmp_path, name="depth_anything_v2_small"):
    return _checkpoint_dir(tmp_path, name, "depth_anything")


def _pose_dirs(tmp_path, detector="rtdetr_r18vd"):
    """A pose run is two checkpoints: the keypoint model and a person detector."""
    _checkpoint_dir(tmp_path, "vitpose_base_simple", "vitpose")
    return _checkpoint_dir(tmp_path, detector, "rt_detr")


def test_discovery_maps_model_type_to_kind(tmp_path):
    _depth_dir(tmp_path)
    _pose_dirs(tmp_path)
    manager = ControlMapManager(device="cpu", controlmap_dir=str(tmp_path))
    assert manager.available() == {
        "canny": ["canny"],
        "lineart": ["lineart"],
        "softedge": ["softedge"],
        "depth": ["depth_anything_v2_small"],
        "pose": ["vitpose_base_simple"],
    }
    for kind, chosen in manager.defaults().items():
        assert chosen in manager.available()[kind], kind


def test_a_checkpoint_that_arrives_after_the_first_look_is_offered(tmp_path):
    """Checkpoints arrive and leave while a server runs, and the listing follows."""
    manager = ControlMapManager(device="cpu", controlmap_dir=str(tmp_path))
    assert "depth" not in manager.available()
    assert "depth" in manager.missing()

    _depth_dir(tmp_path)
    assert manager.available()["depth"] == ["depth_anything_v2_small"]
    assert "depth" not in manager.missing()

    shutil.rmtree(tmp_path / "depth_anything_v2_small")
    assert "depth" not in manager.available()
    assert "depth" in manager.missing()


def test_one_unreadable_config_leaves_the_checkpoints_beside_it_listed(tmp_path):
    """A ``config.json`` that is not JSON yet claims no kind, and the neighbours stay."""
    broken = tmp_path / "depth_anything_v2_base"
    broken.mkdir()
    (broken / "config.json").write_text('{"model_type": "depth_a')
    _checkpoint_dir(tmp_path, "rtdetr_r18vd", "rt_detr")

    manager = ControlMapManager(device="cpu", controlmap_dir=str(tmp_path))

    assert manager.detectors() == ["rtdetr_r18vd"]
    assert "depth" not in manager.available()


def test_a_non_controlmap_directory_is_ignored(tmp_path):
    (tmp_path / "not_a_controlmap").mkdir()
    (tmp_path / "not_a_controlmap" / "config.json").write_text('{"model_type": "gpt2"}')
    manager = ControlMapManager(device="cpu", controlmap_dir=str(tmp_path))
    assert manager.available() == {
        "canny": ["canny"],
        "lineart": ["lineart"],
        "softedge": ["softedge"],
    }


def test_pose_is_offered_only_with_both_of_its_checkpoints(tmp_path):
    """An estimator with nothing to crop with measures nothing, so the pool does not
    offer it — and says what is missing rather than staying quiet about the kind."""
    pool = pool_dir("controlmaps", tmp_path)
    pool.mkdir(parents=True)
    _checkpoint_dir(pool, "vitpose_base_simple", "vitpose")
    manager = ControlMapManager(device="cpu", controlmap_dir=str(pool),
                                store_dir=str(tmp_path))
    assert "pose" not in manager.available()
    assert manager.missing()["pose"] == (
        "needs a person detector (RT-DETR) beside its keypoint model; run "
        "'thenoise models download controlmaps --variant pose' to fetch it"
    )
    with pytest.raises(ValueError, match="needs a person detector"):
        manager.get("pose")
    _checkpoint_dir(pool, "rtdetr_r18vd", "rt_detr")
    manager = ControlMapManager(device="cpu", controlmap_dir=str(pool),
                                store_dir=str(tmp_path))
    assert manager.available()["pose"] == ["vitpose_base_simple"]
    assert manager.detectors() == ["rtdetr_r18vd"]
    assert "pose" not in manager.missing()


def test_the_download_metadata_beside_a_checkpoint_is_not_a_checkpoint(tmp_path):
    """Downloading into a pool leaves a ``.cache/huggingface`` directory inside the
    checkpoint. Discovery lists the checkpoint once and ignores that directory."""
    checkpoint = _depth_dir(tmp_path)
    (checkpoint / ".cache" / "huggingface" / "download").mkdir(parents=True)
    (checkpoint / ".cache" / "huggingface" / ".gitignore").write_text("*\n")
    manager = ControlMapManager(device="cpu", controlmap_dir=str(tmp_path))
    assert manager.available()["depth"] == ["depth_anything_v2_small"]


def test_a_pool_directory_that_does_not_exist_yet_is_an_empty_pool(tmp_path):
    """The default directory exists only once something was fetched into it. A server on a
    fresh store lists the weight-free kinds, and a refusal for depth says which directory
    it looked in."""
    manager = ControlMapManager(device="cpu", controlmap_dir=str(tmp_path / "never-made"))
    assert manager.available() == {"canny": ["canny"], "lineart": ["lineart"],
                                   "softedge": ["softedge"]}
    assert "never-made" in manager.missing()["depth"]


def test_a_kind_with_no_checkpoint_at_all_is_simply_not_on_offer(tmp_path):
    """Nothing half-installed: a kind with no checkpoint is absent, and ``--list``
    explains what would complete it."""
    pool = pool_dir("controlmaps", tmp_path)
    manager = ControlMapManager(device="cpu", controlmap_dir=str(pool),
                                store_dir=str(tmp_path))
    assert manager.available() == {
        "canny": ["canny"],
        "lineart": ["lineart"],
        "softedge": ["softedge"],
    }
    assert manager.missing() == {
        "depth": f"has no checkpoint in {pool}; run "
        "'thenoise models download controlmaps' to fetch it",
        "pose": f"has no checkpoint in {pool}; run "
        "'thenoise models download controlmaps --variant pose' to fetch it",
    }


def test_a_directory_of_someones_own_is_filled_by_hand(tmp_path):
    """``--controlmap-dir`` can point anywhere, and our command fills only the store's
    pool: quoting it there would send the files somewhere they are never read."""
    manager = ControlMapManager(device="cpu", controlmap_dir="/mnt/models/maps",
                               store_dir=str(tmp_path))
    assert manager.missing()["depth"] == (
        "has no checkpoint in /mnt/models/maps; nothing fetches into that directory: "
        "put a checkpoint there by hand"
    )


def test_each_kind_loads_only_what_it_runs_with(tmp_path, monkeypatch):
    """Depth must not load a person detector, and pose must not load a depth model:
    each kind loads only what it runs with."""
    loaded = []
    module = torch.nn.Module()
    module.config = type("Config", (), {"edges": [], "id2label": {}})()
    monkeypatch.setattr(
        pose, "load_model", lambda path, dtype: loaded.append("estimator") or module
    )
    monkeypatch.setattr(
        pose, "load_detector", lambda path, dtype: loaded.append("detector") or module
    )
    monkeypatch.setattr(
        pose, "load_processor", lambda path: loaded.append("processor") or object()
    )
    monkeypatch.setattr(
        depth, "load_model", lambda path, dtype: loaded.append("depth") or module
    )
    monkeypatch.setattr(
        depth, "load_processor", lambda path: loaded.append("depth processor") or object()
    )
    _depth_dir(tmp_path)
    _pose_dirs(tmp_path)

    manager = ControlMapManager(device="cpu", controlmap_dir=str(tmp_path))
    manager.get("depth")
    assert loaded == ["depth processor", "depth"]
    manager.get("pose")
    # The detector waits for the first run: a request that names another one would
    # otherwise have paid for a model it never uses.
    assert loaded == ["depth processor", "depth", "processor", "estimator"]


def test_unknown_name_names_the_kind_implementations(tmp_path):
    _depth_dir(tmp_path)
    manager = ControlMapManager(device="cpu", controlmap_dir=str(tmp_path))
    with pytest.raises(ValueError, match="no depth control map named 'depth-xl'"):
        manager.get("depth", "depth-xl")


def test_canny_is_available_with_an_empty_dir(tmp_path):
    manager = ControlMapManager(device="cpu", controlmap_dir=str(tmp_path))
    assert "canny" in manager.available()


def test_last_used_stays_resident_and_swaps_on_kind_change(tmp_path, monkeypatch):
    """One resident at a time: asking for depth drops canny and loads only once."""
    _depth_dir(tmp_path)
    calls = []

    def fake_processor(path):
        calls.append("processor")
        return object()

    def fake_model(path, dtype):
        calls.append("model")
        return torch.nn.Module()

    monkeypatch.setattr(depth, "load_processor", fake_processor)
    monkeypatch.setattr(depth, "load_model", fake_model)

    manager = ControlMapManager(device="cpu", controlmap_dir=str(tmp_path))
    canny = manager.get("canny")
    depth_pre = manager.get("depth")
    assert canny is not depth_pre
    assert calls == ["processor", "model"]
    # Re-requesting the same controlmap is a no-op.
    assert manager.get("depth") is depth_pre
    assert calls == ["processor", "model"]


def test_the_served_option_order_is_the_order_the_page_stacks():
    """The web UI builds a kind's options straight off this list, so what is declared first is what
    a person reads first: the colormap a depth map is painted with, then the invert tick under it."""
    served = [one["name"] for one in options_schema(DepthOptions)]
    assert served == ["colormap", "invert"], served

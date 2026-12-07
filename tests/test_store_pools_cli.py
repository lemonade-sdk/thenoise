"""``models download``, ``rm`` and ``pools`` for a pool: which files a variant picks,
where they land, and what ``rm`` takes back.

The fetches and the removals are checked against the disk, not only against the output.
"""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest

from thenoise.store import hub as hub_module
from thenoise.store.hub import GB, pool_dir
from thenoise.store.models_cli import run_models

from conftest import FakeHub, pool_manifest, recipe_file

CONFIG = "config.json"
WEIGHTS = "model.safetensors"
SIZES = {CONFIG: 800, WEIGHTS: 2 * GB}


def _args(tmp_path, action="list", name="", as_json=False, dry_run=False, variant="",
          keep=(), **over) -> Namespace:
    base = dict(action=action, name=name, json=as_json, dry_run=dry_run,
                variant=variant, keep=list(keep), recipe_dir=[str(tmp_path / "recipes")],
                store_dir=str(tmp_path / "store"))
    base.update(over)
    return Namespace(**base)


@pytest.fixture
def manifest(shipped_pools) -> Path:
    """The shipped manifests, one of them ours."""
    return pool_manifest(shipped_pools)


@pytest.fixture
def registry(manifest, monkeypatch):
    """Every file of the manifest costs something and is nowhere on disk."""
    fake = FakeHub(SIZES, missing=[CONFIG, WEIGHTS])
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    return fake


def pool_at(tmp_path, name: str = "controlmaps") -> Path:
    """Where the store keeps a pool, for assertions about what landed where."""
    return pool_dir(name, str(tmp_path / "store"))


def asked(registry) -> list[str]:
    """Which files the registry was asked to transfer, dry runs left out."""
    return [path for repo, path, kwargs in registry.calls if not kwargs.get("dry_run")]


# ------------------------------------------------------------------------- pools


def test_the_pools_are_listed_with_what_is_in_them(tmp_path, capsys, manifest, registry):
    """Presence per entry, so the answer to "why is there no depth map" is one command."""
    run_models(_args(tmp_path, action="pools"))
    listing = capsys.readouterr().out
    assert str(pool_at(tmp_path)) in listing
    rows = {line.split()[0]: line for line in listing.splitlines()
            if line.startswith("  ")}
    assert rows["small"].count("here") == 1 and "not here" in rows["small"]
    assert rows["pose"].startswith("  pose") and rows["pose-r50"].startswith("  pose-r50")


def test_an_entry_reads_as_here_only_once_its_files_are(tmp_path, capsys, manifest,
                                                        registry):
    into = pool_at(tmp_path)
    (into / "depth_small").mkdir(parents=True)
    (into / "depth_small" / CONFIG).write_bytes(b"x")
    run_models(_args(tmp_path, action="pools"))
    assert "not here" in capsys.readouterr().out

    (into / "depth_small" / WEIGHTS).write_bytes(b"x")
    run_models(_args(tmp_path, action="pools"))
    listing = capsys.readouterr().out.splitlines()
    assert next(one for one in listing if one.startswith("  small")).count("not here") == 0


def test_what_came_from_no_manifest_is_still_reported(tmp_path, capsys, manifest,
                                                      registry):
    """A net copied in by hand is served, so a listing that showed only the manifest's own
    entries would read as an empty pool over a full one."""
    into = pool_at(tmp_path)
    into.mkdir(parents=True)
    (into / "4x-my-own.safetensors").write_bytes(b"x")
    run_models(_args(tmp_path, action="pools"))
    assert "4x-my-own.safetensors" in capsys.readouterr().out


def test_json_answers_with_the_pool_and_its_missing_files(tmp_path, capsys, manifest,
                                                          registry):
    run_models(_args(tmp_path, action="pools", as_json=True))
    answer = json.loads(capsys.readouterr().out)
    assert answer["store"] == str(tmp_path / "store")
    pool = next(one for one in answer["pools"] if one["pool"] == "controlmaps")
    assert pool["directory"] == str(pool_at(tmp_path))
    small = next(one for one in pool["entries"] if one["id"] == "small")
    assert small["default"] is True and small["present"] is False
    assert [Path(one).name for one in small["checkpoints"][0]["missing"]] == [
        CONFIG, WEIGHTS]


def test_a_pool_with_no_entries_shows_the_files_it_does_have(tmp_path, capsys, manifest,
                                                            shipped_pools, registry):
    """A reserved pool is still a directory the engine reads, so the listing reports what
    is in it and a download says which command fills it."""
    pool_manifest(shipped_pools, "loras", entries=[], note="One file at a time.")
    into = pool_at(tmp_path, "loras")
    into.mkdir(parents=True)
    (into / "my-style.safetensors").write_bytes(b"x")

    run_models(_args(tmp_path, action="pools"))
    out = capsys.readouterr().out
    assert "One file at a time" in out and "my-style.safetensors" in out

    with pytest.raises(SystemExit, match="no entries to fetch or take back") as refused:
        run_models(_args(tmp_path, action="download", name="loras"))
    assert "One file at a time" in str(refused.value)


def test_no_manifests_is_an_empty_answer_rather_than_an_error(tmp_path, capsys,
                                                             no_shipped_pools):
    run_models(_args(tmp_path, action="pools"))
    assert capsys.readouterr().out.strip() == "no pools are shipped here"


# ---------------------------------------------------------------------- download


def test_a_download_fetches_every_default_entry(tmp_path, capsys, manifest, registry):
    """No ``--variant`` is not "nothing" and not "everything": it is the default of each
    kind, pose's two checkpoints included because half a pair offers no pose map."""
    run_models(_args(tmp_path, action="download", name="controlmaps"))
    assert asked(registry) == [CONFIG, WEIGHTS]
    out = capsys.readouterr().out
    assert "2 of 2 files to fetch" in out
    assert str(pool_at(tmp_path)) in out


def test_the_files_land_where_the_engine_reads_them(tmp_path, manifest, registry):
    """The whole point of the pool: ``--controlmap-dir`` is never needed afterwards."""
    run_models(_args(tmp_path, action="download", name="controlmaps"))
    into = pool_at(tmp_path)
    assert sorted(one.relative_to(into).as_posix() for one in into.rglob("*")
                  if one.is_file()) == [f"depth_small/{CONFIG}", f"depth_small/{WEIGHTS}"]


def test_a_variant_names_one_entry(tmp_path, capsys, manifest, registry):
    run_models(_args(tmp_path, action="download", name="controlmaps", variant="pose"))
    assert asked(registry) == [WEIGHTS, WEIGHTS]
    into = pool_at(tmp_path)
    assert sorted(one.name for one in into.iterdir()) == ["rtdetr", "vitpose"]
    assert "2 of 2 files" in capsys.readouterr().out


def test_entries_asked_for_together_place_a_shared_checkpoint_once(tmp_path, capsys,
                                                                   manifest, registry):
    """``pose`` and ``pose-r50`` read through the same ViTPose, so ``all`` takes it once:
    one file is one fetch, one line of the plan and one charge for it."""
    run_models(_args(tmp_path, action="download", name="controlmaps", variant="all"))
    assert asked(registry).count(WEIGHTS) == 4
    assert len(list((pool_at(tmp_path) / "vitpose").iterdir())) == 1
    assert "5 of 5 files" in capsys.readouterr().out


def test_a_variant_that_is_nobody_says_what_could_be_fetched(tmp_path, manifest,
                                                             registry):
    with pytest.raises(SystemExit, match=r"controlmaps has no 'depth'; it has small, "
                                         r"pose, pose-r50, or all"):
        run_models(_args(tmp_path, action="download", name="controlmaps",
                         variant="depth"))
    assert registry.calls == []


def test_a_pool_that_is_already_full_asks_the_registry_nothing(tmp_path, capsys, manifest,
                                                               monkeypatch):
    """A second download is a check, not a transfer: nothing is asked of the network, so
    it works with ``$HF_HUB_OFFLINE`` set."""
    into = pool_at(tmp_path)
    for name in ("depth_small",):
        for one in (CONFIG, WEIGHTS):
            (into / name).mkdir(parents=True, exist_ok=True)
            (into / name / one).write_bytes(b"x")
    monkeypatch.setattr(hub_module, "hf_hub_download",
                        lambda *a, **kw: pytest.fail("a full pool fetches nothing"))
    run_models(_args(tmp_path, action="download", name="controlmaps", variant="small"))
    assert "0 of 2 files to fetch" in capsys.readouterr().out


def test_a_dry_run_prices_the_pool_and_writes_nothing(tmp_path, capsys, manifest,
                                                      registry):
    run_models(_args(tmp_path, action="download", name="controlmaps", dry_run=True))
    out = capsys.readouterr().out
    assert "to write" in out and "free in" in out
    assert not pool_at(tmp_path).exists()
    assert asked(registry) == []


def test_a_plan_for_a_script(tmp_path, capsys, manifest, registry):
    run_models(_args(tmp_path, action="download", name="controlmaps", dry_run=True,
                     as_json=True))
    answer = json.loads(capsys.readouterr().out)
    assert answer["pool"] == "controlmaps" and answer["asked"] == ["small"]
    assert [one["bytes"] for one in answer["files"]] == [800, 2 * GB]
    assert all(one["present"] is False for one in answer["files"])
    assert answer["bytes_to_write"] == 800 + 2 * GB


def test_a_net_keeps_the_folders_the_repository_groups_them_in(tmp_path, capsys, manifest,
                                                              shipped_pools, monkeypatch):
    """The pool mirrors the repository's grouping, so a second family of nets can arrive
    beside ``esrgan`` later, and the name a caller types is the net's place in the pool."""
    net = "esrgan/4x-remacri.safetensors"
    fake = FakeHub({net: 2 * GB, CONFIG: 800, WEIGHTS: 2 * GB}, missing=[net])
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    pool_manifest(shipped_pools, "upscalers", entries=[
        {"id": "4x-remacri", "default": True,
         "checkpoints": [{"repo": "mikkoph/upscalers", "files": [net], "size": 0.06}]}])

    run_models(_args(tmp_path, action="download", name="upscalers"))
    into = pool_at(tmp_path, "upscalers")
    assert (into / net).is_file()
    assert [kwargs.get("local_dir") for _, _, kwargs in fake.calls
            if not kwargs.get("dry_run")] == [str(into)]

    run_models(_args(tmp_path, action="pools"))
    assert "from no manifest" not in capsys.readouterr().out

    run_models(_args(tmp_path, action="rm", name="upscalers"))
    assert not (into / "esrgan").exists()
    assert list(into.iterdir()) == []


# ---------------------------------------------------------------------------- rm


def test_a_removal_takes_the_checkpoint_directory_back(tmp_path, capsys, manifest,
                                                       registry):
    run_models(_args(tmp_path, action="download", name="controlmaps", variant="small"))
    registry.calls.clear()
    run_models(_args(tmp_path, action="rm", name="controlmaps", variant="small"))
    out = capsys.readouterr().out
    assert "deleted 1 checkpoint" in out and "depth_small/" in out
    assert "thenoise models download controlmaps --variant small" in out
    assert not pool_at(tmp_path).joinpath("depth_small").exists()


def test_the_bytes_of_a_checkpoint_are_the_ones_it_held(tmp_path, manifest, registry,
                                                        capsys):
    into = pool_at(tmp_path) / "depth_small"
    into.mkdir(parents=True)
    (into / CONFIG).write_bytes(b"x" * 800)
    (into / WEIGHTS).write_bytes(b"y" * (2 * GB))
    run_models(_args(tmp_path, action="rm", name="controlmaps", variant="small"))
    assert "2.00 GB freed" in capsys.readouterr().out
    assert not into.exists()


def test_a_removal_planned_says_so_and_leaves_the_files(tmp_path, capsys, manifest,
                                                        registry):
    into = pool_at(tmp_path) / "depth_small"
    into.mkdir(parents=True)
    (into / WEIGHTS).write_bytes(b"y" * (2 * GB))
    run_models(_args(tmp_path, action="rm", name="controlmaps", variant="small",
                     dry_run=True))
    assert "would delete" in capsys.readouterr().out and into.exists()


def test_taking_a_shared_checkpoint_says_which_entry_is_short_now(tmp_path, capsys,
                                                                  manifest, registry):
    """pose and pose-r50 read through the same ViTPose. The caller is the one who knows
    which detector they want back, so this is reported rather than refused."""
    into = pool_at(tmp_path)
    for name in ("vitpose", "rtdetr", "rtdetr_large"):
        (into / name).mkdir(parents=True)
        (into / name / WEIGHTS).write_bytes(b"x")
    run_models(_args(tmp_path, action="rm", name="controlmaps", variant="pose"))
    out = capsys.readouterr().out
    assert "also asked for by: pose-r50" in out
    assert not (into / "vitpose").exists() and not (into / "rtdetr").exists()
    assert (into / "rtdetr_large").exists()


def test_removing_what_was_never_fetched_is_not_a_failure(tmp_path, capsys, manifest,
                                                          registry):
    """Nothing to take back is not an error, and what is counted is a checkpoint: the two
    files of ``small`` are one directory the engine loads as one thing."""
    run_models(_args(tmp_path, action="rm", name="controlmaps", variant="small"))
    out = capsys.readouterr().out
    assert "deleted 0 checkpoints" in out and "1 not here" in out


def test_a_removal_from_a_pool_that_cannot_be_written_refuses(tmp_path, manifest,
                                                              registry):
    into = pool_at(tmp_path) / "depth_small"
    into.mkdir(parents=True)
    (into / WEIGHTS).write_bytes(b"x")
    pool = pool_at(tmp_path)
    pool.chmod(0o500)
    try:
        with pytest.raises(SystemExit, match="cannot be written"):
            run_models(_args(tmp_path, action="rm", name="controlmaps", variant="small"))
    finally:
        pool.chmod(0o700)
    assert into.exists()


def test_a_removal_for_a_script(tmp_path, capsys, manifest, registry):
    into = pool_at(tmp_path) / "depth_small"
    into.mkdir(parents=True)
    (into / WEIGHTS).write_bytes(b"x")
    run_models(_args(tmp_path, action="rm", name="controlmaps", variant="small",
                     as_json=True))
    answer = json.loads(capsys.readouterr().out)
    assert answer["removed"] == ["depth_small"] and answer["needed_by"] == []
    assert not into.exists()


# --------------------------------------------------------------- what is refused


def test_a_name_that_is_a_recipe_and_a_pool_is_neither(tmp_path, manifest, registry):
    """No precedence: a model called ``controlmaps`` and the pool of that name cannot be
    told apart by a bare word, and guessing which one to delete would be worse."""
    recipe_file(tmp_path / "recipes", "user.controlmaps")
    with pytest.raises(SystemExit) as refused:
        run_models(_args(tmp_path, action="download", name="controlmaps"))
    assert "both a recipe" in str(refused.value) and "Rename one of them" in str(refused.value)
    assert registry.calls == []


def test_keep_names_a_checkpoint_of_a_recipe_not_an_entry_of_a_pool(tmp_path, manifest,
                                                                    registry):
    into = pool_at(tmp_path) / "depth_small"
    into.mkdir(parents=True)
    (into / WEIGHTS).write_bytes(b"x")
    with pytest.raises(SystemExit, match="whole or not at all"):
        run_models(_args(tmp_path, action="rm", name="controlmaps", keep=["main"]))
    assert into.exists()


def test_a_variant_belongs_to_fetching_or_removing(tmp_path, manifest, registry):
    with pytest.raises(SystemExit, match="names an entry of a pool"):
        run_models(_args(tmp_path, action="list", variant="small"))
    with pytest.raises(SystemExit, match="names an entry of a pool"):
        run_models(_args(tmp_path, action="pools", variant="small"))


def test_a_name_neither_recipe_nor_pool_is_the_recipes_answer(tmp_path, capsys, manifest,
                                                              registry, no_shipped_recipes):
    recipe_file(tmp_path / "recipes", "user.Test")
    with pytest.raises(SystemExit, match="no recipe"):
        run_models(_args(tmp_path, action="download", name="Else"))


# --------------------------------------------------------------------------- show


def test_show_names_a_pool_and_where_its_files_come_from(tmp_path, capsys, manifest,
                                                         registry):
    run_models(_args(tmp_path, action="show", name="controlmaps"))
    out = capsys.readouterr().out
    assert str(pool_at(tmp_path)) in out
    assert "small (default)" in out and "org/vitpose" in out and "not here" in out


def test_show_of_a_pool_for_a_script(tmp_path, capsys, manifest, registry):
    run_models(_args(tmp_path, action="show", name="controlmaps", as_json=True))
    answer = json.loads(capsys.readouterr().out)
    assert answer["pool"] == "controlmaps"
    assert [one["id"] for one in answer["entries"]] == ["small", "pose", "pose-r50"]

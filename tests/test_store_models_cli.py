"""``models list``, ``show``, ``download`` and ``rm``: what a reader is told, and what the
store is left holding.

The listing is how anyone decides whether a model is worth a download; ``rm`` is how the
disk comes back, so what it says about a file it deleted — and about the bytes it could
not free — matters as much, and is checked against the disk rather than against the
output.
"""
from __future__ import annotations

import json
import os
from argparse import Namespace
from pathlib import Path

import pytest
from huggingface_hub import errors as hub_errors

from thenoise.store import hub as hub_module
from thenoise.store.hub import GB
from thenoise.store.models_cli import run_models

from conftest import REVISION, FakeHub, hub_error, hub_file, recipe_file

DIT = "dit/main.safetensors"
VAE = "vae/vae.safetensors"


def _args(tmp_path, action="list", name="", as_json=False, dry_run=False, keep=(),
          variant="", **over) -> Namespace:
    base = dict(action=action, name=name, json=as_json, dry_run=dry_run, keep=list(keep),
                variant=variant, recipe_dir=[str(tmp_path)],
                store_dir=str(tmp_path / "store"))
    base.update(over)
    return Namespace(**base)


@pytest.fixture
def registry(monkeypatch):
    """Knows both of the recipe's files; neither is in the store."""
    fake = FakeHub({DIT: 3 * GB, VAE: GB // 2}, missing=[DIT, VAE])
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    return fake


def test_the_listing_shows_a_recipe_by_the_name_its_caller_types(tmp_path, capsys,
                                                                no_shipped_recipes):
    recipe_file(tmp_path, "user.Anima-Base")
    run_models(_args(tmp_path))
    listing = capsys.readouterr().out
    assert "Anima-Base" in listing
    assert "user.Anima-Base" not in listing


def test_the_listing_says_whether_the_files_are_here(tmp_path, capsys,
                                                     no_shipped_recipes):
    """One recipe complete, one not: the count and the word are the whole answer."""
    files = {role: tmp_path / f"{role}.safetensors" for role in ("main", "vae")}
    for one in files.values():
        one.write_bytes(b"x")
    recipe_file(tmp_path, "user.Here",
                checkpoints={role: str(one) for role, one in files.items()})
    recipe_file(tmp_path, "user.Gone")        # repository paths, and an empty store
    run_models(_args(tmp_path))
    listing = capsys.readouterr().out
    assert "2 recipes" in listing
    rows = {line.split()[0]: line for line in listing.splitlines() if "GB" in line}
    assert set(rows) == {"Here", "Gone"}
    assert rows["Here"].endswith("here") and rows["Gone"].endswith("incomplete")


def test_a_recipe_whose_files_exist_reads_as_here(tmp_path, capsys, no_shipped_recipes):
    files = {role: tmp_path / f"{role}.safetensors" for role in ("main", "vae")}
    for one in files.values():
        one.write_bytes(b"x")
    recipe_file(tmp_path, "user.Local",
                checkpoints={role: str(one) for role, one in files.items()})
    run_models(_args(tmp_path))
    listing = capsys.readouterr().out
    assert "Local" in listing and "incomplete" not in listing


def test_show_names_every_file_and_where_each_one_was_found(tmp_path, capsys,
                                                            no_shipped_recipes):
    dit = tmp_path / "main.safetensors"
    dit.write_bytes(b"x")
    recipe_file(tmp_path, "user.Test", checkpoints={
        "main": str(dit), "vae": "org/repo:vae/vae.safetensors"})
    run_models(_args(tmp_path, action="show", name="Test"))
    shown = capsys.readouterr().out
    assert str(dit) in shown and "found" in shown
    assert "org/repo:vae/vae.safetensors" in shown and "not in the store" in shown


def test_show_prints_the_defaults_a_recipe_carries(tmp_path, capsys,
                                                   no_shipped_recipes):
    recipe_file(tmp_path, "user.Test", recipe_options={"steps": 6, "cfg_scale": 1.0})
    run_models(_args(tmp_path, action="show", name="Test"))
    assert "steps=6" in capsys.readouterr().out


def test_json_answers_with_both_names_and_the_store(tmp_path, capsys,
                                                    no_shipped_recipes):
    recipe_file(tmp_path, "user.Anima-Base")
    run_models(_args(tmp_path, as_json=True))
    answer = json.loads(capsys.readouterr().out)
    assert answer["store"] == str(tmp_path / "store")
    assert answer["recipes"][0]["name"] == "Anima-Base"
    assert answer["recipes"][0]["full_name"] == "user.Anima-Base"


def test_show_wants_a_name(tmp_path, no_shipped_recipes):
    recipe_file(tmp_path, "user.Anima-Base")
    with pytest.raises(SystemExit, match="names a recipe or a pool"):
        run_models(_args(tmp_path, action="show"))


def test_a_name_that_is_not_a_recipe_exits_and_says_so(tmp_path, no_shipped_recipes):
    recipe_file(tmp_path, "user.Anima-Base")
    with pytest.raises(SystemExit, match="Anima-Base"):
        run_models(_args(tmp_path, action="show", name="Anima"))


def test_recipes_nowhere_to_be_found_says_what_to_pass(tmp_path, capsys,
                                                       no_shipped_recipes):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit) as refused:
        run_models(_args(tmp_path / "empty"))
    assert refused.value.code == 1
    assert "--recipe-dir" in capsys.readouterr().err


# ---------------------------------------------------------------- download


def test_a_dry_run_plans_and_writes_nothing(tmp_path, capsys, no_shipped_recipes,
                                            registry):
    recipe_file(tmp_path, "user.Test")
    run_models(_args(tmp_path, action="download", name="Test", dry_run=True))
    plan = capsys.readouterr().out
    assert "2 of 2 checkpoints to fetch" in plan
    assert f"fetch {3.00:.2f} GB" in plan and "0.50 GB" in plan
    assert "3.50 GB to write" in plan
    assert not (tmp_path / "store").exists()
    assert registry.asked(DIT) == ["dry"]


def test_a_download_fetches_what_is_missing_and_says_what_to_run_next(
        tmp_path, capsys, no_shipped_recipes, registry):
    recipe_file(tmp_path, "user.Test")
    hub_file(tmp_path / "store", "org/repo", VAE)         # the codec arrived elsewhere
    registry.missing = [DIT]

    run_models(_args(tmp_path, action="download", name="Test"))
    out = capsys.readouterr().out
    assert "1 of 2 checkpoints to fetch" in out
    assert registry.asked(VAE) == [] and registry.asked(DIT) == ["dry", "fetch"]
    assert "here now: 2 of 2 checkpoints" in out
    assert "thenoise serve --recipe Test --store-dir" in out


def test_a_recipe_that_is_already_here_fetches_nothing(tmp_path, capsys,
                                                       no_shipped_recipes, registry):
    recipe_file(tmp_path, "user.Test")
    for path in (DIT, VAE):
        hub_file(tmp_path / "store", "org/repo", path)
    registry.missing = []
    run_models(_args(tmp_path, action="download", name="Test"))
    assert "0 of 2 checkpoints to fetch" in capsys.readouterr().out
    assert registry.calls == []


def test_a_plan_for_a_script(tmp_path, capsys, no_shipped_recipes, registry):
    recipe_file(tmp_path, "user.Test")
    run_models(_args(tmp_path, action="download", name="Test", dry_run=True,
                     as_json=True))
    answer = json.loads(capsys.readouterr().out)
    assert answer["name"] == "Test" and answer["fetch"] == ["main", "vae"]
    assert answer["bytes_to_write"] == 3 * GB + GB // 2 and answer["fits"] is True


def test_a_gated_repository_says_so_in_order(tmp_path, no_shipped_recipes, monkeypatch):
    recipe_file(tmp_path, "user.Test")
    monkeypatch.setattr(hub_module, "hf_hub_download",
                        FakeHub({DIT: 3 * GB}, raises={DIT: hub_error(
                            hub_errors.GatedRepoError)}))
    with pytest.raises(SystemExit) as refused:
        run_models(_args(tmp_path, action="download", name="Test"))
    assert str(refused.value).startswith("models download:")
    assert "HF_TOKEN" in str(refused.value)


def test_a_cancelled_download_says_what_it_left_behind(tmp_path, capsys,
                                                       no_shipped_recipes, monkeypatch):
    """What survives a Ctrl-C is a scratch file, not a checkpoint."""
    recipe_file(tmp_path, "user.Test")
    monkeypatch.setattr(hub_module, "hf_hub_download",
                        FakeHub({DIT: 3 * GB, VAE: GB // 2}, missing=[DIT, VAE],
                                raises={DIT: KeyboardInterrupt()}))
    with pytest.raises(SystemExit) as refused:
        run_models(_args(tmp_path, action="download", name="Test"))
    assert "cancelled" in str(refused.value) and ".incomplete" in str(refused.value)


def test_download_wants_a_recipe_of_its_own(tmp_path, no_shipped_recipes, registry):
    recipe_file(tmp_path, "user.Test")
    with pytest.raises(SystemExit, match="names a recipe or a pool"):
        run_models(_args(tmp_path, action="download"))
    with pytest.raises(SystemExit, match="no recipe"):
        run_models(_args(tmp_path, action="download", name="Else"))


# ------------------------------------------------------------------------ rm


@pytest.fixture
def store(tmp_path):
    """Both checkpoints the recipe names, in the store as ``hf download`` leaves them."""
    return {role: hub_file(tmp_path / "store", "org/repo", path)
            for role, path in (("main", DIT), ("vae", VAE))}


def _blobs(tmp_path) -> list[Path]:
    folder = tmp_path / "store" / "models--org--repo" / "blobs"
    return sorted(one.name for one in folder.iterdir()) if folder.is_dir() else []


def test_a_removal_deletes_the_bytes_behind_the_files_and_keeps_the_recipe(
        tmp_path, store, capsys, no_shipped_recipes):
    recipe = recipe_file(tmp_path, "user.Test")
    run_models(_args(tmp_path, action="rm", name="Test"))

    assert not any(one.exists() for one in store.values())
    assert _blobs(tmp_path) == [], "the blob is the disk space; a symlink alone frees nothing"
    assert recipe.exists(), "a recipe is configuration, not a download"
    out = capsys.readouterr().out
    assert "deleted 2 of 2 checkpoints" in out
    assert "models download Test" in out


def test_the_listing_after_a_removal_says_the_recipe_is_not_there(tmp_path, store, capsys,
                                                                  no_shipped_recipes):
    """No index to update: presence is a stat, so the row simply changes its word."""
    recipe_file(tmp_path, "user.Test")
    run_models(_args(tmp_path, action="rm", name="Test"))
    capsys.readouterr()
    run_models(_args(tmp_path))
    listing = capsys.readouterr().out.splitlines()
    assert listing[0].startswith("1 recipes")
    assert listing[1].startswith("Test") and listing[1].endswith("incomplete")


def test_keep_leaves_that_checkpoint_and_its_bytes(tmp_path, store, capsys,
                                                   no_shipped_recipes):
    recipe_file(tmp_path, "user.Test")
    run_models(_args(tmp_path, action="rm", name="Test", keep=["vae"]))

    assert store["vae"].exists() and not store["main"].exists()
    assert "kept" in capsys.readouterr().out


@pytest.mark.parametrize("word", ["main", "dit", "--dit", "DIT"])
def test_a_keep_may_be_spelled_as_the_recipe_or_as_the_flag(tmp_path, store, word,
                                                            capsys, no_shipped_recipes):
    recipe_file(tmp_path, "user.Test")
    run_models(_args(tmp_path, action="rm", name="Test", keep=[word]))
    assert store["main"].exists(), word
    assert not store["vae"].exists()


def test_a_keep_for_a_role_this_recipe_has_not_got_refuses_the_whole_removal(
        tmp_path, store, no_shipped_recipes):
    """Half a removal of the wrong files is worse than none, and a typo in a role is easy."""
    recipe_file(tmp_path, "user.Test")
    with pytest.raises(SystemExit, match="no text_encoder checkpoint"):
        run_models(_args(tmp_path, action="rm", name="Test", keep=["text_encoder"]))
    assert all(one.exists() for one in store.values())


def test_a_dry_run_names_the_files_and_writes_nothing(tmp_path, store, capsys,
                                                      no_shipped_recipes):
    recipe_file(tmp_path, "user.Test")
    run_models(_args(tmp_path, action="rm", name="Test", dry_run=True))
    out = capsys.readouterr().out
    assert "would delete 2 of 2" in out and DIT in out
    assert all(one.exists() for one in store.values())


def test_a_part_another_recipe_names_is_said_out_loud(tmp_path, store, capsys,
                                                      no_shipped_recipes):
    """Not a guard — the caller decided — but the other recipe is now exposed by name."""
    recipe_file(tmp_path, "user.Test")
    recipe_file(tmp_path / "other", "user.Other",
                checkpoints={"main": "someone/else:dit.safetensors",
                             "vae": f"org/repo:{VAE}"})
    run_models(_args(tmp_path, action="rm", name="Test"))
    out = capsys.readouterr().out
    assert "Other" in out and "incomplete" in out


def test_bytes_another_revision_shares_are_left_behind(tmp_path, store, capsys,
                                                       no_shipped_recipes):
    """Two revisions, one blob: the entry goes, the bytes stay, and the output says so."""
    other = hub_file(tmp_path / "store", "org/repo", DIT, revision="0" * 40).parent
    hub_file(tmp_path / "store", "org/repo", DIT)        # the ref ends up where the recipe reads
    recipe_file(tmp_path, "user.Test")
    run_models(_args(tmp_path, action="rm", name="Test", keep=["vae"], as_json=True))
    answer = json.loads(capsys.readouterr().out)
    assert answer["bytes_freed"] == 0 and answer["bytes_shared"] > 0
    assert not store["main"].exists()
    assert (other / "main.safetensors").exists(), "the other revision was not to be touched"
    assert _blobs(tmp_path), "a revision still leads to those bytes"


def test_a_path_outside_the_store_is_left_to_its_owner(tmp_path, store, capsys,
                                                       no_shipped_recipes):
    dit = tmp_path / "mine.safetensors"
    dit.write_bytes(b"x")
    recipe_file(tmp_path, "user.Test", checkpoints={"main": str(dit), "vae": f"org/repo:{VAE}"})
    run_models(_args(tmp_path, action="rm", name="Test", as_json=True))
    answer = json.loads(capsys.readouterr().out)
    assert dit.exists() and any("not the store" in one for one in answer["absent"])
    assert not store["vae"].exists()


def test_a_recipe_with_nothing_in_the_store_is_not_a_failure(tmp_path, capsys,
                                                             no_shipped_recipes):
    recipe_file(tmp_path, "user.Test")
    run_models(_args(tmp_path, action="rm", name="Test", as_json=True))
    answer = json.loads(capsys.readouterr().out)
    assert answer["removed"] == [] and len(answer["absent"]) == 2
    assert answer["bytes_freed"] == 0


def test_a_removal_from_a_store_that_cannot_be_written_refuses(tmp_path, store,
                                                              no_shipped_recipes):
    """The scanner logs a file that refuses and moves on, so this command would report
    bytes it never freed unless the store's answer is asked first."""
    if os.geteuid() == 0:
        pytest.skip("root is not refused by a file's permissions")
    recipe_file(tmp_path, "user.Test")
    root = tmp_path / "store"
    root.chmod(0o500)
    try:
        with pytest.raises(SystemExit, match=str(root)) as refused:
            run_models(_args(tmp_path, action="rm", name="Test"))
    finally:
        root.chmod(0o755)
    assert "nothing was removed" in str(refused.value)
    assert all(one.exists() for one in store.values())


def test_a_read_only_store_is_served_and_listed_but_fetched_nothing(
        tmp_path, capsys, monkeypatch, no_shipped_recipes):
    """What a read-only mount is for: the listing reads it, a load resolves from it, and
    only an actual fetch is refused — a dry run says so too, so the plan is not a lie."""
    if os.geteuid() == 0:
        pytest.skip("root is not refused by a file's permissions")
    recipe_file(tmp_path, "user.Test")
    root = tmp_path / "store"
    root.mkdir()
    root.chmod(0o500)
    registry = FakeHub({DIT: 3 * GB, VAE: GB // 2}, missing=[DIT, VAE])
    monkeypatch.setattr(hub_module, "hf_hub_download", registry)
    try:
        run_models(_args(tmp_path))                            # list
        assert "Test" in capsys.readouterr().out
        with pytest.raises(SystemExit, match="cannot be written"):
            run_models(_args(tmp_path, action="download", name="Test"))
        with pytest.raises(SystemExit) as refused:
            run_models(_args(tmp_path, action="download", name="Test", dry_run=True))
        assert refused.value.code == 1, "a plan that cannot be carried out is not a 0"
        assert "cannot be written" in capsys.readouterr().out
    finally:
        root.chmod(0o755)
    assert registry.calls and all(kwargs["dry_run"] for _, _, kwargs in registry.calls)


def test_a_keep_that_came_with_another_action_is_refused(tmp_path, store,
                                                         no_shipped_recipes):
    recipe_file(tmp_path, "user.Test")
    with pytest.raises(SystemExit, match="removal"):
        run_models(_args(tmp_path, action="show", name="Test", keep=["vae"]))

"""``models list`` and ``models show``: what a reader is told about the recipes.

The listing is how anyone decides whether a model is worth a download, so what it says
about a recipe's name and its absence both matter.
"""
from __future__ import annotations

import json
from argparse import Namespace

import pytest
from huggingface_hub import errors as hub_errors

from thenoise.store import hub as hub_module
from thenoise.store.hub import GB
from thenoise.store.models_cli import run_models

from conftest import FakeHub, hub_error, hub_file, recipe_file

DIT = "dit/main.safetensors"
VAE = "vae/vae.safetensors"


def _args(tmp_path, action="list", name="", as_json=False, dry_run=False,
          **over) -> Namespace:
    base = dict(action=action, name=name, json=as_json, dry_run=dry_run,
                recipe_dir=[str(tmp_path)], store_dir=str(tmp_path / "store"))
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
    with pytest.raises(SystemExit, match="names one recipe"):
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
    with pytest.raises(SystemExit, match="names one recipe"):
        run_models(_args(tmp_path, action="download"))
    with pytest.raises(SystemExit, match="no recipe"):
        run_models(_args(tmp_path, action="download", name="Else"))

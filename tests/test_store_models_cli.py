"""``models list`` and ``models show``: what a reader is told about the recipes.

The listing is how anyone decides whether a model is worth a download, so what it says
about a recipe's name and its absence both matter.
"""
from __future__ import annotations

import json
from argparse import Namespace

import pytest

from thenoise.store.models_cli import run_models

from conftest import recipe_file


def _args(tmp_path, action="list", name="", as_json=False, **over) -> Namespace:
    base = dict(action=action, name=name, json=as_json,
                recipe_dir=[str(tmp_path)], store_dir=str(tmp_path / "store"))
    base.update(over)
    return Namespace(**base)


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

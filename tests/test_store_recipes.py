"""Recipes: the grammar of a checkpoint value, the role table, and the index."""
from __future__ import annotations

import json
import logging
from argparse import Namespace
from pathlib import Path

import pytest

from thenoise.store.manager import missing_text, paths_of, presence
from thenoise.store.recipes import (ROLES, built_in_dir, component_of, component_role,
                                    flag_of, load_recipes, parse_recipe,
                                    role_label, spellings, wire_options)
from thenoise.upscale import UPSCALER_ROLE

from conftest import recipe_file


# ---------------------------------------------------------------- grammar


@pytest.mark.parametrize("value, repo, path", [
    ("org/repo:dit/main.safetensors", "org/repo", "dit/main.safetensors"),
    ("hf://org/repo:main.safetensors", "org/repo", "main.safetensors"),
])
def test_a_registry_checkpoint_names_its_repo_and_its_file(value, repo, path):
    component = component_of("main", value)
    assert (component.repo_id, component.path, component.local) == (repo, path, False)
    assert str(component) == value.removeprefix("hf://")


@pytest.mark.parametrize("value", [
    "/models/anima/dit.safetensors",               # rooted, as Lemonade reads it
    "\\models\\anima\\dit.safetensors",
    "C:/models/anima/dit.safetensors",             # a repo id's first segment is `org`
    "~/models/anima/dit.safetensors",              # expanded, and still a file
])
def test_a_rooted_value_is_a_file_that_is_already_here(value):
    component = component_of("vae", value)
    assert component.local and not component.path.startswith("~")


@pytest.mark.parametrize("value", [
    "org/repo",                     # a repository, not one file of it
    "norepo:file.safetensors",      # a self-managed tag's shape, which names nothing
    "org/repo:",                    # a repository and no file
    "models/anima/dit.safetensors", # a path nobody rooted
    "ms://org/repo:file.safetensors",
    "s3://bucket/key",
    "", "   ", None, 5, {"a": 1},
])
def test_a_value_that_names_no_checkpoint_is_refused(value):
    with pytest.raises(ValueError):
        component_of("dit", value)


# ---------------------------------------------------------------- roles


def test_the_recipe_word_for_the_latent_upscaler_becomes_the_internal_role():
    """The one rename a recipe needs beyond `main`, asserted against its definition."""
    assert component_role("spatial_upscaler") == UPSCALER_ROLE


@pytest.mark.parametrize("role", ["audio_vae", "text_projection"])
def test_every_other_component_role_is_already_the_internal_one(role):
    assert component_role(role) == role


def test_a_recipe_main_is_the_flag_dit():
    assert flag_of("main") == "dit"
    assert flag_of("text_encoder") == "text_encoder"


def test_every_role_has_a_flag_a_command_can_be_given():
    """The role table and the parser are one contract; this is where they meet.

    A flag in the words a command line uses, which is not the words the parser stores it
    under: attributes have underscores.
    """
    from argparse import ArgumentParser

    from thenoise.cli import (_add_av_components, _add_dit_low, _add_mesh_components,
                              _add_model_paths, build_parser)

    parser = ArgumentParser()
    _add_model_paths(parser, required=False)
    _add_dit_low(parser)
    _add_av_components(parser)
    _add_mesh_components(parser)
    declared = parser.format_help()
    assert all(role_label(role) in declared for role in ROLES), [
        role_label(role) for role in ROLES if role_label(role) not in declared]

    served = vars(build_parser().parse_args(["serve"]))
    assert all(flag_of(role) in served for role in ROLES), [
        flag_of(role) for role in ROLES if flag_of(role) not in served]


# ---------------------------------------------------------------- parsing


def test_a_recipe_of_ours_is_read_in_full(tmp_path):
    path = recipe_file(tmp_path, "user.Test", labels=["custom", "video"], size=9.5,
                       recipe_options={"steps": 4, "video_frames": 33})
    recipe = parse_recipe(path)
    assert recipe.name == "user.Test"
    assert recipe.family == "family"
    assert recipe.size == 9.5
    assert recipe.medium_hint == "video"
    assert recipe.options == {"steps": 4, "video_frames": 33}
    assert set(recipe.components) == {"main", "vae"}


def test_a_recipe_for_another_backend_is_left_alone(tmp_path, caplog,
                                                  no_shipped_recipes):
    """A directory of everyone's recipes reads without a warning per foreign file."""
    recipe_file(tmp_path, "user.Foreign", recipe="sdcpp")
    with caplog.at_level(logging.WARNING):
        index = load_recipes([str(tmp_path)])
    assert index.recipes == ()
    assert caplog.text == ""


def test_a_role_no_model_reads_refuses_the_recipe(tmp_path):
    path = recipe_file(tmp_path, "user.Test",
                       checkpoints={"main": "org/repo:m.safetensors",
                                    "mmproj": "org/repo:misc.safetensors"})
    with pytest.raises(ValueError, match="mmproj"):
        parse_recipe(path)


def test_a_recipe_without_a_diT_refuses_itself(tmp_path):
    path = recipe_file(tmp_path, "user.Test",
                       checkpoints={"vae": "org/repo:vae.safetensors"})
    with pytest.raises(ValueError, match="main"):
        parse_recipe(path)


def test_a_registry_we_do_not_have_refuses_the_recipe(tmp_path):
    path = recipe_file(tmp_path, "user.Test", source="modelscope")
    with pytest.raises(ValueError, match="modelscope"):
        parse_recipe(path)


def test_our_own_broken_recipe_is_reported_and_the_rest_survive(tmp_path, caplog,
                                                               no_shipped_recipes):
    broken = recipe_file(tmp_path, "user.Broken",
                         checkpoints={"main": "just-a-path", "vae": "org/repo:v.safetensors"})
    recipe_file(tmp_path, "user.Good")
    with caplog.at_level(logging.WARNING):
        index = load_recipes([str(tmp_path)])
    assert [one.name for one in index.recipes] == ["user.Good"]
    assert broken.name in caplog.text and "--dit" in caplog.text


def test_the_recipe_file_stem_is_a_name_too(tmp_path, no_shipped_recipes):
    """A file called `Test.json` may hold `user.Test-1.1`; a reader types the word they
    typed at the file."""
    recipe_file(tmp_path, "user.Test-1.1", stem="Test")
    index = load_recipes([str(tmp_path)])
    assert index.get("user.TEST-1.1").name == "user.Test-1.1"
    assert index.get("test").name == "user.Test-1.1"


def test_a_name_that_answers_to_nothing_says_what_was_close(tmp_path, no_shipped_recipes):
    """The suggestion is the name a listing shows, not the one inside the file."""
    recipe_file(tmp_path, "user.Test-1.2")
    with pytest.raises(ValueError, match="Test-1.2") as refused:
        load_recipes([str(tmp_path)]).get("Test")
    assert "user." not in str(refused.value)


def test_an_earlier_directory_replaces_a_later_one_of_the_same_name(tmp_path,
                                                                    no_shipped_recipes):
    first = recipe_file(tmp_path / "first", "user.Same")
    recipe_file(tmp_path / "second", "user.Same")
    index = load_recipes([str(tmp_path / "first"), str(tmp_path / "second")])
    assert [one.source for one in index.recipes] == [first]
    assert index.get("user.Same").source == first


def test_the_shipped_recipes_are_found_beside_the_package():
    """A checkout needs no --recipe-dir; an install that has none says so when asked."""
    found = built_in_dir()
    assert found is not None and found.name == "recipes"
    assert list(found.rglob("*.json"))


@pytest.mark.parametrize("layout", ["posix", "windows"])
def test_a_bundle_finds_the_recipes_beside_its_own_root(tmp_path, layout):
    """The build scripts copy ``recipes/`` to the bundle root; the interpreter is where
    each platform puts it, and both depths are what the bundle root is."""
    bundle = tmp_path / "thenoise"
    if layout == "posix":
        package = bundle / "lib" / "python3.12" / "site-packages" / "thenoise" / "store"
        interpreter = bundle / "bin" / "python3"
    else:
        package = bundle / "Lib" / "site-packages" / "thenoise" / "store"
        interpreter = bundle / "python.exe"
    (package / "__init__.py").parent.mkdir(parents=True)
    (bundle / "recipes").mkdir(parents=True)

    assert built_in_dir(package / "recipes.py", interpreter) == bundle / "recipes"


@pytest.mark.parametrize("name", ["recipes", "pools"])
def test_a_wheel_finds_the_set_inside_its_package(tmp_path, name):
    """In a venv the interpreter resolves to a Python outside it, so nothing beside the
    interpreter can be the wheel's."""
    package = tmp_path / "venv" / "lib" / "python3.12" / "site-packages" / "thenoise"
    (package / "store").mkdir(parents=True)
    (package / name).mkdir()

    found = built_in_dir(package / "store" / "recipes.py",
                         tmp_path / "cpython" / "bin" / "python3", name)
    assert found == package / name


def test_a_bundle_with_no_recipes_answers_none(tmp_path):
    """An install without them is not an error until somebody asks for a recipe."""
    package = tmp_path / "site-packages" / "thenoise" / "store" / "recipes.py"
    package.parent.mkdir(parents=True)
    assert built_in_dir(package, tmp_path / "python") is None


# ---------------------------------------------------------------- resolving


@pytest.fixture
def local_recipe(tmp_path):
    """A recipe whose files are plain files, so the store is not involved."""
    roles = ("main", "vae", "text_encoder", "spatial_upscaler")
    files = {role: tmp_path / f"{role}.safetensors" for role in roles}
    for file in files.values():
        file.write_bytes(b"x")
    recipe_file(tmp_path, "user.Local",
                checkpoints={role: str(one) for role, one in files.items()})
    return files


def _args(**over) -> Namespace:
    base = dict(recipe="", recipe_dir=[], store_dir="", dit="", vae="", text_encoder="",
                dit_low="", audio_vae="", spatial_upscaler="", text_projection="",
                lora_dir="")
    base.update(over)
    return Namespace(**base)


def test_a_recipe_of_local_files_becomes_the_paths_a_load_wants(local_recipe, tmp_path):
    paths = paths_of(_args(recipe="user.Local", recipe_dir=[str(tmp_path)]))
    assert paths.dit_path == str(local_recipe["main"])
    assert paths.vae_path == str(local_recipe["vae"])
    assert paths.text_encoder_path == str(local_recipe["text_encoder"])
    assert paths.extra_paths == {UPSCALER_ROLE: str(local_recipe["spatial_upscaler"])}


def test_a_shape_recipe_hands_its_codecs_to_the_adapter_under_the_recipe_words(tmp_path):
    """Roles that need no rename still have to survive the trip: only the one role that is
    renamed is covered elsewhere, so an extras filter narrowed by hand drops these quietly."""
    files = {role: tmp_path / f"{role}.safetensors"
             for role in ("main", "clip_vision", "shape_vae", "texture_vae")}
    for one in files.values():
        one.write_bytes(b"x")
    recipe_file(tmp_path, "user.Shape", checkpoints={role: str(one)
                                                     for role, one in files.items()})
    paths = paths_of(_args(recipe="user.Shape", recipe_dir=[str(tmp_path)]))
    assert paths.dit_path == str(files["main"])
    assert paths.extra_paths == {role: str(files[role])
                                 for role in ("clip_vision", "shape_vae", "texture_vae")}


def test_a_flag_replaces_the_recipe_file_for_its_role(local_recipe, tmp_path):
    paths = paths_of(_args(recipe="user.Local", recipe_dir=[str(tmp_path)],
                           vae="/elsewhere/vae.safetensors"))
    assert paths.dit_path == str(tmp_path / "main.safetensors")
    assert paths.vae_path == "/elsewhere/vae.safetensors"


def test_a_command_that_names_no_recipe_loads_what_its_flags_named():
    paths = paths_of(_args(dit="/m/d.safetensors", vae="/m/v.safetensors",
                           audio_vae="/m/a.safetensors"))
    assert paths.dit_path == "/m/d.safetensors"
    assert paths.extra_paths == {"audio_vae": "/m/a.safetensors"}


def test_files_that_are_not_there_are_named_by_flag_repo_and_path(tmp_path):
    recipe_file(tmp_path, "user.Gone", checkpoints={
        "main": "org/repo:dit/main.safetensors",
        "vae": "/nowhere/vae.safetensors"})
    with pytest.raises(ValueError) as refused:
        paths_of(_args(recipe="user.Gone", recipe_dir=[str(tmp_path)],
                       store_dir=str(tmp_path / "store")))
    message = refused.value.args[0]
    assert "Gone" in message
    assert "--dit" in message and "org/repo:dit/main.safetensors" in message
    assert "--vae" in message and "/nowhere/vae.safetensors" in message
    assert "store" in message


def test_a_flag_supplying_what_the_store_lacks_completes_the_recipe(tmp_path):
    recipe_file(tmp_path, "user.Half")              # neither file is in the store
    given = tmp_path / "given.safetensors"
    given.write_bytes(b"x")
    paths = paths_of(_args(recipe="user.Half", recipe_dir=[str(tmp_path)],
                           store_dir=str(tmp_path / "empty"),
                           dit=str(given), vae=str(given)))
    assert (paths.dit_path, paths.vae_path) == (str(given), str(given))


def test_the_missing_report_counts_and_points_at_the_store(tmp_path):
    recipe_file(tmp_path, "user.Gone")
    result = presence(load_recipes([str(tmp_path)]).get("user.Gone"),
                      tmp_path / "empty")
    text = missing_text(result.recipe, result.missing, tmp_path / "empty")
    assert "2 of 2" in text and str(tmp_path / "empty") in text
    assert not result.complete


def test_a_file_a_flag_supplies_is_not_reported_as_missing(tmp_path):
    """The count is about this load, not about the store."""
    recipe_file(tmp_path, "user.Gone", checkpoints={
        "main": "org/repo:dit/main.safetensors",
        "vae": "org/repo:vae/vae.safetensors"})
    here = tmp_path / "mine.safetensors"
    here.write_bytes(b"x")
    with pytest.raises(ValueError) as refused:
        paths_of(_args(recipe="user.Gone", recipe_dir=[str(tmp_path)],
                       store_dir=str(tmp_path / "empty"), vae=str(here)))
    message = refused.value.args[0]
    assert "1 of 2" in message
    assert "org/repo:dit/main.safetensors" in message
    assert "org/repo:vae/vae.safetensors" not in message


# ---------------------------------------------------------------- names


def test_a_namespace_is_left_off_the_name_and_may_be_left_off_the_query(
        tmp_path, no_shipped_recipes):
    """`user.` says who added a model, which is nothing about loading it."""
    recipe_file(tmp_path, "user.Anima-Base")
    index = load_recipes([str(tmp_path)])
    assert index.get("Anima-Base") is index.get("user.Anima-Base")
    assert index.get("ANIMA-BASE").name == "user.Anima-Base"
    assert index.known_names == ("Anima-Base",)


@pytest.mark.parametrize("prefix", ["builtin.", "extra."])
def test_the_other_namespaces_are_theirs_too(prefix, tmp_path, no_shipped_recipes):
    recipe_file(tmp_path, f"{prefix}Anima-Base", stem="Anima-Base")
    index = load_recipes([str(tmp_path)])
    assert index.get("Anima-Base").name == f"{prefix}Anima-Base"


@pytest.mark.parametrize("name", ["foo.Anima-Base", "local.Anima-Base"])
def test_a_word_before_a_dot_that_is_not_a_namespace_is_part_of_the_name(
        name, tmp_path, no_shipped_recipes):
    recipe_file(tmp_path, "user.Anima-Base")
    with pytest.raises(ValueError):
        load_recipes([str(tmp_path)]).get(name)


def test_a_bare_name_two_recipes_share_names_both_and_picks_neither(tmp_path,
                                                                    no_shipped_recipes):
    """`user.Anima` and `builtin.Anima` are two models; one winning a coin toss is worse
    than a refusal that says which two."""
    recipe_file(tmp_path, "user.Hmm", stem="HmmUser")
    recipe_file(tmp_path, "builtin.Hmm", stem="HmmBuiltin")
    index = load_recipes([str(tmp_path)])
    assert index.get("user.Hmm").source.name == "HmmUser.json"
    assert index.get("builtin.Hmm").source.name == "HmmBuiltin.json"
    with pytest.raises(ValueError, match="more than one recipe") as refused:
        index.get("Hmm")
    assert "user.Hmm" in str(refused.value) and "builtin.Hmm" in str(refused.value)


# ---------------------------------------------------------------- the names one answers to


def test_a_recipes_options_are_reported_in_the_names_a_request_sends():
    """The two renames are Lemonade's, not ours; every other key passes through by its own
    name, known to an engine or not (decision 10)."""
    assert wire_options({"steps": 8, "cfg_scale": 1.0, "video_frames": 81,
                         "optimizations": ["sparse_attention"]}) == {
        "steps": 8, "guidance_scale": 1.0, "frames": 81,
        "optimizations": ["sparse_attention"]}


def test_a_recipe_is_answered_to_by_every_name_it_is_filed_under(tmp_path,
                                                                 no_shipped_recipes):
    """The listing's name, the file's own name and the qualified one are one recipe: an
    index that knew only one of them would refuse the other two callers."""
    recipe_file(tmp_path, "user.Anima-Base", stem="AnimaBase")
    index = load_recipes([str(tmp_path)])
    recipe = index.get("Anima-Base")
    assert spellings(recipe) == ("user.Anima-Base", "Anima-Base", "AnimaBase")
    for name in spellings(recipe):
        assert index.get(name) is recipe

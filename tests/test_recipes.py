"""The recipes this repository ships, as one set.

Each file is checked by ``parse_recipe`` when it is read; what only the set can say is
said here — that none of them was left out, that no two answer to the same name, and
that every role they use is one the engine has a place for. A recipe that loads is not
the same thing as a recipe that is consistent with its neighbours.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from thenoise.store.recipes import ROLES, built_in_dir, load_recipes, without_prefix

SHIPPED = Path(__file__).resolve().parents[1] / "recipes"


@pytest.fixture(scope="module")
def index():
    return load_recipes([str(SHIPPED)])


def test_the_shipped_set_is_found_without_being_named():
    """A checkout needs no ``--recipe-dir``, which is why ``serve --recipe`` works here.

    The portable bundle's guess is the interpreter's own directory, so a venv that
    happens to hold a ``recipes/`` must not win over the checkout's.
    """
    assert built_in_dir() == SHIPPED


def test_every_file_in_the_set_is_read(index):
    """A refused file would be logged and silently missing from ``models list``."""
    files = sorted(SHIPPED.rglob("*.json"))
    assert files and len(index.recipes) == len(files)
    assert [one.source for one in index.recipes] == files


def test_no_two_recipes_answer_to_the_same_name(index):
    names = [one.name.lower() for one in index.recipes]
    assert len(names) == len(set(names))
    stems = [one.alias.lower() for one in index.recipes]
    assert len(stems) == len(set(stems)), "two files share a stem, so one shadows the other"


def test_every_recipe_starts_from_its_diT(index):
    assert [one.name for one in index.recipes if "main" not in one.components] == []


def test_every_recipe_says_what_registry_it_needs_and_what_family_it_is_in(index):
    """The family is the directory a recipe sits in, and is what a listing groups by.

    The registry is one answer for the whole set today: a file naming another is refused
    at parse time, so nothing here can ask for a download we cannot do.
    """
    assert [one.name for one in index.recipes if not one.family] == []
    assert {one.registry for one in index.recipes} == {"huggingface"}


def test_no_recipe_names_a_role_the_engine_does_not_read(index):
    used = {role for one in index.recipes for role in one.components}
    assert used <= set(ROLES), sorted(used - set(ROLES))


def test_no_recipe_holds_a_checkpoint_the_others_cannot_find(index):
    """Every shipped value is a repository and a file, not somebody's local path."""
    assert [str(one) for recipe in index.recipes for one in recipe.components.values()
            if one.local] == []


def test_every_recipe_states_a_size(index):
    """The listing is sorted and read by people deciding whether to fetch it."""
    assert [one.name for one in index.recipes if one.size <= 0] == []


def test_the_medium_of_a_recipe_is_one_the_engine_serves(index):
    assert {one.medium_hint for one in index.recipes} <= {"image", "video", "mesh"}


def test_a_medium_hint_comes_from_a_label_anyone_can_write(index):
    """The mesh models are labelled ``3d``, the video ones ``video``; the rest default.

    Asked per family directory, which is where a recipe is filed and does not move when
    upstream ships a new version of one of them.
    """
    hints = {}
    for one in index.recipes:
        hints.setdefault(Path(one.source).parent.name, set()).add(one.medium_hint)
    assert hints["hunyuan3d2.1"] == {"mesh"}
    assert hints["h3video"] == {"video"}
    assert hints["anima"] == {"image"}


def test_every_recipe_is_reachable_by_the_name_its_file_is_called(index):
    """`Krea-2.json` answers to `Krea-2` as well as to `user.Krea-2`."""
    for recipe in index.recipes:
        assert index.get(recipe.alias).name == recipe.name


def test_every_way_a_reader_could_type_a_name_answers(index):
    """Bare, lower-cased, or the file's own stem — the spellings that must keep answering
    however a recipe is versioned, so none of them is written out here."""
    for recipe in index.recipes:
        bare = without_prefix(recipe.name)
        for typed in (recipe.name, bare, bare.lower(), recipe.alias, recipe.alias.lower()):
            assert index.get(typed).name == recipe.name, typed

"""The store: a Hugging Face hub cache, read the way ``huggingface_hub`` reads it.

The layout here is written by hand, not by the library, because the point is that a
cache written by something else entirely — Lemonade's downloader — resolves. Both the
library's symlink-into-``blobs/`` and a plain file in the snapshot appear.
"""
from __future__ import annotations

import pytest
from pathlib import Path

from huggingface_hub import constants, scan_cache_dir

from thenoise.store.hub import EXTRAS, cache_root, extras_dir, resolve
from thenoise.store.recipes import component_of

from conftest import hub_file


# ---------------------------------------------------------------- the root


def test_the_root_is_the_hubs_own_answer():
    """Not a thenoise default of our own: the one place every downloader agrees."""
    assert cache_root("") == Path(constants.HF_HUB_CACHE)


def test_a_store_named_on_the_command_line_wins():
    assert cache_root("/mnt/models") == Path("/mnt/models")
    assert cache_root("~/models") == Path.home() / "models"


def test_a_relatively_named_store_is_still_an_absolute_place(tmp_path, monkeypatch):
    """A load path is handed on to other code and other processes; cwd is not one of
    the things it should depend on."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hub").mkdir()
    assert cache_root("hub") == tmp_path / "hub"


# ---------------------------------------------------------------- the pools


@pytest.mark.parametrize("pool", ["controlmaps", "upscalers", "loras"])
def test_a_pool_of_checkpoints_no_recipe_names_lives_under_the_store(pool, tmp_path):
    """These sit under the store, next to the hub cache's own directories, so one
    ``--store-dir`` or one container volume covers them too."""
    assert extras_dir(pool, str(tmp_path)) == tmp_path / EXTRAS / pool


def test_a_pool_follows_the_hubs_root_when_no_store_is_named():
    assert extras_dir("loras") == Path(constants.HF_HUB_CACHE) / EXTRAS / "loras"


def test_the_store_cannot_see_the_pools(tmp_path):
    """``models rm`` deletes whatever ``scan_cache_dir`` reports, so a pool must never
    appear in that answer: removing the files of one recipe must not be able to take a
    directory the user filled by hand with them."""
    (tmp_path / EXTRAS / "controlmaps" / "depth_anything_v2_small").mkdir(parents=True)
    hub_file(tmp_path, "org/repo", "main.safetensors")
    assert {one.repo_id for one in scan_cache_dir(str(tmp_path)).repos} == {"org/repo"}


# ---------------------------------------------------------------- resolution


def test_a_file_in_the_store_resolves(tmp_path):
    found = hub_file(tmp_path, "org/repo", "split_files/vae/codec.safetensors")
    component = component_of("vae", "org/repo:split_files/vae/codec.safetensors")
    assert resolve(component, tmp_path) == str(found)


def test_a_relatively_named_store_resolves_to_a_file_that_opens(tmp_path, monkeypatch):
    hub_file(tmp_path, "org/repo", "main.safetensors")
    monkeypatch.chdir(tmp_path)
    found = Path(resolve(component_of("main", "org/repo:main.safetensors"),
                         cache_root(".")))
    assert found.is_file() and found.is_absolute()
    assert found.name == "main.safetensors"


def test_a_cache_written_by_lemonade_resolves(tmp_path):
    """The other layout the store is found in, from ``/data/lemonade/.cache/huggingface``.

    Lemonade's downloader keeps no ``blobs/`` at all: the snapshot directory holds the
    file itself, and the repository directory carries a ``.lemonade_registry.json`` of its
    own. It resolves because ``try_to_load_from_cache`` asks only for
    ``snapshots/<refs/main>/<path>``, and does not care what else is in the way.
    """
    found = hub_file(tmp_path, "org/repo", "transformer.safetensors", linked=False)
    (tmp_path / "models--org--repo" / ".lemonade_registry.json").write_text("{}")
    assert not (tmp_path / "models--org--repo" / "blobs").exists()
    assert resolve(component_of("main", "org/repo:transformer.safetensors"),
                   tmp_path) == str(found)


def test_a_file_not_in_the_store_is_nobody_else_s_file(tmp_path):
    hub_file(tmp_path, "org/repo", "present.safetensors")
    assert resolve(component_of("vae", "org/repo:absent.safetensors"), tmp_path) is None


def test_a_repository_never_fetched_resolves_to_nothing(tmp_path):
    assert resolve(component_of("vae", "other/repo:x.safetensors"), tmp_path) is None


def test_a_local_file_resolves_only_if_it_is_actually_there(tmp_path):
    here = tmp_path / "dit.safetensors"
    here.write_bytes(b"x")
    assert resolve(component_of("main", str(here)), tmp_path) == str(here)
    assert resolve(component_of("main", str(tmp_path / "gone.safetensors")),
                   tmp_path) is None


def test_nothing_here_downloads(tmp_path, monkeypatch):
    """Offline is the whole point of this module: a miss is a miss, not a fetch.

    Guards the one swap that would be easy to make by mistake — ``hf_hub_download``,
    which would put a request in front of every component of every load.
    """
    from huggingface_hub import file_download

    def refuse(*args, **kwargs):
        raise AssertionError("the store must not download")

    monkeypatch.setattr(file_download, "hf_hub_download", refuse)
    assert resolve(component_of("vae", "org/repo:whatever.safetensors"), tmp_path) is None

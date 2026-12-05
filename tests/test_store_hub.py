"""The store: a Hugging Face hub cache, read the way ``huggingface_hub`` reads it.

The layout here is written by hand, not by the library, because the point is that a
cache written by something else entirely — Lemonade's downloader — resolves. Both the
library's symlink-into-``blobs/`` and a plain file in the snapshot appear.
"""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import constants

from thenoise.store.hub import cache_root, resolve
from thenoise.store.recipes import component_of

REVISION = "0123456789abcdef0123456789abcdef01234567"


def hub_file(root: Path, repo: str, path: str, *, linked: bool = True,
             revision: str = REVISION) -> Path:
    """One file in the store, as a downloader leaves it. Returns the snapshot path."""
    folder = root / f"models--{repo.replace('/', '--')}"
    target = folder / "snapshots" / revision / path
    target.parent.mkdir(parents=True, exist_ok=True)
    if linked:
        blob = folder / "blobs" / ("etag-of-" + path.replace("/", "-"))
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(b"weights")
        if not target.exists():
            os.symlink(os.path.relpath(blob, target.parent), target)
    else:
        target.write_bytes(b"weights")
    refs = folder / "refs" / "main"
    refs.parent.mkdir(parents=True, exist_ok=True)
    refs.write_text(revision)
    return target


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


def test_a_file_left_directly_in_a_snapshot_resolves(tmp_path):
    """Lemonade's own downloader writes snapshots without the blobs indirection."""
    found = hub_file(tmp_path, "org/repo", "transformer.safetensors", linked=False)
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

"""The store: a Hugging Face hub cache, read the way ``huggingface_hub`` reads it.

The layout here is written by hand, not by the library, because the point is that a
cache written by something else entirely — Lemonade's downloader — resolves. Both the
library's symlink-into-``blobs/`` and a plain file in the snapshot appear.
"""
from __future__ import annotations

import pytest
from pathlib import Path

from huggingface_hub import constants, errors as hub_errors, scan_cache_dir

from thenoise.store import hub as hub_module
from thenoise.store.hub import (GB, NAMESPACE, FetchError, Placement, cache_root,
                                fetch_tree, plan_tree, pool_dir, resolve)
from thenoise.store.recipes import component_of

from conftest import hub_file

#: A second revision of one repository: what an older download wrote its snapshot
#: under, before the repository moved on.
OLD = "f" * 40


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
    assert pool_dir(pool, str(tmp_path)) == tmp_path / NAMESPACE / pool


def test_a_pool_follows_the_hubs_root_when_no_store_is_named():
    assert pool_dir("loras") == Path(constants.HF_HUB_CACHE) / NAMESPACE / "loras"


def test_the_store_cannot_see_the_pools(tmp_path):
    """``models rm`` deletes whatever ``scan_cache_dir`` reports, so a pool must never
    appear in that answer: removing the files of one recipe must not be able to take a
    directory the user filled by hand with them."""
    (tmp_path / NAMESPACE / "controlmaps" / "depth_anything_v2_small").mkdir(parents=True)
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


def test_a_file_shared_with_an_older_download_of_one_repository_resolves(tmp_path):
    """``refs/main`` names the newest revision anything fetched, not the only one this
    machine holds. A second recipe from a repository that has moved on downloads its
    new files — which moves the ref — and the checkpoints it shares with the first
    recipe are still here, in the snapshot of the revision that arrived with them."""
    shared = hub_file(tmp_path, "org/repo", "umt5.safetensors", revision=OLD)
    current = hub_file(tmp_path, "org/repo", "moss.safetensors")   # the ref moves
    assert resolve(component_of("text_encoder", "org/repo:umt5.safetensors"),
                   tmp_path) == str(shared)
    assert resolve(component_of("main", "org/repo:moss.safetensors"), tmp_path) == str(current)


def test_two_snapshots_holding_one_path_resolve_to_the_newest(tmp_path):
    """A path carried across revisions has a different file behind it per revision;
    the copy written last is the closest the store can come to the revision a
    recipe left unspecified."""
    hub_file(tmp_path, "org/repo", "dit.safetensors", revision=OLD)
    newest = hub_file(tmp_path, "org/repo", "dit.safetensors", linked=False)
    (tmp_path / "models--org--repo" / "refs" / "main").write_text("0" * 40)
    assert resolve(component_of("main", "org/repo:dit.safetensors"), tmp_path) == str(newest)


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


# ------------------------------------------------- filling a pool of shared checkpoints

POOL = "org/depth-small"
MAPS = Path("depth_anything_v2_small")


def placed(path: str, into: Path, label: str = "small checkpoint") -> Placement:
    """One file of a pool: its place in the repository, and its place in the pool."""
    return Placement(component_of("depth", f"{POOL}:{path}"), into / MAPS / path, label)


@pytest.fixture
def registry(monkeypatch):
    from conftest import FakeHub

    fake = FakeHub({"config.json": 800, "model.safetensors": 3 * GB})
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    return fake


def test_a_pool_is_planned_file_by_file(tmp_path, registry):
    """A pool is not one download, and the plan says so per file — including that the one
    file already there costs nothing and asks the registry nothing."""
    into = tmp_path / NAMESPACE / "controlmaps"
    (into / MAPS).mkdir(parents=True)
    (into / MAPS / "config.json").write_bytes(b"x" * 800)

    todo = plan_tree([placed("config.json", into),
                      placed("model.safetensors", into)], into)

    assert [(one.placement.component.path, one.present, one.size) for one in
            todo.wanted] == [("config.json", True, 800),
                             ("model.safetensors", False, 3 * GB)]
    assert todo.bytes_needed == 3 * GB
    assert todo.fits
    assert registry.asked("config.json") == []


def test_the_hub_cache_answers_for_nothing_in_a_pool(tmp_path, registry):
    """The file a load will read is the one in the pool. A copy in ``models--*`` — which
    is where a recipe, or Lemonade, would have put it — is not it, and a plan that believed
    the cache would report a pool as full and leave the engine with nothing."""
    hub_file(tmp_path, POOL, "model.safetensors")
    into = tmp_path / NAMESPACE / "controlmaps"
    todo = plan_tree([placed("model.safetensors", into)], into)
    assert todo.wanted[0].present is False


def test_a_fetch_lands_where_the_entry_says(tmp_path, registry):
    """``local_dir``, deliberately: a pool is read by directory by code that knows nothing
    about the store, so ``models--org--depth-small`` would hide it."""
    into = tmp_path / NAMESPACE / "controlmaps"
    items = [placed("config.json", into), placed("model.safetensors", into)]
    written = fetch_tree(items, into, show=False)

    assert written == 800 + 3 * GB
    assert sorted(one.name for one in (into / MAPS).iterdir()) == [
        "config.json", "model.safetensors"]
    assert [kwargs.get("local_dir") for _, _, kwargs in registry.calls
            if not kwargs.get("dry_run")] == [str(into / MAPS)] * 2


def test_a_file_inside_the_repository_lands_where_the_entry_says(tmp_path, monkeypatch):
    """``local_dir`` is where the repository's root lands, not the file's own directory:
    the library re-creates the file's path underneath it, so ``esrgan/x`` asked for with
    ``local_dir`` of ``<pool>/esrgan`` would land one level too deep to be read."""
    from conftest import FakeHub

    net = "esrgan/4x-remacri.safetensors"
    monkeypatch.setattr(hub_module, "hf_hub_download", FakeHub({net: GB}))
    into = tmp_path / NAMESPACE / "upscalers"
    target = into / "esrgan" / "4x-remacri.safetensors"

    fetch_tree([Placement(component_of("esrgan", f"mikkoph/upscalers:{net}"), target)],
               into, show=False)

    assert target.is_file()
    assert not (into / "esrgan" / "esrgan").exists()


def test_a_pool_that_cannot_be_written_is_refused_before_anything_is_fetched(
        tmp_path, registry):
    """A read-only ``/models`` in a container is a way of running we support, so this is
    not an error to discover halfway through a download: the refusal comes before a single
    file is asked for."""
    into = tmp_path / NAMESPACE / "controlmaps"
    into.mkdir(parents=True)
    into.chmod(0o500)
    try:
        with pytest.raises(FetchError, match="cannot be written") as refused:
            fetch_tree([placed("model.safetensors", into)], into, show=False)
    finally:
        into.chmod(0o700)
    assert refused.value.kind == "read-only"
    assert registry.asked("model.safetensors") == ["dry"]


def test_a_refusal_calls_the_file_by_the_entry_it_belong_to(tmp_path, monkeypatch):
    """A pool's files are not roles: nothing typed ``--pose`` exists, so what a caller
    recognises is the entry the manifest named."""
    from conftest import FakeHub, hub_error

    monkeypatch.setattr(hub_module, "hf_hub_download", FakeHub(
        {"model.safetensors": GB}, raises={
            "model.safetensors": hub_error(hub_errors.RepositoryNotFoundError)}))
    into = tmp_path / NAMESPACE / "controlmaps"
    with pytest.raises(FetchError, match=r"no repository 'org/depth-small', for "
                                         r"org/depth-small:model\.safetensors "
                                         r"\(the pose checkpoint\)"):
        plan_tree([placed("model.safetensors", into, label="pose checkpoint")], into)

"""Fetching a recipe: what is asked for, what lands, every way a file can be absent.

The library call is stood in for, since the calls we make are the subject, but the
stand-in writes the real cache layout — so ``resolve`` stays the code under test.
"""
from __future__ import annotations

import os
import threading
from argparse import Namespace
from pathlib import Path

import pytest
from huggingface_hub import errors as hub_errors

from thenoise.store import hub as hub_module
from thenoise.store.hub import GB, FetchError, fetch, plan, resolve
from thenoise.store.manager import paths_of
from thenoise.store.recipes import component_of, load_recipes

from conftest import FakeHub, hub_error, hub_file, recipe_file

DIT = "dit/main.safetensors"
VAE = "vae/vae.safetensors"
SIZES = {DIT: 3 * GB, VAE: GB // 2}
#: The revision an earlier download of this repository wrote under, before it moved on.
OLD = "f" * 40


@pytest.fixture
def components():
    return {"main": component_of("main", f"org/repo:{DIT}"),
            "vae": component_of("vae", f"org/repo:{VAE}")}


@pytest.fixture
def store(tmp_path, monkeypatch):
    """An empty store, and a registry that knows both files and has neither cached."""
    root = tmp_path / "hub"
    fake = FakeHub(SIZES, missing=[DIT, VAE])
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    return root, fake


# ---------------------------------------------------------------- the plan


def test_the_plan_answers_size_and_whether_it_is_already_here(components, store):
    root, _ = store
    todo = plan(components, root)
    assert {one.component.path: (one.size, one.present) for one in todo.wanted} == {
        DIT: (3 * GB, False), VAE: (GB // 2, False)}
    assert todo.bytes_needed == 3 * GB + GB // 2
    assert todo.fits and todo.free > 0


def test_a_plan_asks_the_hub_cache_and_never_a_private_tree(components, store):
    """``local_dir=`` is what makes a download unshareable."""
    root, fake = store
    plan(components, root)
    assert len(fake.calls) == 2                      # one question per component
    for _, _, kwargs in fake.calls:
        assert kwargs["cache_dir"] == str(root)
        assert kwargs["dry_run"] is True
        assert "local_dir" not in kwargs


def test_what_the_store_has_is_not_asked_of_the_registry(tmp_path, monkeypatch):
    """A cache written without ``blobs/``, Lemonade's shape, is here — and here costs no
    request."""
    root = tmp_path / "hub"
    hub_file(root, "org/repo", DIT, linked=False)
    fake = FakeHub(SIZES, missing=[VAE])
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    todo = plan({"main": component_of("main", f"org/repo:{DIT}"),
                 "vae": component_of("vae", f"org/repo:{VAE}")}, root)
    assert fake.asked(DIT) == [] and fake.asked(VAE) == ["dry"]
    assert todo.wanted[0].present and todo.wanted[0].size == Path(
        resolve(component_of("main", f"org/repo:{DIT}"), root)).stat().st_size
    assert [one.component.path for one in todo.needed] == [VAE]


def test_a_recipe_path_is_not_asked_of_any_registry(tmp_path, store):
    _, fake = store
    here = tmp_path / "built-locally.safetensors"
    here.write_bytes(b"x")
    todo = plan({"main": component_of("main", str(here))}, store[0])
    assert fake.calls == []
    assert todo.needed == () and todo.wanted[0].present and todo.wanted[0].size == 1


def test_a_path_a_recipe_names_that_is_not_here_is_stranded(tmp_path, store):
    """No registry holds it, so no download can help."""
    todo = plan({"main": component_of("main", "/nowhere/built-locally.safetensors")},
                store[0])
    assert [one.component.path for one in todo.stranded] == ["/nowhere/built-locally.safetensors"]


# ---------------------------------------------------------------- fetching


def test_fetch_writes_only_what_the_store_has_not_got(components, store):
    root, fake = store
    hub_file(root, "org/repo", VAE)                  # the codec is already here
    fake.missing = [DIT]
    files = fetch(components, root, show=False)

    assert fake.asked(VAE) == []                     # here, so never asked at all
    assert fake.asked(DIT) == ["dry", "fetch"]
    assert Path(files["main"]).is_file()
    assert Path(files["main"]).is_relative_to(root.resolve())
    assert files["vae"] == str(hub_file(root, "org/repo", VAE))


def test_files_shared_between_recipes_survive_the_repository_moving_on(tmp_path,
                                                                       monkeypatch):
    """Two recipes, one repository, a new commit between them. The fetch that
    completes the second moves ``refs/main`` to the revision it downloaded from, and
    the checkpoint shared with the first lives only in the snapshot of the revision
    it arrived with — so the fetch must not report a file it never moved as absent."""
    root = tmp_path / "hub"
    shared = hub_file(root, "org/repo", DIT, revision=OLD)
    fake = FakeHub(SIZES, missing=[VAE])
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    files = fetch({"main": component_of("main", f"org/repo:{DIT}"),
                   "vae": component_of("vae", f"org/repo:{VAE}")}, root, show=False)
    assert files["main"] == str(shared)
    assert Path(files["vae"]).is_file()
    assert fake.asked(DIT) == []                   # here all along, so never asked


def test_a_file_cached_without_a_snapshot_pointer_is_linked_not_reraised(tmp_path,
                                                                         monkeypatch):
    """A dry run answers *cached* from a blob or a shared-store entry — cross-repo
    deduplication leaves one of those with no pointer in this repository's snapshots,
    which is bytes a load cannot read. The fetch planned as nothing still has to
    finish the link, and finish it without a transfer."""
    root = tmp_path / "hub"
    fake = FakeHub(SIZES, missing=[])              # the bytes are all in the store
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    files = fetch({"main": component_of("main", f"org/repo:{DIT}"),
                   "vae": component_of("vae", f"org/repo:{VAE}")}, root, show=False)
    assert all(Path(one).is_file() for one in files.values())
    assert fake.asked(DIT) == ["dry", "fetch"]     # asked once for nothing, once to link


def test_a_pointer_whose_blob_was_pruned_is_made_whole(tmp_path, monkeypatch):
    """The other half of the same lie: a dry run asks only for the blob's name, and a
    pruned blob leaves the pointer dangling. The repair refetches the bytes behind
    the link the store already has."""
    root = tmp_path / "hub"
    here = hub_file(root, "org/repo", DIT)
    (root / "models--org--repo" / "blobs" / "etag-of-dit-main.safetensors").unlink()
    fake = FakeHub(SIZES, missing=[])
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    files = fetch({"main": component_of("main", f"org/repo:{DIT}")}, root, show=False)
    assert files["main"] == str(here) and here.is_file()


def test_progress_counts_the_bytes_of_one_file_at_a_time(components, store):
    """The numbers a bar is drawn from, and the sink a caller cancels with."""
    root, _ = store
    seen: dict[str, list[tuple[int, int]]] = {}
    fetch(components, root, show=False,
          on_progress=lambda done, total, one: seen.setdefault(one.path, [])
          .append((done, total)))

    assert seen[DIT][-1] == (SIZES[DIT], SIZES[DIT])
    assert seen[VAE][-1] == (SIZES[VAE], SIZES[VAE])
    assert len(seen[DIT]) > 1, "the sink should see chunks, not one call per file"
    assert all(done <= total for one in seen.values() for done, total in one)


def test_switching_the_display_off_leaves_the_counts_alone(components, store):
    """``tqdm`` stops counting when it is disabled; the numbers are not the display."""
    _, component = store, components["main"]
    seen = []
    bar = hub_module._bar(lambda done, total, one: seen.append((done, total)),
                          component, show=False)(desc="x", total=100, initial=10)
    assert bar.disable
    bar.update(40)
    assert seen == [(50, 100)]
    assert not hub_module._bar(None, component, show=True)(total=1).disable


def test_raising_from_the_progress_sink_cancels_that_file(components, store):
    root, _ = store

    def cancel(done, total, one):
        if done >= total // 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        fetch(components, root, show=False, on_progress=cancel)

    assert resolve(components["main"], root) is None
    scratch = list((root / "models--org--repo" / "blobs").glob("*.incomplete"))
    assert scratch, "the aborted transfer should have left its scratch file"


def test_a_raise_on_the_reporters_thread_buys_an_abort(components):
    """Xet reports progress on its own thread, where a raise aborts nothing and only
    prints; from there the bar trades the raise for the abort the transfer cannot
    ignore, and goes quiet instead of echoing the cancellation every report."""
    heard = []

    def cancelled(done, total, one):
        raise KeyboardInterrupt

    bar = hub_module._bar(cancelled, components["main"], show=False,
                          cancel=lambda: heard.append(True))(total=100)
    outcome = []

    def report():
        try:
            bar.update(40)
        except BaseException as problem:
            outcome.append(problem)

    reporter = threading.Thread(target=report)
    reporter.start()
    reporter.join(5)
    assert outcome == [], "the reporting thread should not die on the raise"
    assert heard == [True]

    bar.update(10)
    assert heard == [True], "once asked, the bar stops relaying and re-asking"


def test_the_watch_stops_the_transfer_only_while_it_lives(monkeypatch):
    pulled = []
    monkeypatch.setattr(hub_module, "abort_xet_session", lambda: pulled.append(True))

    finished = hub_module._AbortWatch()
    finished.start()
    finished.finish()
    finished.join(5)
    assert pulled == [], "a transfer that finished on its own needs nothing aborted"

    canceled = hub_module._AbortWatch()
    canceled.start()
    canceled.cancel()
    canceled.join(5)
    assert pulled == [True], "a canceled transfer is stopped by aborting the session"


def test_a_full_store_is_refused_before_anything_is_written(components, store, monkeypatch):
    root, fake = store
    monkeypatch.setattr(hub_module, "free_space", lambda _: 3 * GB)   # no headroom
    with pytest.raises(FetchError) as refused:
        fetch(components, root, show=False)
    assert refused.value.kind == "no-space"
    assert "3.50 GB" in str(refused.value) and "3.00 GB free" in str(refused.value)
    assert str(root) not in str(refused.value)
    assert fake.asked(DIT) == ["dry"]               # sized, never fetched


@pytest.fixture
def unwritable(tmp_path):
    """A store the test may make read-only, left deletable for the run's teardown."""
    root = tmp_path / "hub"
    root.mkdir()
    yield root
    for folder, _, _ in os.walk(root):
        os.chmod(folder, 0o700)


@pytest.mark.parametrize("present", [False, True])
def test_a_store_that_cannot_be_written_is_refused_only_when_it_would_have_to_be(
        components, unwritable, monkeypatch, present):
    """A read-only mount is how a shared store is served: a recipe that is already whole
    is served from it, and only a fetch into it is refused — before any bytes move."""
    if os.geteuid() == 0:
        pytest.skip("root is not refused by a file's permissions")
    fake = FakeHub(SIZES, missing=[] if present else [DIT, VAE])
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    if present:
        for one in (DIT, VAE):
            hub_file(unwritable, "org/repo", one)
    unwritable.chmod(0o500)

    if present:
        files = fetch(components, unwritable, show=False)
        assert Path(files["vae"]).is_file()
        assert fake.calls == []
        return
    with pytest.raises(FetchError) as refused:
        fetch(components, unwritable, show=False)
    assert refused.value.kind == "read-only"
    assert "served from" in str(refused.value)
    assert fake.asked(DIT) == ["dry"]          # sized, never fetched


def test_a_recipe_path_that_is_not_here_refuses_the_download(tmp_path, store):
    _, fake = store
    components = {"main": component_of("main", str(tmp_path / "gone.safetensors"))}
    with pytest.raises(FetchError) as refused:
        fetch(components, store[0], show=False)
    assert refused.value.kind == "local-missing"
    assert "--dit" in str(refused.value) and "gone.safetensors" in str(refused.value)
    assert str(store[0]) not in str(refused.value)
    assert fake.calls == []


def test_a_download_that_did_not_land_is_refused_not_claimed(components, store, monkeypatch):
    """The last word is the offline lookup, not the library's return value."""
    root, fake = store
    monkeypatch.setattr("conftest.hub_file", lambda *a, **kw: None)
    with pytest.raises(FetchError) as refused:
        fetch(components, root, show=False)
    assert refused.value.kind == "not-found"
    assert "--dit" in str(refused.value) and "--vae" in str(refused.value)
    assert str(root) not in str(refused.value)


def test_a_fetched_recipe_loads_with_nothing_but_its_name(tmp_path, monkeypatch):
    """The point of the fetch: the next load needs no new flag."""
    root = tmp_path / "hub"
    recipe_file(tmp_path, "user.Test")
    monkeypatch.setattr(hub_module, "hf_hub_download",
                        FakeHub(SIZES, missing=[DIT, VAE]))
    args = Namespace(recipe="Test", recipe_dir=[str(tmp_path)], store_dir=str(root),
                     dit="", vae="", text_encoder="", dit_low="", audio_vae="",
                     spatial_upscaler="", text_projection="", lora_dir="")
    with pytest.raises(ValueError):
        paths_of(args)                               # nothing here yet

    recipe = load_recipes([str(tmp_path)]).get("Test")
    fetch(recipe.components, root, show=False)
    loaded = paths_of(args)
    assert Path(loaded.dit_path).is_file() and Path(loaded.vae_path).is_file()


# ---------------------------------------------------------------- what can go wrong


@pytest.mark.parametrize("kind, expected, in_text", [
    (hub_errors.GatedRepoError, "gated", "HF_TOKEN"),
    (hub_errors.RepositoryNotFoundError, "not-found", "no repository"),
    (hub_errors.HFValidationError, "not-found", "no repository"),
    (hub_errors.RevisionNotFoundError, "not-found", "revision"),
    (hub_errors.EntryNotFoundError, "not-found", "no file"),
    (hub_errors.RemoteEntryNotFoundError, "not-found", "no file"),
    (hub_errors.LocalEntryNotFoundError, "offline", "HF_HUB_OFFLINE"),
    (OSError("No space left on device"), "disk", "cannot be written"),
    (hub_errors.HfHubHTTPError, "registry", "refused"),
])
def test_every_registry_failure_names_its_repository_and_file(components, tmp_path,
                                                              monkeypatch, kind, expected,
                                                              in_text):
    root = tmp_path / "hub"
    monkeypatch.setattr(hub_module, "hf_hub_download",
                        FakeHub(SIZES, raises={DIT: hub_error(kind)}))
    with pytest.raises(FetchError) as refused:
        plan(components, root)
    message = str(refused.value)
    assert refused.value.kind == expected
    assert f"org/repo:{DIT}" in message and "--dit" in message
    assert in_text in message
    # These words reach a client too: which repository is the answer, where the store
    # lives on this machine is not.
    assert str(root) not in message


def test_an_unexpected_failure_is_not_made_to_look_like_a_missing_file(components, tmp_path,
                                                                       monkeypatch):
    """A bug stays a bug: swallowing it into a refusal would send the user to the hub."""
    root = tmp_path / "hub"
    monkeypatch.setattr(hub_module, "hf_hub_download",
                        FakeHub(SIZES, raises={DIT: ZeroDivisionError("ours")}))
    with pytest.raises(ZeroDivisionError):
        plan(components, root)

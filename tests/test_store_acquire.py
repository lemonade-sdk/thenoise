"""`acquire` as the layer a front end calls: the facts a report is made of, and the `kind`
each refusal carries. The behaviour itself is covered through `models_cli` in
`test_store_pools_cli.py`; what matters here is that a caller which prints nothing gets the
same answers, in a shape it can serialise.
"""

from pathlib import Path

import pytest

from thenoise.store import acquire, hub as hub_module
from thenoise.store.hub import GB, FetchError, pool_dir
from thenoise.store.pools import read_pool

from conftest import POOL_FILES, FakeHub, pool_manifest

SIZES = {"config.json": 800, "model.safetensors": 2 * GB}


@pytest.fixture
def pool(shipped_pools):
    return read_pool(pool_manifest(shipped_pools))


@pytest.fixture
def empty(shipped_pools):
    """A pool that exists and ships nothing, which is how LoRAs are reserved."""
    return read_pool(pool_manifest(shipped_pools, name="loras", entries=[]))


@pytest.fixture
def registry(shipped_pools, monkeypatch):
    fake = FakeHub(SIZES, missing=POOL_FILES)
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    return fake


def where(tmp_path, name: str = "controlmaps") -> Path:
    return pool_dir(name, str(tmp_path / "store"))


def fills(into: Path, **files: int) -> None:
    """A pool holding these paths at these sizes, as if they had been fetched."""
    for path, size in files.items():
        (into / path).parent.mkdir(parents=True, exist_ok=True)
        (into / path).write_bytes(b"x" * size)


# ------------------------------------------------------------------------- the refusals

def test_a_refusal_carries_a_kind_as_well_as_a_sentence(pool, empty):
    """The `kind` is what a transport turns into a status code, so it is part of the
    contract rather than a detail of the wording."""
    for asked, target, kind in (("nope", pool, "no-entry"), ("", empty, "empty-pool")):
        with pytest.raises(FetchError) as refused:
            acquire.entries_of(target, asked)
        assert refused.value.kind == kind


def test_an_empty_pool_can_still_be_described(empty, tmp_path):
    """Showing a pool reads its manifest rather than a variant, so an empty one is a full
    answer there; only a fetch or a removal has nothing to do."""
    assert acquire.entries_of(empty, "", may_be_empty=True) == ()
    assert acquire.record(empty, where(tmp_path))["entries"] == []


def test_a_read_only_pool_refuses_a_removal_and_leaves_the_file(pool, tmp_path):
    into = where(tmp_path)
    fills(into, **{"vitpose/model.safetensors": 400})
    into.chmod(0o500)
    try:
        with pytest.raises(FetchError) as refused:
            acquire.remove(pool, acquire.entries_of(pool, "pose"), into)
    finally:
        into.chmod(0o700)
    assert refused.value.kind == "read-only"
    assert (into / "vitpose" / "model.safetensors").is_file()


# ------------------------------------------------------------------ plan, then transfer

def test_a_plan_names_every_file_and_touches_nothing(pool, tmp_path, registry):
    into = where(tmp_path)
    into.mkdir(parents=True)

    plan = acquire.plan(pool, acquire.entries_of(pool, "all"), into)

    assert [one.source for one in plan.files] == [
        # A source is the file inside its repository, which is not where the pool keeps it.
        "org/depth-small:config.json", "org/depth-small:model.safetensors",
        "org/vitpose:model.safetensors", "org/rtdetr:model.safetensors",
        "org/rtdetr-large:model.safetensors",
    ]
    assert plan.bytes_to_write == 4 * 2 * GB + 800
    assert list(into.iterdir()) == []


def test_the_plan_that_was_shown_is_the_plan_that_was_kept(pool, tmp_path, registry):
    """A caller that shows a plan and then fetches it must not ask the registry again: the
    second answer could differ from the promise, and the bytes would go anyway."""
    into = where(tmp_path)
    plan = acquire.plan(pool, acquire.entries_of(pool, "small"), into)
    dry = [one for one in registry.calls if one[2].get("dry_run")]

    written = acquire.fetch(pool, acquire.entries_of(pool, "small"), into, planned=plan)

    assert [one for one in registry.calls if one[2].get("dry_run")] == dry
    assert all(one.present for one in written.plan.files)
    assert not written.dry_run


def test_a_shared_checkpoint_is_fetched_once_and_removed_once(pool, tmp_path, registry):
    """`pose` and `pose-r50` read through one ViTPose. Asked for together it is one file;
    taken back with `all` it is deleted once, priced once, and the second look at the path
    does not trip over a directory it has already removed."""
    into = where(tmp_path)
    fills(into, **{"vitpose/model.safetensors": 400, "rtdetr/model.safetensors": 200,
                   "rtdetr_large/model.safetensors": 100})

    removed = acquire.remove(pool, acquire.entries_of(pool, "all"), into)

    assert [one.where for one in removed.going] == ["vitpose", "rtdetr", "rtdetr_large"]
    assert removed.bytes_freed == 700
    assert removed.absent == ("depth_small",)
    assert list(into.iterdir()) == []


def test_a_dry_run_reports_a_directory_it_cannot_write_rather_than_raising(pool,
                                                          tmp_path, registry):
    """A dry run is how someone learns the store is read-only, so the plan carries the
    sentence and the exit code stays the caller's to choose."""
    into = where(tmp_path)
    into.mkdir(parents=True)
    into.chmod(0o500)
    try:
        plan = acquire.plan(pool, acquire.entries_of(pool, "small"), into)
        result = acquire.fetch(pool, acquire.entries_of(pool, "small"), into,
                               planned=plan, dry_run=True)
    finally:
        into.chmod(0o700)

    assert "cannot be written" in plan.refusal
    assert result.dry_run and not any(one.present for one in result.plan.files)
    assert list(into.iterdir()) == []

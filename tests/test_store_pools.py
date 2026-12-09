"""The pool manifests: what a pool may declare, and what ``--variant`` answers to.

A manifest has one reader, ours, so each refusal is checked to be the one a person editing
``pools/`` would meet, naming the thing it objects to.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from thenoise.store.pools import (ALL, Checkpoint, Entry, Pool, get_pool, load_pools,
                                  pools_dir, read_pool)

from conftest import pool_manifest as manifest


def broken(tmp_path, mutate, name: str = "controlmaps") -> Path:
    """The valid manifest, with one thing about it wrong."""
    path = manifest(tmp_path, name)
    document = json.loads(path.read_text())
    mutate(document)
    path.write_text(json.dumps(document))
    return path


def test_a_manifest_says_where_each_file_lands(tmp_path):
    pool = read_pool(manifest(tmp_path))
    assert (pool.name, pool.source.name) == ("controlmaps", "controlmaps.json")
    assert pool.ids == ("small", "pose", "pose-r50")

    pose = pool.get("pose")[0]
    into = pool.directory("/store")
    assert into == Path("/store/thenoise/controlmaps")
    assert pose.paths(into) == (Path("/store/thenoise/controlmaps/vitpose/model.safetensors"),
                               Path("/store/thenoise/controlmaps/rtdetr/model.safetensors"))
    assert pose.size == pytest.approx(0.4)


@pytest.mark.parametrize("mutate", [
    lambda one: one.update(websites=["hf.co"]),                             # pool level
    lambda one: one["entries"][0].update(kind="depth"),                     # entry level
    lambda one: one["entries"][0]["checkpoints"][0].update(folder="depth"),  # checkpoint
])
def test_a_field_nobody_reads_is_refused(tmp_path, mutate):
    """``recipes/`` ignores what it does not know because Lemonade reads it too. Nothing
    else reads these, so an unrecognised field is a typo, and a typo is refused."""
    with pytest.raises(ValueError, match="unknown field"):
        read_pool(broken(tmp_path, mutate))


def test_the_same_entry_named_twice_is_refused(tmp_path):
    path = broken(tmp_path, lambda one: one["entries"].append(
        json.loads(json.dumps(one["entries"][0]))))
    with pytest.raises(ValueError, match="small.*there twice"):
        read_pool(path)


@pytest.mark.parametrize("mutate, complaint", [
    (lambda one: one["entries"][0]["checkpoints"][0].update(
        files=["../../etc/passwd"]), "inside the repository"),
    (lambda one: one["entries"][0]["checkpoints"][0].update(files=["/etc/passwd"]),
     "inside the repository"),
    (lambda one: one["entries"][0]["checkpoints"][0].update(directory="../loras"),
     "outside the pool"),
    (lambda one: one["entries"][0]["checkpoints"][0].update(directory="/tmp/maps"),
     "outside the pool"),
])
def test_a_path_that_leaves_the_pool_is_refused(tmp_path, mutate, complaint):
    """A manifest is data, and its paths are used to make directories: nothing in one may
    reach outside the pool it belongs to."""
    with pytest.raises(ValueError, match=complaint):
        read_pool(broken(tmp_path, mutate))


@pytest.mark.parametrize("ident, complaint", [
    ("depth/anything", "not a word to type"),
    ("depth anything", "not a word to type"),      # a listing of ids is comma-separated
    (ALL, "not a word to type"),                   # it already means everything
    ("", "no id"),
])
def test_an_entry_id_has_to_be_a_word_somebody_can_type(tmp_path, ident, complaint):
    """The id is what ``--variant`` is typed, and a directory is what it may become."""
    with pytest.raises(ValueError, match=complaint):
        read_pool(broken(tmp_path, lambda one: one["entries"][0].update(id=ident)))


@pytest.mark.parametrize("mutate", [
    lambda one: one["entries"][0]["checkpoints"][0].update(repo="orphan"),
    lambda one: one["entries"][0]["checkpoints"][0].update(files=[]),
    lambda one: one["entries"][0].update(checkpoints=[]),
    lambda one: one["entries"][0]["checkpoints"][0].update(size="a lot"),
    lambda one: one["entries"][0].update(default="yes"),
    lambda one: one.pop("entries"),
])
def test_a_manifest_that_could_not_be_act_on_is_refused(tmp_path, mutate):
    with pytest.raises(ValueError):
        read_pool(broken(tmp_path, mutate))


def test_a_pool_may_ship_no_entries(tmp_path):
    """A pool can exist with nothing to fetch by name — LoRAs arrive one file at a time —
    while a manifest that lost its ``entries`` field is a manifest with something missing."""
    assert read_pool(manifest(tmp_path, entries=[])).entries == ()
    with pytest.raises(ValueError, match="no entries field"):
        read_pool(broken(tmp_path, lambda one: one.pop("entries")))


def test_an_empty_pool_says_so_where_a_variant_would_be_answered(tmp_path):
    """`all` of nothing is still nothing, and a name gets the note that explains the pool."""
    pool = read_pool(manifest(tmp_path, entries=[]))
    assert pool.get("") == () and pool.get(ALL) == ()
    with pytest.raises(ValueError, match="no entries to name"):
        pool.get("anima")


def test_the_loras_pool_is_reserved_though_nothing_ships_in_it():
    """Its directory is where LoRAs are read from, so the pool exists to say so — and to
    keep the three of them one list rather than two and a special case."""
    from thenoise.runtime import Settings

    loras = {one.name: one for one in load_pools()}["loras"]
    assert loras.entries == () and loras.note
    assert str(loras.directory("/store")) == Settings(store_dir="/store").lora_dir


def test_a_manifest_is_not_silently_skipped(tmp_path):
    """These files ship with the engine: a broken one is a broken install, and a listing
    that quietly lost a pool would say there was nothing to fetch."""
    manifest(tmp_path, "upscalers")
    (tmp_path / "controlmaps.json").write_text("{not json")
    with pytest.raises(ValueError, match="not json|Expecting"):
        load_pools([tmp_path])


# ------------------------------------------------------------------ what a variant means


def test_a_variant_with_nothing_after_it_is_every_default(tmp_path):
    pool = read_pool(manifest(tmp_path))
    assert [one.id for one in pool.get("")] == ["small"]
    assert [one.id for one in pool.get("POSE")] == ["pose"]


def test_the_variant_all_takes_the_pool_entire(tmp_path):
    """Not the defaults, whatever a caller might read into the word: everything."""
    pool = read_pool(manifest(tmp_path))
    assert [one.id for one in pool.get(ALL)] == ["small", "pose", "pose-r50"]


def test_a_variant_that_is_nobody_lists_what_could_be_fetched(tmp_path):
    pool = read_pool(manifest(tmp_path))
    with pytest.raises(ValueError, match=r"controlmaps has no 'depth'; it has small, "
                                         r"pose, pose-r50, or all"):
        pool.get("depth")


def test_an_entry_is_here_only_with_every_file_of_it(tmp_path):
    """Pose is two checkpoints in two directories: half of it is not pose."""
    pool = read_pool(manifest(tmp_path))
    into = tmp_path / "thenoise" / "controlmaps"
    pose = pool.get("pose")[0]

    (into / "vitpose").mkdir(parents=True)
    (into / "vitpose" / "model.safetensors").write_bytes(b"x")
    assert pose.missing(into) == (into / "rtdetr" / "model.safetensors",)
    assert not pose.here(into)

    (into / "rtdetr").mkdir()
    (into / "rtdetr" / "model.safetensors").write_bytes(b"x")
    assert pose.here(into)

    (into / "rtdetr" / "model.safetensors").unlink()
    assert not pose.here(into)


# ------------------------------------------------------------------- the shipped manifests


def test_the_shipped_manifests_load_and_name_no_pool_the_engine_cannot_read():
    """A pool is a directory a manager reads, and there are exactly three of those. A new
    manifest would need its reader before it needs an entry."""
    from thenoise.runtime import Settings

    pools = load_pools()
    assert {one.name for one in pools} >= {"controlmaps", "upscalers"}
    settings = Settings(store_dir="/store")
    filled = {settings.controlmap_dir, settings.upscaler_dir, settings.lora_dir}
    assert all(str(one.directory("/store")) in filled for one in pools)


def test_the_shipped_entries_fetch_files_a_reader_would_find():
    """Every entry's files are the ones its pool's reader looks for: a control map is a
    directory with a config, an upscaler a loose safetensors."""
    pools = {one.name: one for one in load_pools()}

    for entry in pools["controlmaps"].entries:
        for part in entry.checkpoints:
            assert part.directory, entry.id
            assert "config.json" in part.files and "model.safetensors" in part.files
    for entry in pools["upscalers"].entries:
        for part in entry.checkpoints:
            assert not part.directory, entry.id
            assert all(one.endswith(".safetensors") for one in part.files)
            # A family folder from the repository, which the listing names with.
            assert all(len(Path(one).parts) == 2 for one in part.files), entry.id


def test_the_shipped_upscaler_defaults_are_the_two_official_nets():
    """The official Real-ESRGAN pair: the x2 for a cheap pass, the x4 for a face worth the
    wait. One download, and both scales are then on offer."""
    pools = {one.name: one for one in load_pools()}
    assert [one.id for one in pools["upscalers"].get("")] == ["2x-real-esrgan-plus",
                                                              "4x-real-esrgan-plus"]


def test_the_first_directory_to_name_a_pool_wins(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    manifest(tmp_path, "controlmaps")
    manifest(other, "controlmaps", note="the one I keep")
    pools = load_pools([other, tmp_path])
    assert [one for one in pools if one.name == "controlmaps"][0].note == "the one I keep"


def test_get_pool_names_what_was_there(tmp_path):
    manifest(tmp_path)
    pools = load_pools([tmp_path])
    assert get_pool("ControlMaps", pools).name == "controlmaps"
    with pytest.raises(ValueError, match="no pool 'loras'; there is none shipped here"):
        get_pool("loras", ())


# ---------------------------------------------------------------------------- the layout


@pytest.mark.parametrize("layout", ["posix", "windows"])
def test_a_bundle_finds_the_manifests_beside_its_own_root(tmp_path, layout):
    """``pools/`` is copied to the bundle root beside ``recipes/``, so it is found the same
    way — including that the bundle root is two depths up from the interpreter either way
    only by coincidence, and ``built_in_dir`` knows both."""
    bundle = tmp_path / "thenoise"
    if layout == "posix":
        package = bundle / "lib" / "python3.12" / "site-packages" / "thenoise" / "store"
        interpreter = bundle / "bin" / "python3"
    else:
        package = bundle / "Lib" / "site-packages" / "thenoise" / "store"
        interpreter = bundle / "python.exe"
    (package / "__init__.py").parent.mkdir(parents=True)
    (bundle / "pools").mkdir(parents=True)

    assert pools_dir(package / "pools.py", interpreter) == bundle / "pools"


def test_an_install_with_no_manifests_is_not_an_error(tmp_path):
    package = tmp_path / "site-packages" / "thenoise" / "store" / "pools.py"
    package.parent.mkdir(parents=True)
    assert pools_dir(package, tmp_path / "python") is None


def test_dataclasses_are_the_shape_the_manifest_promises():
    assert Checkpoint("org/r", ("m.safetensors",)).paths(Path("/p")) == (
        Path("/p/m.safetensors"),)
    entry = Entry(id="x", checkpoints=(Checkpoint("org/r", ("m.safetensors",), "x"),))
    assert entry.size == 0.0 and entry.here(Path("/nope")) is False
    assert Pool(name="p", source=Path("/p.json"), entries=(entry,)).ids == ("x",)

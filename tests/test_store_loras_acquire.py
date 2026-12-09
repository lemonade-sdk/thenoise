"""One LoRA in and one LoRA out, through `acquire`.

The interesting part is the rename: the library writes a file at its repository's own path,
and the pool keeps it under the name the engine offers. Everything else — presence, the
refusals, what a removal may touch — is checked where it happens, on the disk.
"""

from pathlib import Path

import pytest

from thenoise.store import acquire, hub as hub_module
from thenoise.store.hub import GB, FetchError, pool_dir

from conftest import FakeHub

#: What each repository holds, as the registry answers it.
HOLDINGS = {
    "org/root": ["README.md", "style.safetensors"],
    "org/nest": ["README.md", "loras/deep/style.safetensors"],
    "org/many": ["README.md", "loras/a.safetensors", "loras/b.safetensors",
                 "unet/model.safetensors"],
}

PATHS = ["style.safetensors", "loras/deep/style.safetensors", "loras/a.safetensors",
         "loras/b.safetensors", "unet/model.safetensors"]

SIZES = {one: 3 * GB for one in PATHS}


@pytest.fixture
def registry(monkeypatch):
    """A registry that answers both listings and transfers."""
    fake = FakeHub(SIZES, missing=PATHS)
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)

    def listed(repo, *, revision=None, **kwargs):
        fake.calls.append((repo, "LISTING:" + (revision or ""), kwargs))
        return HOLDINGS[repo]

    monkeypatch.setattr(hub_module, "list_repo_files", listed)
    return fake


def loras_at(tmp_path) -> Path:
    return pool_dir("loras", str(tmp_path / "store"))


def asked_of(registry, path: str, revision: str) -> bool:
    """Whether every call for ``path`` asked of ``revision``."""
    calls = [kwargs.get("revision") for _repo, one, kwargs in registry.calls
             if one == path]
    return bool(calls) and all(one in (revision, None) for one in calls)


def holds(into, **files: int) -> None:
    for where, size in files.items():
        (into / where).parent.mkdir(parents=True, exist_ok=True)
        (into / where).write_bytes(b"x" * size)


# ---------------------------------------------------------------------------- fetch_lora

def test_a_named_file_lands_under_its_own_name(tmp_path, registry):
    into = loras_at(tmp_path)
    result = acquire.fetch_lora("org/nest:loras/deep/style.safetensors", into)

    assert (into / "style.safetensors").is_file()
    assert not (into / "loras").exists(), "the repository's folders follow the file here"
    assert result.plan.files[0].source == "org/nest:loras/deep/style.safetensors"
    assert result.plan.files[0].repo == "org/nest"
    assert result.plan.files[0].present


def test_the_only_lora_of_a_repository_needs_no_path(tmp_path, registry):
    into = loras_at(tmp_path)
    acquire.fetch_lora("org/root", into)
    assert (into / "style.safetensors").is_file()


def test_as_and_into_choose_the_name(tmp_path, registry):
    into = loras_at(tmp_path)
    result = acquire.fetch_lora("org/nest:loras/deep/style.safetensors", into,
                                as_name="h3 turbo", sub="h3")
    assert (into / "h3" / "h3 turbo.safetensors").is_file()
    assert result.plan.pool == "loras"


def test_a_repository_of_several_loras_lands_nothing(tmp_path, registry):
    with pytest.raises(FetchError) as refused:
        acquire.fetch_lora("org/many", loras_at(tmp_path))
    assert refused.value.kind == "ambiguous"
    into = loras_at(tmp_path)
    assert not into.exists() or not list(into.iterdir())


def test_a_lora_already_here_is_not_asked_for_again(tmp_path, registry):
    into = loras_at(tmp_path)
    holds(into, **{"style.safetensors": 7})
    result = acquire.fetch_lora("org/root:style.safetensors", into)
    assert result.plan.files[0].present and result.plan.bytes_to_write == 0
    assert registry.asked("style.safetensors") == []
    assert (into / "style.safetensors").read_bytes() == b"x" * 7


def test_a_dry_run_of_a_lora_writes_nothing(tmp_path, registry):
    into = loras_at(tmp_path)
    result = acquire.fetch_lora("org/root:style.safetensors", into, dry_run=True)
    assert result.dry_run and not result.plan.files[0].present
    assert not into.exists() or not list(into.iterdir())


def test_a_read_only_pool_refuses_a_lora(tmp_path, registry):
    into = loras_at(tmp_path)
    into.mkdir(parents=True)
    into.chmod(0o500)
    try:
        with pytest.raises(FetchError) as refused:
            acquire.fetch_lora("org/root:style.safetensors", into)
    finally:
        into.chmod(0o700)
    assert refused.value.kind == "read-only"


def test_a_revision_named_by_a_url_is_the_revision_asked_for(tmp_path, registry):
    """The listing and the transfer are both asked of the ref the URL named, and the plan
    says so: a name in the pool is one file, so two revisions of it need two names."""
    result = acquire.fetch_lora(
        "https://huggingface.co/org/root/resolve/refs%2Fpr%2F7/style.safetensors",
        loras_at(tmp_path))

    assert asked_of(registry, "style.safetensors", "refs/pr/7")
    assert result.plan.files[0].revision == "refs/pr/7"


# ---------------------------------------------------------------------------- remove_lora

def test_a_lora_is_taken_back(tmp_path):
    into = loras_at(tmp_path)
    holds(into, **{"style.safetensors": 400, "keep.safetensors": 100})

    removed = acquire.remove_lora("style", into)

    assert not (into / "style.safetensors").exists()
    assert (into / "keep.safetensors").is_file()
    assert removed.bytes_freed == 400
    assert [(one.where, one.is_dir) for one in removed.going] == [("style", False)]


def test_the_folder_a_lora_was_kept_in_goes_with_it(tmp_path):
    into = loras_at(tmp_path)
    holds(into, **{"h3/turbo.safetensors": 100})
    acquire.remove_lora("h3/turbo", into)
    assert not (into / "h3").exists()


def test_a_name_that_could_mean_two_files_deletes_neither(tmp_path):
    into = loras_at(tmp_path)
    holds(into, **{"a/style.safetensors": 100, "b/style.safetensors": 100})
    with pytest.raises(FetchError) as refused:
        acquire.remove_lora("style", into)
    assert refused.value.kind == "ambiguous"
    assert (into / "a" / "style.safetensors").is_file()
    assert (into / "b" / "style.safetensors").is_file()


def test_a_dry_run_of_a_removal_leaves_the_file(tmp_path):
    into = loras_at(tmp_path)
    holds(into, **{"style.safetensors": 400})
    removed = acquire.remove_lora("style", into, dry_run=True)
    assert removed.dry_run and removed.bytes_freed == 400
    assert (into / "style.safetensors").is_file()


def test_a_removal_from_a_pool_that_cannot_be_written_refuses(tmp_path):
    into = loras_at(tmp_path)
    holds(into, **{"style.safetensors": 400})
    into.chmod(0o500)
    try:
        with pytest.raises(FetchError) as refused:
            acquire.remove_lora("style", into)
    finally:
        into.chmod(0o700)
    assert refused.value.kind == "read-only"
    assert (into / "style.safetensors").is_file()

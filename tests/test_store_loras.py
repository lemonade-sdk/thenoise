"""What a LoRA can be *named* by, and what it is called once it is here.

Parsing is where this feature can lie: a URL that silently becomes a different repository,
a `--as` that turns into a path outside the pool, a name that could mean two files. So the
rules are asserted one by one rather than through a download.
"""

import pytest

from thenoise.store.hub import FetchError
from thenoise.store.loras import landing, matching, picked, wanted

LORA = "loras/style.safetensors"


# ------------------------------------------------------------------------------ wanted

@pytest.mark.parametrize("given, repo, path, revision", [
    ("org/repo", "org/repo", "", ""),
    ("org/repo:style.safetensors", "org/repo", "style.safetensors", ""),
    ("org/repo::style.safetensors", "org/repo", "style.safetensors", ""),
    ("org/repo:files/style.safetensors", "org/repo", "files/style.safetensors", ""),
    ("hf://org/repo:style.safetensors", "org/repo", "style.safetensors", ""),
    ("org/repo:style.safetensors/", "org/repo", "style.safetensors", ""),
    ("my.org/repo:style.safetensors", "my.org/repo", "style.safetensors", ""),
    ("https://huggingface.co/org/repo", "org/repo", "", ""),
    ("huggingface.co/org/repo", "org/repo", "", ""),
    ("https://hf.co/org/repo/resolve/main/style.safetensors", "org/repo",
     "style.safetensors", "main"),
    ("https://huggingface.co/org/repo/resolve/main/files/style.safetensors", "org/repo",
     "files/style.safetensors", "main"),
    ("https://huggingface.co/org/repo/resolve/master/style.safetensors", "org/repo",
     "style.safetensors", "master"),
    ("https://huggingface.co/org/repo/blob/v2/style.safetensors", "org/repo",
     "style.safetensors", "v2"),
    # A ref that spans segments arrives percent-encoded as one path segment.
    ("https://huggingface.co/org/repo/resolve/refs%2Fpr%2F7/style.safetensors", "org/repo",
     "style.safetensors", "refs/pr/7"),
])
def test_a_lora_named_from_a_repository(given, repo, path, revision):
    one = wanted(given)
    assert (one.repo, one.path, one.revision) == (repo, path, revision)
    assert str(one) == (f"{repo}:{path}" if path else repo)


@pytest.mark.parametrize("given, says", [
    ("", "no LoRA named"),
    ("orgrepo", "names no repository"),
    ("org/ repo", "names no repository"),
    ("https://huggingface.co/org", "names no repository"),
    ("https://huggingface.co/datasets/org/repo/resolve/main/x.safetensors", "is a datasets"),
    ("https://huggingface.co/spaces/org/repo/resolve/main/x.safetensors", "is a spaces"),
    ("https://huggingface.co/org/repo/tree/main/files", "folder page"),
    ("https://example.com/org/repo/resolve/main/x.safetensors", "not a huggingface.co URL"),
    ("org/repo:../../x.safetensors", "names no file inside the repository"),
    ("org/repo:/abs/x.safetensors", "names no file inside the repository"),
    ("org/repo:a/../b.safetensors", "names no file inside the repository"),
    ("org/repo:my style.safetensors", "names no file inside the repository"),
])
def test_a_lora_that_cannot_be_meant_is_refused(given, says):
    """A path with a space is refused while `--as` allows one: the first is a path inside
    somebody else's repository, where upstream itself forbids spaces, and the second is a
    name this store hands back on request."""
    with pytest.raises(ValueError) as refused:
        wanted(given)
    assert says in str(refused.value)


# ------------------------------------------------------------------------------- picked

def test_one_safetensors_of_a_repository_is_the_lora():
    files = ["README.md", "train.yaml", LORA, "runs/events.out.tfevents.1"]
    assert picked(wanted("org/repo"), files) == LORA


def test_several_are_named_for_the_one_to_choose():
    """A repository of weights holds a `.safetensors` for every part of a model. The count
    alone is a wall, so the ones under a `loras` path are what the refusal lists."""
    files = [LORA, "loras/second.safetensors", "unet/model.safetensors",
             "vae/vae.safetensors", "text_encoders/t5.safetensors"]
    with pytest.raises(FetchError) as refused:
        picked(wanted("org/repo"), files)
    assert refused.value.kind == "ambiguous"
    said = str(refused.value)
    assert "5 .safetensors files, 2 of them under a loras path" in said
    assert "unet/model.safetensors" not in said
    assert "loras/second.safetensors" in said


def test_a_named_file_that_is_not_there_lists_what_is():
    with pytest.raises(FetchError) as refused:
        picked(wanted(f"org/repo:{LORA}"), ["README.md", "loras/other.safetensors"])
    assert refused.value.kind == "not-found"
    assert "has no 'loras/style.safetensors'" in str(refused.value)
    assert "loras/other.safetensors" in str(refused.value)


def test_a_repository_holding_no_lora_says_so():
    with pytest.raises(FetchError, match="holds no .safetensors file"):
        picked(wanted("org/repo"), ["README.md", "config.json"])


# ------------------------------------------------------------------------------ landing

def test_a_lora_lands_named_as_the_engine_will_offer_it(tmp_path):
    into = tmp_path / "loras"
    one = landing(wanted(f"org/repo:{LORA}"), into)
    assert one.target == into / "style.safetensors"
    # The pool is where the repository's own folders start, so `loras/` is not repeated.
    assert one.root == into
    assert one.landed == into / LORA
    assert (one.component.repo_id, one.component.path) == ("org/repo", LORA)


def test_a_name_without_the_suffix_still_gets_it(tmp_path):
    into = tmp_path / "loras"
    assert landing(wanted("org/repo:x"), into, as_name="my style").target == (
        into / "my style.safetensors")
    assert landing(wanted("org/repo:x"), into, as_name="keep.safetensors").target == (
        into / "keep.safetensors")


@pytest.mark.parametrize("as_name, says", [
    ("sub/style", "is not a file name"),
    ("../escape", "is not a file name"),
    (".hidden", "is not a file name"),
])
def test_a_name_that_is_not_one_is_refused(tmp_path, as_name, says):
    with pytest.raises(ValueError, match=says):
        landing(wanted("org/repo:x"), tmp_path / "loras", as_name=as_name)


@pytest.mark.parametrize("sub", ["h3", "h3/turbo"])
def test_a_subdirectory_of_the_pool_keeps_several_loras_apart(tmp_path, sub):
    into = tmp_path / "loras"
    assert landing(wanted(f"org/repo:{LORA}"), into, sub=sub).target == (
        into / sub / "style.safetensors")


@pytest.mark.parametrize("sub", ["../outside", "/abs", "a/../../b"])
def test_a_subdirectory_that_leaves_the_pool_is_refused(tmp_path, sub):
    with pytest.raises(ValueError, match="must stay inside the pool directory"):
        landing(wanted(f"org/repo:{LORA}"), tmp_path / "loras", sub=sub)


# ----------------------------------------------------------------------------- matching

@pytest.mark.parametrize("asking, here, means", [
    ("style", ["style", "other"], "style"),
    ("style.safetensors", ["style", "other"], "style"),
    ("h3/turbo", ["h3/turbo", "style"], "h3/turbo"),
    ("turbo", ["h3/turbo"], "h3/turbo"),
])
def test_a_name_is_resolved_as_a_request_would_give_it(asking, here, means):
    """The listing is what `/lora` answers — paths inside the pool, no suffix — so both
    that spelling and a file's own name have to reach the same file."""
    assert matching(asking, here) == means


def test_an_ambiguous_name_is_not_resolved_into_a_deletion():
    with pytest.raises(FetchError) as refused:
        matching("style", ["a/style", "b/style"])
    assert refused.value.kind == "ambiguous"
    assert "a/style" in str(refused.value) and "b/style" in str(refused.value)


def test_a_name_that_is_not_here_says_what_to_run():
    with pytest.raises(FetchError) as refused:
        matching("style", ["other"])
    assert refused.value.kind == "not-found"
    assert "models pools" in str(refused.value)


def test_matching_names_the_file_a_download_reported(tmp_path):
    """The name the fetch ends with is the name the removal takes: the two are one
    vocabulary, checked against a real path rather than a string both sides agree on."""
    from thenoise.store.models_cli import _lora_offered

    into = tmp_path / "loras"
    target = landing(wanted(f"org/repo:{LORA}"), into, sub="h3").target
    assert _lora_offered(target, into) == "h3/style"
    assert matching("h3/style", ["h3/style"]) == "h3/style"

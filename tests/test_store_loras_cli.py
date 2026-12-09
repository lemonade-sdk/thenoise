"""`models download lora` and `models rm lora` at the console.

What a fetch ends with matters as much as what it writes: the name it prints is the name
the next command — `--lora <name>` — has to take.
"""

import json
from argparse import Namespace
from pathlib import Path

import pytest

from thenoise.store import hub as hub_module
from thenoise.store.hub import GB, pool_dir
from thenoise.store.models_cli import run_models

from conftest import FakeHub, models_args

NESTED = "loras/deep/style.safetensors"
HOLDINGS = {"org/nest": ["README.md", NESTED],
            "org/many": ["loras/a.safetensors", "loras/b.safetensors", "unet/x.safetensors"]}
SIZES = {NESTED: 2 * GB, "loras/a.safetensors": GB, "loras/b.safetensors": GB,
         "unet/x.safetensors": GB}


def _args(tmp_path, action="download", extra="", **over) -> Namespace:
    over.setdefault("name", "lora")
    return models_args(tmp_path, action, extra=extra, **over)


@pytest.fixture
def registry(monkeypatch):
    fake = FakeHub(SIZES, missing=list(SIZES))
    monkeypatch.setattr(hub_module, "hf_hub_download", fake)
    monkeypatch.setattr(hub_module, "list_repo_files",
                        lambda repo, **kwargs: HOLDINGS[repo])
    return fake


@pytest.fixture
def manifests(shipped_pools):
    """The tree's `pools/` out of the way, so a test's store is its own."""


def loras_at(tmp_path) -> Path:
    return pool_dir("loras", str(tmp_path / "store"))


def holds(into, **files: int) -> None:
    for where, size in files.items():
        (into / where).parent.mkdir(parents=True, exist_ok=True)
        (into / where).write_bytes(b"x" * size)


# ------------------------------------------------------------------------------ download

def test_a_fetched_lora_ends_with_the_name_that_uses_it(tmp_path, capsys, manifests, registry):
    run_models(_args(tmp_path, extra="org/nest:" + NESTED))
    out = capsys.readouterr().out

    assert (loras_at(tmp_path) / "style.safetensors").is_file()
    assert "here now: style in" in out
    assert "apply it with --lora style" in out


def test_as_and_into_are_the_names_the_engine_offers(tmp_path, capsys, manifests, registry):
    run_models(_args(tmp_path, extra="org/nest:" + NESTED, as_name="h3 turbo", into="h3"))
    out = capsys.readouterr().out
    assert (loras_at(tmp_path) / "h3" / "h3 turbo.safetensors").is_file()
    assert "here now: h3/h3 turbo" in out
    assert "--lora h3/h3 turbo" in out


def test_the_plan_of_a_download_is_said_once(tmp_path, capsys, manifests, registry):
    """The plan is what runs before a progress bar, and a dry run is only the plan. Printed
    twice is a bug that has been here before, so it is pinned rather than eyeballed."""
    run_models(_args(tmp_path, extra="org/nest:" + NESTED, dry_run=True))
    lines = capsys.readouterr().out.splitlines()

    assert sum("to fetch into" in one for one in lines) == 1
    # The file line is where the file lands, not where it came from; the repository is
    # named beside it, and the path inside it is for `--json` to say.
    assert "fetch 2.00 GB" in lines[1] and "style.safetensors" in lines[1]
    assert "deep" not in lines[1] and "org/nest" in lines[1]


def test_a_dry_run_answers_a_script(tmp_path, capsys, manifests, registry):
    run_models(_args(tmp_path, extra="org/nest:" + NESTED, dry_run=True, as_json=True))
    answer = json.loads(capsys.readouterr().out)

    assert answer["pool"] == "loras" and answer["lora"] == "style"
    assert answer["files"][0]["source"] == f"org/nest:{NESTED}"
    assert answer["files"][0]["present"] is False
    assert answer["bytes_to_write"] == 2 * GB
    assert not loras_at(tmp_path).exists() or not list(loras_at(tmp_path).iterdir())


def test_a_store_named_on_the_command_line_is_named_again_in_the_closer(tmp_path, capsys,
                                                                        manifests, registry):
    """Otherwise a caller fetches into a store and then serves from the ambient one, and
    the LoRA they asked for is simply not there."""
    run_models(_args(tmp_path, extra="org/nest:" + NESTED))
    assert f"serve --store-dir {tmp_path / 'store'}" in capsys.readouterr().out


def test_a_repository_of_many_files_names_the_ones_under_loras(tmp_path, capsys, manifests, registry):
    with pytest.raises(SystemExit) as refused:
        run_models(_args(tmp_path, extra="org/many"))
    assert "under a loras path" in str(refused.value)


# ----------------------------------------------------------------------------------- rm

def test_a_lora_is_taken_back(tmp_path, capsys, manifests, registry):
    into = loras_at(tmp_path)
    holds(into, **{"style.safetensors": 400, "keep.safetensors": 100})

    run_models(_args(tmp_path, action="rm", extra="style"))

    out = capsys.readouterr().out
    assert "deleted 1 LoRA" in out and "freed" in out
    assert not (into / "style.safetensors").exists()
    assert (into / "keep.safetensors").is_file()


def test_a_removal_answers_a_script(tmp_path, capsys, manifests, registry):
    holds(loras_at(tmp_path), **{"style.safetensors": 400})
    run_models(_args(tmp_path, action="rm", extra="style.safetensors", as_json=True))
    answer = json.loads(capsys.readouterr().out)
    assert answer["pool"] == "loras" and answer["removed"] == ["style"]
    assert answer["bytes_freed"] == 400


def test_a_name_that_is_not_here_is_not_invented(tmp_path, capsys, manifests, registry):
    with pytest.raises(SystemExit) as refused:
        run_models(_args(tmp_path, action="rm", extra="style"))
    assert "no LoRA here is named" in str(refused.value)


# --------------------------------------------------------------------------- the commands

@pytest.mark.parametrize("action, says", [
    ("download", "name the LoRA"),
    ("rm", "name the file to take back"),
])
def test_a_lora_command_without_a_name_says_what_it_wants(tmp_path, action, says):
    with pytest.raises(SystemExit) as refused:
        run_models(_args(tmp_path, action=action))
    assert says in str(refused.value)


@pytest.mark.parametrize("args, says", [
    (dict(action="show", name="loras", extra="org/repo:x"), "second name"),
    (dict(action="download", name="qwen-image", as_name="x"), "--as"),
    (dict(action="download", name="controlmaps", into="sub"), "--into"),
])
def test_the_lora_only_flags_are_not_ignored_elsewhere(tmp_path, args, says):
    with pytest.raises(SystemExit) as refused:
        run_models(_args(tmp_path, **args))
    assert says in str(refused.value)


def test_show_lora_says_which_word_means_the_pool(tmp_path):
    with pytest.raises(SystemExit, match="models show loras"):
        run_models(_args(tmp_path, action="show"))


def test_variant_names_an_entry_of_a_pool_not_a_lora(tmp_path, manifests, registry):
    with pytest.raises(SystemExit) as refused:
        run_models(_args(tmp_path, extra="org/nest:" + NESTED, variant="all"))
    assert "--variant names an entry of a pool" in str(refused.value)


def test_keep_does_not_belong_to_a_lora(tmp_path, manifests, registry):
    holds(loras_at(tmp_path), **{"style.safetensors": 100})
    with pytest.raises(SystemExit) as refused:
        run_models(_args(tmp_path, action="rm", extra="style", keep=["vae"]))
    assert "one file goes" in str(refused.value)

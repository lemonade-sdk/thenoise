"""Fetch a LoRA by repository, and find the ones the store already holds.

The store's LoRA directory is a **pool** (`pools/loras.json`) whose files arrive one at a
time: named from a model repository here, or dropped in by hand from Civitai or a training
run. Either way the loader reads it with `list_safetensors`, so this module's job ends at
putting a file in that directory and naming it back — the engine sees a fetched LoRA and a
hand-copied one as the same thing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

from .hub import FetchError, Placement

#: The pool's name in `pools/`, which is also the directory's name under the store.
LORAS = "loras"

#: How many LoRAs a refusal lists when a name could mean several of them.
SHOWN = 8

_REPO = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
#: What `--as` may say: a file's stem, not a path.
_AS = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]*$")
_URL = re.compile(r"^(?:https?://)?(?P<host>hf\.co|huggingface\.co)/(?P<rest>.*)$",
                  re.IGNORECASE)
_BARE_URL = re.compile(r"^(?:hf\.co|huggingface\.co)/", re.IGNORECASE)


@dataclass(frozen=True)
class Wanted:
    """A LoRA asked for: a repository, and optionally which file and which revision."""

    repo: str
    path: str = ""
    revision: str = ""

    def __str__(self) -> str:
        return f"{self.repo}:{self.path}" if self.path else self.repo


def wanted(value: object) -> Wanted:
    """``org/repo``, ``org/repo:<path>``, or a ``huggingface.co`` URL of one file.

    A URL is taken apart rather than passed on: the revision in ``/resolve/<rev>/<path>``
    is remembered so it can be reported as unpinned, and the tree and dataset pages are
    refused here rather than at the registry, where the complaint would be about a
    repository that does not exist.
    """
    given = str(value or "").strip()
    if not given:
        raise ValueError("no LoRA named: <org>/<repo>, <org>/<repo>:<path>, or a "
                         "huggingface.co URL")

    text = given
    if text.lower().startswith("hf://"):     # the grammar a recipe writes a file in
        text = text[5:]

    revision = ""
    if "://" in text or _BARE_URL.match(text):
        match = _URL.match(text)
        if not match:
            raise ValueError(f"{given!r} is not a huggingface.co URL")
        parts = [one for one in match.group("rest").strip("/").split("/") if one]
        if parts and parts[0].lower() in ("datasets", "spaces"):
            raise ValueError(f"{given!r} is a {parts[0].lower()}; a LoRA comes from a model "
                             f"repository")
        # A repository is <org>/<repo>, then optionally /resolve/<rev>/<path>. A revision
        # can itself be a path (`refs/pr/7`), which is why it is taken verbatim from the
        # URL rather than assumed to be one segment.
        repo = "/".join(parts[:2])
        parts = parts[2:]
        if parts and parts[0].lower() == "tree":
            raise ValueError(f"{given!r} is a folder page; name one file, or the repository "
                             f"alone if it holds one LoRA")
        if parts and parts[0].lower() in ("resolve", "blob") and len(parts) > 1:
            # A ref that spans segments (`refs/pr/7`) arrives percent-encoded as one, which
            # is what makes the two-segment cut below right for both spellings.
            revision = unquote(parts[1])
            parts = parts[2:]
            if revision.lower() == "refs" and parts:      # spelled out, unencoded
                revision, parts = f"refs/{parts[0]}", parts[1:]
        repo, path = repo, "/".join(parts)
    else:
        # org/repo:path — the second colon of `org/repo::path` is swallowed by upstream's
        # own grammar, so it is swallowed here too rather than made part of a filename.
        repo, _, tail = text.partition(":")
        path = tail.lstrip(":")

    repo, path = repo.strip(), path.strip()
    if not _REPO.match(repo):
        raise ValueError(f"{given!r} names no repository; expected <org>/<repo>[:<path>]")
    if path and (path.startswith(("/", ".")) or any(one.isspace() for one in path)):
        raise ValueError(f"{given!r} names no file inside the repository")
    return Wanted(repo, path.rstrip("/"), revision)


def picked(one: Wanted, files: list[str]) -> str:
    """Which file of the repository the LoRA is.

    A repository can hold a LoRA beside its training config, its invocation files and a
    tensorboard run, so the candidates are the ``.safetensors`` files and nothing else.
    """
    if one.path:
        if one.path not in files:
            raise FetchError(_no_file(one, files))
        return one.path
    found = [one_file for one_file in files if one_file.lower().endswith(".safetensors")]
    if len(found) == 1:
        return found[0]
    if not found:
        raise FetchError(_no_file(one, files))
    raise FetchError(f"{one.repo} holds {len(found)} LoRAs, so name the file: "
                     f"{one.repo}:<path>, with one of "
                     f"{', '.join(sorted(found)[:SHOWN])}"
                     + ("…" if len(found) > SHOWN else ""))


def _no_file(one: Wanted, files: list[str]) -> str:
    listed = sorted(one_file for one_file in files if one_file.lower().endswith(".safetensors"))
    return (f"{one.repo} has no {one.path!r}"
            + (f"; it holds {', '.join(listed[:SHOWN])}"
               + ("…" if len(listed) > SHOWN else "") if listed
               else "; it holds no .safetensors file"))


def landing(one: Wanted, *, as_name: str = "", sub: str = "") -> Placement:
    """Where the file lands: in the pool, under a name the engine will offer.

    The name keeps the ``.safetensors`` suffix because that is how the loader finds files
    at all, and it is a file's own name rather than the repository's path because a LoRA is
    chosen by name in a request, where ``org/repo/files/style`` is noise.
    """
    name = (as_name or Path(one.path).name).strip()
    if not name:
        raise ValueError("the LoRA has no name to land as; the repository gives none, so "
                         "say one with --as")
    if "/" in name or "\\" in name or not _AS.match(name):
        raise ValueError(f"--as {name!r} is not a file name; it is a stem, and it lands "
                         f"in the pool directory")
    if not name.lower().endswith(".safetensors"):
        name += ".safetensors"
    folder = Path(sub)
    if sub and (folder.is_absolute() or ".." in folder.parts):
        raise ValueError(f"--into {sub!r} must stay inside the pool directory")
    return Placement(one.repo, f"{sub + '/' if sub else ''}{name}", label="lora")


def matching(name: str, available: list[str]) -> str:
    """Which file a request for ``name`` means, so ``rm`` can delete what ``/lora`` reads.

    A LoRA is named in the engine without its suffix and, since a bare file's name is
    unique in the pool, without its folder: both spellings are accepted here so the
    command that takes a LoRA back is the command that describes one already fetched.
    """
    asking = str(name or "").strip().rstrip("/")
    stem = asking[:-len(".safetensors")] if asking.lower().endswith(".safetensors") else asking
    exact = [one for one in available if one == asking or one == stem
             or one == f"{stem}.safetensors"]
    if len(exact) == 1:
        return exact[0]
    loose = [one for one in available
             if Path(one).stem == stem or Path(one).name == asking
             or one == f"{asking}.safetensors"]
    if len(loose) == 1:
        return loose[0]
    listed = ", ".join(sorted(set(exact or loose))[:SHOWN])
    if listed:
        raise FetchError(f"{len(set(exact or loose))} LoRAs here answer to {name!r}: "
                         f"{listed}" + ("…" if len(set(exact or loose)) > SHOWN else "")
                         + ". Name the one to take back.")
    raise FetchError(f"no LoRA here is named {name!r}. `models pools` lists what is")

"""Where the shared checkpoints come from: one manifest per pool, under ``pools/``.

A pool holds files any model may use, so what one of them *is* is read off the file and
not from here: a control map's kind from its ``config.json``, an upscaler's scale from its
header. A manifest carries where the files come from, and the entry ids that
``models download --variant`` answers to.

``recipes/`` is read by Lemonade too, so it ignores what it does not know. A manifest is
ours alone, so an unknown key is refused: a field nobody reads here sits there forever.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .hub import pool_dir
from .recipes import built_in_dir

#: The variant that takes the pool entire. With nothing after it ``--variant`` asks for the
#: default entries instead — the smallest depth model and both of pose's checkpoints, since
#: a pool holding only the ViTPose of the pair offers no pose map — which is why this word
#: cannot be an entry's id.
ALL = "all"

_FIELDS = ("pool", "note", "entries")
_ENTRY_FIELDS = ("id", "note", "default", "checkpoints")
_CHECKPOINT_FIELDS = ("repo", "files", "directory", "size")


@dataclass(frozen=True)
class Checkpoint:
    """One checkpoint of a pool: the files it is made of, and where they land.

    ``directory`` is the subdirectory of the pool they land in. A control map is a
    directory whose ``config.json`` says what it is, so its files have to sit together; a
    pixel upscaler is a loose file, which is why this is per checkpoint rather than per
    pool.
    """

    repo: str
    files: tuple[str, ...]
    directory: str = ""
    size: float = 0.0

    def paths(self, pool_dir: Path) -> tuple[Path, ...]:
        """Where each file of this checkpoint has to be."""
        where = pool_dir / self.directory if self.directory else pool_dir
        return tuple(where / one for one in self.files)


@dataclass(frozen=True)
class Entry:
    """One thing a caller asks for.

    ``pose`` is two checkpoints in two directories, because one finds the people and the
    other measures their joints: they are one entry so that asking for pose cannot leave
    half of it behind.
    """

    id: str
    checkpoints: tuple[Checkpoint, ...]
    note: str = ""
    default: bool = False

    @property
    def size(self) -> float:
        """GB, as a recipe's ``size`` is: what the manifest says, for a listing to show."""
        return sum(one.size for one in self.checkpoints)

    def paths(self, pool_dir: Path) -> tuple[Path, ...]:
        return tuple(one for part in self.checkpoints for one in part.paths(pool_dir))

    def missing(self, pool_dir: Path) -> tuple[Path, ...]:
        """Which of its files the pool does not have."""
        return tuple(one for one in self.paths(pool_dir) if not one.is_file())

    def here(self, pool_dir: Path) -> bool:
        return not self.missing(pool_dir)


@dataclass(frozen=True)
class Pool:
    """A manifest: the files one kind of shared checkpoint comes from."""

    name: str
    source: Path
    entries: tuple[Entry, ...]
    note: str = ""

    def directory(self, store_dir: str = "") -> Path:
        """The pool on this machine, which is what :class:`Settings` points its managers
        at when no flag names a directory."""
        return pool_dir(self.name, store_dir)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(one.id for one in self.entries)

    def get(self, variant: str) -> tuple[Entry, ...]:
        """What ``--variant`` asks for: nothing after it is the defaults, ``all`` is every
        entry, and anything else is one entry by id.

        A name that is none of those lists the ids, because a mistyped variant should be
        answered by what could be fetched rather than by a schema.
        """
        want = variant.strip().lower()
        if not want:
            return tuple(one for one in self.entries if one.default)
        if want == ALL:
            return self.entries
        found = tuple(one for one in self.entries if one.id.lower() == want)
        if found:
            return found
        if not self.ids:
            raise ValueError(f"{self.name} has no entries to name; {self.note}")
        raise ValueError(f"{self.name} has no {variant!r}; it has {', '.join(self.ids)}, "
                         f"or {ALL}")


def _known_keys(where: str, document: dict, fields: tuple[str, ...]) -> None:
    unknown = sorted(set(document) - set(fields))
    if unknown:
        raise ValueError(f"{where}: unknown {'field' if len(unknown) == 1 else 'fields'} "
                         f"{', '.join(unknown)} (known: {', '.join(fields)})")


def _text(where: str, document: dict, key: str, *, required: bool) -> str:
    value = document.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{where}: {key} is not text")
    if required and not value.strip():
        raise ValueError(f"{where}: no {key}")
    return value.strip()


def _checkpoint(where: str, given: Any) -> Checkpoint:
    if not isinstance(given, dict):
        raise ValueError(f"{where}: a checkpoint is not an object")
    _known_keys(where, given, _CHECKPOINT_FIELDS)
    repo = _text(where, given, "repo", required=True)
    if "/" not in repo:
        raise ValueError(f"{where}: repository {repo!r} is not <org>/<repo>")
    files = given.get("files")
    if not isinstance(files, list) or not files or not all(
            isinstance(one, str) and one.strip() for one in files):
        raise ValueError(f"{where}: needs a non-empty list of files inside {repo}")
    if any(Path(str(one)).is_absolute() or ".." in Path(str(one)).parts for one in files):
        raise ValueError(f"{where}: {repo} files must be paths inside the repository")
    directory = _text(where, given, "directory", required=False)
    if Path(directory).is_absolute() or ".." in Path(directory).parts:
        raise ValueError(f"{where}: directory {directory!r} is outside the pool")
    size = given.get("size", 0.0)
    if not isinstance(size, (int, float)) or isinstance(size, bool):
        raise ValueError(f"{where}: size is not a number")
    return Checkpoint(repo=repo, files=tuple(str(one).strip() for one in files),
                      directory=directory, size=float(size))


def _entry(where: str, given: Any) -> Entry:
    if not isinstance(given, dict):
        raise ValueError(f"{where}: an entry is not an object")
    _known_keys(where, given, _ENTRY_FIELDS)
    ident = _text(where, given, "id", required=True)
    if (Path(ident).name != ident or ident == ALL or any(one.isspace() for one in ident)):
        raise ValueError(f"{where}: entry id {ident!r} is not a word to type")
    checkpoints = given.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError(f"{where}: entry {ident} names no checkpoints")
    default = given.get("default", False)
    if not isinstance(default, bool):
        raise ValueError(f"{where}: entry {ident}'s default is not true or false")
    return Entry(id=ident, note=_text(where, given, "note", required=False),
                 default=default,
                 checkpoints=tuple(_checkpoint(f"{where}: {ident}", one)
                                   for one in checkpoints))


def read_pool(path: Path) -> Pool:
    """The pool one manifest describes.

    Anything malformed is raised, not skipped: these files ship with the engine, so a
    broken one is a bug in the install rather than a neighbour's file, and a listing that
    quietly lost a pool would be reported as a store with nothing to fetch.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as problem:
        raise ValueError(f"{path}: {problem}") from problem
    if not isinstance(document, dict):
        raise ValueError(f"{path}: not a pool object")
    _known_keys(str(path), document, _FIELDS)
    if "entries" not in document:
        raise ValueError(f"{path}: no entries field")
    given = document["entries"]
    if not isinstance(given, list):
        raise ValueError(f"{path}: entries is not a list")
    entries = tuple(_entry(str(path), one) for one in given)
    seen = [one for one in entries if list(e.id for e in entries).count(one.id) > 1]
    if seen:
        raise ValueError(f"{path}: entry {seen[0].id!r} is there twice")
    return Pool(name=_text(str(path), document, "pool", required=True), source=path,
                entries=entries, note=_text(str(path), document, "note", required=False))


def pools_dir(package: Path | None = None, executable: Path | None = None) -> Path | None:
    """Where the shipped manifests are: the layout :func:`recipes.built_in_dir` finds,
    for ``pools/``, including its ``None`` for an install that ships none."""
    return built_in_dir(package=package, executable=executable, name="pools")


def load_pools(searched: Sequence[Path] = ()) -> tuple[Pool, ...]:
    """The manifests in ``searched``, then the shipped ones; the first to name a pool wins.

    A directory is given by a test standing in its own manifest, and by nothing in
    production: a pool a user wants to keep elsewhere already has its flag
    (``--controlmap-dir``, ``--upscaler-dir``), which needs no manifest to read it.
    """
    where = list(searched)
    built_in = pools_dir()
    if built_in is not None and built_in not in where:
        where.append(built_in)

    chosen: dict[str, Pool] = {}
    for directory in where:
        for path in sorted(directory.glob("*.json")):
            pool = read_pool(path)
            chosen.setdefault(pool.name.lower(), pool)
    return tuple(chosen.values())


def get_pool(name: str, pools: Sequence[Pool]) -> Pool:
    """The pool a caller named, with the pools there were when it is not one."""
    want = name.strip().lower()
    found = [one for one in pools if one.name.lower() == want]
    if len(found) == 1:
        return found[0]
    listed = ", ".join(one.name for one in pools) or "none shipped here"
    raise ValueError(f"no pool {name!r}; there is {listed}")

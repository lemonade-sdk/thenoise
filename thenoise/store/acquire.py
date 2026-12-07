"""What the store takes in and gives back, whoever is asking.

`models_cli` prints these facts as lines; a route would serialise them. Neither one
decides where a pool's files go, what a fetch costs, or whether a directory may be written
to. A request that will not be carried out is a `FetchError`, whose `kind` a transport
turns into a status code and the CLI folds into the sentence it prints.

Recipes have their own front end for this — `manager.load_plan`, which fetches inside a job
— and this module is for the checkpoints no recipe names: the pools.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .hub import (Component, FetchError, Placement, Tree, fetch_tree, plan_tree,
                  write_refusal)
from .pools import Entry, Pool

#: How a progress callback counts one file: bytes so far, bytes total, and which file.
Progress = Callable[[int, int, Component], None]


@dataclass(frozen=True)
class Planned:
    """One file a request names: where it comes from, where it lands, what it costs."""

    source: str
    target: Path
    bytes: int
    present: bool


@dataclass(frozen=True)
class Plan:
    """What filling a pool would do, before any of it happens.

    ``tree`` is the hub's own answer, carried along so a transfer can be handed exactly
    what was shown to whoever read the plan — re-planning in between would let the two
    disagree about a size or a presence.
    """

    pool: str
    into: Path
    asked: tuple[str, ...]
    files: tuple[Planned, ...]
    bytes_to_write: int
    free: int
    fits: bool
    tree: Tree
    #: Why nothing can be written here, in one sentence, or empty. A plan reports this
    #: rather than raising: a dry run is exactly how someone learns it.
    refusal: str = ""

    @property
    def needed(self) -> tuple[Planned, ...]:
        return tuple(one for one in self.files if not one.present)


@dataclass(frozen=True)
class Fetched:
    plan: Plan
    dry_run: bool

    @property
    def files(self) -> tuple[Path, ...]:
        return tuple(one.target for one in self.plan.files)


@dataclass(frozen=True)
class Gone:
    """A unit a removal takes away, named as the pool sees it rather than by absolute
    path, because the pool is where someone will look for it."""

    where: str
    bytes: int
    is_dir: bool


@dataclass(frozen=True)
class Removed:
    pool: str
    into: Path
    asked: tuple[str, ...]
    dry_run: bool
    going: tuple[Gone, ...]
    absent: tuple[str, ...]
    bytes_freed: int
    #: Entries the caller did not name that read as incomplete now, because they share a
    #: checkpoint with what was taken.
    needed_by: tuple[str, ...]


def entries_of(pool: Pool, variant: str, *, may_be_empty: bool = False) -> tuple[Entry, ...]:
    """Which entries a `--variant` asks for, in the pool's own order.

    An empty pool — LoRAs — has nothing to name, which is a fact about the pool rather than
    a mistake by the caller, so the pool's note comes back with the refusal.
    """
    try:
        found = pool.get(variant)
    except ValueError as problem:
        raise FetchError(str(problem), "no-entry") from None
    if not found and not may_be_empty:
        raise FetchError(f"the pool names no entries to fetch or take back. {pool.note}",
                         "empty-pool")
    return found


def placements(pool: Pool, entries: Sequence[Entry], into: Path) -> list[Placement]:
    """Every file of ``entries``, from its repository to where the pool keeps it.

    The component's path is the file inside the repository, which is not the same as its
    place in the pool: this is the one place the two are lined up.

    Two entries can share a checkpoint — ``pose`` and ``pose-r50vd`` read through the same
    ViTPose — and asked for together that is one file, so a target is placed once: not
    fetched twice, not paid for twice, not listed twice.
    """
    seen, items = set(), []
    for one in entries:
        for part in one.checkpoints:
            for name, target in zip(part.files, part.paths(into)):
                if target not in seen:
                    seen.add(target)
                    items.append(Placement(Component(one.id, name, part.repo), target,
                                           f"{one.id} checkpoint"))
    return items


def plan(pool: Pool, entries: Sequence[Entry], into: Path) -> Plan:
    """Cost every file the entries name, and say whether this directory could take them."""
    todo = plan_tree(placements(pool, entries, into), into)
    return _plan(pool, entries, into, todo, write_refusal(into) or "")


def fetch(pool: Pool, entries: Sequence[Entry], into: Path, *, planned: Plan | None = None,
          dry_run: bool = False, on_progress: Progress | None = None,
          show: bool = True) -> Fetched:
    """Write what the pool has not got. The files land where the engine looks by default,
    so nothing has to be pointed at them afterwards.

    ``planned`` is the plan the caller already showed someone — the same one, or the answer
    at the end cannot be reconciled with the promise at the start.
    """
    items = placements(pool, entries, into)
    todo = planned.tree if planned is not None else plan_tree(items, into)
    refusal = planned.refusal if planned is not None else (write_refusal(into) or "")
    if not dry_run:
        fetch_tree(items, into, planned=todo, on_progress=on_progress, show=show)
    return Fetched(_plan(pool, entries, into, todo, refusal, done=not dry_run),
                   dry_run=dry_run)


def remove(pool: Pool, entries: Sequence[Entry], into: Path, *,
           dry_run: bool = False) -> Removed:
    """Put a pool's checkpoints back.

    Only what the manifest names is ever touched: a pool is a directory a user fills by
    hand as well, and a checkpoint nobody recognises is left where it is. That taking out
    the ViTPose leaves ``pose`` and ``pose-r50vd`` both short is reported, not prevented —
    they share a file, and the caller is the one who knows which detector they want back.
    """
    if not dry_run and (refusal := write_refusal(into)):
        raise FetchError(f"nothing was removed: {refusal}", "read-only")

    going, absent, taken = [], [], {}
    for entry in entries:
        for unit in units(entry, into):
            if unit in taken:            # two entries, one shared checkpoint: once is enough
                continue
            if not unit.exists():
                absent.append(str(unit.relative_to(into)))
                continue
            taken[unit] = len(going)
            going.append(Gone(str(unit.relative_to(into)), _bytes_of(unit), unit.is_dir()))

    if not dry_run:
        for unit in taken:
            shutil.rmtree(unit) if unit.is_dir() else unit.unlink()
            if not unit.is_dir():
                _prune(unit, into)

    needed_by = tuple(one.id for one in pool.entries
                      if one not in entries
                      and any(where in taken for where in units(one, into)))
    return Removed(pool=pool.name, into=into, asked=tuple(one.id for one in entries),
                   dry_run=dry_run, going=tuple(going), absent=tuple(absent),
                   bytes_freed=sum(one.bytes for one in going), needed_by=needed_by)


def units(entry: Entry, into: Path) -> list[Path]:
    """What to speak of, and to delete: a checkpoint's directory, or each loose file.

    A control map is a directory the engine loads whole, so ``rtdetr_r18d`` is the unit a
    caller cares about; a pixel upscaler is the file itself.
    """
    found = []
    for part in entry.checkpoints:
        if part.directory:
            found.append(into / part.directory)
        else:
            found.extend(part.paths(into))
    return found


def unmanaged(pool: Pool, into: Path) -> list[str]:
    """What is in the pool but came from no manifest: a checkpoint or a net the user put
    there. The engine offers those too, so a listing that showed only the manifest's own
    entries would read as "nothing here" over a full directory.

    A pool's files sit wherever their path in the repository says, so it is the top-level
    thing that is compared — a managed ``esrgan/`` is not hand-made.
    """
    named = {one.relative_to(into).parts[0] for entry in pool.entries
             for part in entry.checkpoints for one in part.paths(into)}
    if not into.is_dir():
        return []
    return sorted(one.name for one in into.iterdir()
                  if one.name not in named and not one.name.startswith("."))


def record(pool: Pool, into: Path) -> dict:
    """A pool as data: its manifest, its directory, and which of its entries are on disk."""
    return {"pool": pool.name, "directory": str(into), "note": pool.note,
            "manifest": str(pool.source), "unmanaged": unmanaged(pool, into),
            "entries": [{"id": one.id, "default": one.default, "size_gb": one.size,
                         "present": one.here(into), "note": one.note,
                         "checkpoints": [{"repo": part.repo, "directory": part.directory,
                                          "files": list(part.files), "size_gb": part.size,
                                          "missing": [str(one) for one in part.paths(into)
                                                      if not one.is_file()]}
                                         for part in one.checkpoints]}
                        for one in pool.entries]}


def _plan(pool: Pool, entries: Sequence[Entry], into: Path, todo: Tree, refusal: str,
          *, done: bool = False) -> Plan:
    return Plan(pool=pool.name, into=into, asked=tuple(one.id for one in entries),
                files=tuple(Planned(str(one.placement.component), one.placement.target,
                                    one.size, one.present or done)
                            for one in todo.wanted),
                bytes_to_write=todo.bytes_needed, free=todo.free, fits=todo.fits,
                tree=todo, refusal=refusal)


def _bytes_of(unit: Path) -> int:
    return unit.stat().st_size if unit.is_file() else sum(
        one.stat().st_size for one in unit.rglob("*") if one.is_file())


def _prune(unit: Path, into: Path) -> None:
    """Take away the directories the file's own path had made, now that it is gone. A net
    that landed in ``esrgan/`` should not leave the pool holding an empty folder that reads
    as something of its own."""
    here = unit.parent
    while here != into and here.is_dir() and not any(here.iterdir()):
        here.rmdir()
        here = here.parent

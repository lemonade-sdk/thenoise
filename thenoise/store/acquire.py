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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

from ..utils.model_dir import ensure_safetensors, list_safetensors
from . import loras
from .hub import (Component, FetchError, Placement, Tree, fetch_tree, plan_tree, prune,
                  registry_files, write_refusal)
from .pools import Entry, Pool

#: How a progress callback counts one file: bytes so far, bytes total, and which file.
Progress = Callable[[int, int, Component], None]


@dataclass(frozen=True)
class Planned:
    """One file a request names: where it comes from, where it lands, what it costs.

    ``source`` and ``target`` are not one path written twice: a LoRA is renamed to what the
    engine will call it.
    """

    source: str
    repo: str
    revision: str
    target: Path
    bytes: int
    present: bool


@dataclass(frozen=True)
class Plan:
    """What filling a pool would do, before any of it happens.

    ``tree`` is the hub's own answer, so a transfer is handed exactly what was shown.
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

    def landed(self) -> Plan:
        """The same plan with every file on disk, which is what a transfer that returned
        without raising has done — `fetch_tree` answers for it."""
        return replace(self, files=tuple(replace(one, present=True) for one in self.files))


@dataclass(frozen=True)
class Fetched:
    plan: Plan
    dry_run: bool

    @property
    def files(self) -> tuple[Path, ...]:
        return tuple(one.target for one in self.plan.files)


@dataclass(frozen=True)
class Gone:
    """A unit a removal takes away, named as the pool sees it."""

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
    """Which entries a `--variant` asks for, in the pool's own order. An empty pool has
    nothing to name, so its note comes back with the refusal.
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
    """Every file of ``entries``, from its repository to where the pool keeps it: the one
    place a path inside a repository and a place in the pool are lined up.

    Two entries can share a checkpoint — ``pose`` and ``pose-r50vd`` read through the same
    ViTPose — so a target is placed once: not fetched twice, not paid for twice.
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
    return _plan(pool.name, tuple(one.id for one in entries), into, todo,
                 write_refusal(into) or "")


def fetch(pool: Pool, entries: Sequence[Entry], into: Path, *, planned: Plan | None = None,
          dry_run: bool = False, on_progress: Progress | None = None,
          on_plan: Callable[[Plan], None] | None = None, show: bool = True) -> Fetched:
    """Write what the pool has not got, where the engine looks for it by default.

    ``planned`` is a plan the caller already showed someone, and ``on_plan`` is the showing:
    either way the transfer gets the answer that was printed, once.
    """
    items = placements(pool, entries, into)
    todo = planned.tree if planned is not None else plan_tree(items, into)
    refusal = planned.refusal if planned is not None else (write_refusal(into) or "")
    shown = _plan(pool.name, tuple(one.id for one in entries), into, todo, refusal)
    if on_plan is not None:
        on_plan(shown)
    if dry_run:
        return Fetched(shown, dry_run=True)
    fetch_tree(items, into, planned=todo, on_progress=on_progress, show=show)
    return Fetched(shown.landed(), dry_run=False)


def remove(pool: Pool, entries: Sequence[Entry], into: Path, *,
           dry_run: bool = False) -> Removed:
    """Put a pool's checkpoints back.

    Only what the manifest names is touched; a file nobody recognises is left where it is.
    That taking out the ViTPose leaves ``pose`` and ``pose-r50vd`` both short is reported,
    not prevented.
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
            if unit.is_dir():
                shutil.rmtree(unit)
            else:
                unit.unlink()
                prune(unit, into)   # the folders its own path had made, such as `esrgan/`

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
    """What is in the pool but came from no manifest. The engine offers those too, so a
    listing of only the manifest's entries would read as "nothing here" over a full
    directory. It is the top-level thing that is compared, so a managed ``esrgan/`` is not
    reported as hand-made.
    """
    named = {one.relative_to(into).parts[0] for entry in pool.entries
             for part in entry.checkpoints for one in part.paths(into)}
    if not into.is_dir():
        return []
    return sorted(one.name for one in into.iterdir()
                  if one.name not in named and not one.name.startswith("."))


def offer(pool: Pool, into: Path) -> list[dict]:
    """What the manifest offers, and whether this pool has each of it. A pool is not
    limited to these — see :func:`unmanaged` — this is only what can be fetched.

    ``name`` is what the engine applies once an entry arrives: a net's place in the pool, a
    control map's directory, which is also its discovered implementation name. An entry of
    several checkpoints has no one name, so it says ``""``.
    """
    shown = []
    for one in pool.entries:
        found = units(one, into)
        name = ""
        if len(found) == 1:
            name = str(found[0].relative_to(into))
            if not found[0].is_dir():
                name = name.removesuffix(".safetensors")
        shown.append({"id": one.id, "name": name, "note": one.note, "default": one.default,
                      "size_gb": one.size, "present": one.here(into)})
    return shown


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


def _plan(pool: str, asked: tuple[str, ...], into: Path, todo: Tree, refusal: str) -> Plan:
    return Plan(pool=pool, into=into, asked=asked,
                files=tuple(Planned(str(one.placement.component),
                                    one.placement.component.repo_id,
                                    one.placement.revision, one.placement.target,
                                    one.size, one.present)
                            for one in todo.wanted),
                bytes_to_write=todo.bytes_needed, free=todo.free, fits=todo.fits,
                tree=todo, refusal=refusal)


def _bytes_of(unit: Path) -> int:
    return unit.stat().st_size if unit.is_file() else sum(
        one.stat().st_size for one in unit.rglob("*") if one.is_file())


# ------------------------------------------------------------------------------- LoRAs

def fetch_lora(spec: object, into: Path, *, as_name: str = "", sub: str = "",
               dry_run: bool = False, on_progress: Progress | None = None,
               on_plan: Callable[[Plan], None] | None = None,
               show: bool = True) -> Fetched:
    """Put one LoRA in the pool, under the name the engine will offer it by.

    The registry is asked which file of the repository the LoRA is before anything moves: a
    repository that holds one usually holds several, and the listing is what the refusal
    offers to choose between.
    """
    try:
        one = loras.wanted(spec)
    except ValueError as problem:
        raise FetchError(str(problem), "no-spec") from None
    files = registry_files(one.repo, revision=one.revision)
    one = replace(one, path=loras.picked(one, files))
    try:
        placed = loras.landing(one, into, as_name=as_name, sub=sub)
    except ValueError as problem:
        raise FetchError(str(problem), "bad-name") from None

    todo = plan_tree([placed], into)
    shown = _plan(loras.LORAS, (str(one),), into, todo, write_refusal(into) or "")
    if on_plan is not None:
        on_plan(shown)
    if dry_run:
        return Fetched(shown, dry_run=True)
    fetch_tree([placed], into, planned=todo, on_progress=on_progress, show=show)
    return Fetched(shown.landed(), dry_run=False)


def remove_lora(name: str, into: Path, *, dry_run: bool = False) -> Removed:
    """Take one LoRA back, however it arrived: nothing records provenance, so this deletes
    what `--lora` would have applied and names the file it removed.
    """
    one = loras.matching(name, list_safetensors(str(into)))
    unit = into / ensure_safetensors(one)
    if not unit.is_file():                       # the listing was a moment ago, not now
        raise FetchError(f"{one} is not here any more", "not-found")
    if not dry_run and (refusal := write_refusal(unit.parent)):
        raise FetchError(f"nothing was removed: {refusal}", "read-only")
    size = unit.stat().st_size
    if not dry_run:
        unit.unlink()
        prune(unit, into)
    return Removed(pool=loras.LORAS, into=into, asked=(str(name).strip(),),
                   dry_run=dry_run, going=(Gone(one, size, False),), absent=(),
                   bytes_freed=size, needed_by=())

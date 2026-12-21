"""Where checkpoints live: a Hugging Face hub cache, shared with Lemonade.

``resolve`` answers from disk alone, so a load costs a ``stat``; ``plan`` and
``fetch`` are the only paths that ask the registry. Nothing here passes ``local_dir=``
except :func:`fetch_tree`, which does so on purpose: a pool is read by directory by code
that knows nothing of this layout, and ``models--org--repo/snapshots`` would put a
checkpoint where nobody could see or add to it. Two writers leave two shapes — ``hf
download`` symlinks a snapshot into ``blobs/``, Lemonade's downloader writes plain files
and keeps no ``blobs/`` — so nothing here may assume a blob name or a symlink, only a
``stat`` on the path inside any of the repository's ``snapshots/`` (see :func:`resolve`).
"""
from __future__ import annotations

import os
import shutil
import stat
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from huggingface_hub import (constants, hf_hub_download, list_repo_files,
                           try_to_load_from_cache)
from huggingface_hub import errors as hub_errors
from huggingface_hub.file_download import repo_folder_name
from huggingface_hub.utils._xet import abort_xet_session
from tqdm import tqdm

from .recipes import Component, role_label

#: One GB, in the GB a recipe's ``size`` field means.
GB = 1024 ** 3

#: Room beyond the bytes written: a scratch file per file, and a full filesystem fails
#: in a way no error message explains.
HEADROOM = 1 * GB


def cache_root(store_dir: str = "") -> Path:
    """The store: ``--store-dir`` when given, else ``huggingface_hub``'s own answer, so
    the two tools look in one place.

    Absolute even for a relative ``--store-dir``, because a load path outlives this
    process: a worker resolves it again.
    """
    root = Path(store_dir).expanduser() if store_dir else Path(constants.HF_HUB_CACHE)
    return root.resolve()


#: The one directory this engine adds to a store it does not own.
NAMESPACE = "thenoise"


def pool_dir(pool: str, store_dir: str = "") -> Path:
    """Where a pool lives by default, under the store, so one ``--store-dir`` holds every
    file the engine reads. A read-only store can serve a pool but not fill one."""
    return cache_root(store_dir) / NAMESPACE / pool


@dataclass(frozen=True)
class Placement:
    """One file, the repository it comes from, and the path it has to land at.

    ``component.path`` is the file *inside the repository*; ``target`` is where the pool
    keeps it, which is not the same thing — a control map's ``config.json`` lands in a
    directory named after the checkpoint, not one named after the repository.
    """

    component: Component
    target: Path
    label: str = ""
    #: Empty means the repository's default branch, which is what a recipe names.
    revision: str = ""
    #: Where the repository's root lands when the file is not kept at its repository path.
    #: The library re-creates that path under wherever it is given, so a renamed file is
    #: moved off ``landed`` rather than asked of the library.
    root: Path | None = None

    @property
    def local_dir(self) -> Path:
        """What the library is handed as ``local_dir``: ``root``, or the target minus one
        parent per part of the repository path."""
        if self.root is not None:
            return self.root
        here = self.target
        for _ in Path(self.component.path).parts:
            here = here.parent
        return here

    @property
    def landed(self) -> Path:
        """Where the library leaves the file — the target, unless the placement renames."""
        return self.local_dir / self.component.path


@dataclass(frozen=True)
class Placed:
    """One file of a pool: what it costs, and whether the pool has it."""

    placement: Placement
    size: int
    present: bool

    @property
    def to_fetch(self) -> bool:
        return not self.present


@dataclass(frozen=True)
class Tree:
    """What filling a pool would do.

    Presence is answered by the pool, not by the hub cache: a copy of the file in
    ``models--*`` that is not in the pool is no use to a load, which is the whole reason a
    pool is not a recipe.
    """

    wanted: tuple[Placed, ...]
    free: int

    @property
    def needed(self) -> tuple[Placed, ...]:
        return tuple(one for one in self.wanted if one.to_fetch)

    @property
    def bytes_needed(self) -> int:
        return sum(one.size for one in self.needed)

    @property
    def fits(self) -> bool:
        return self.free >= self.bytes_needed + HEADROOM


def plan_tree(items: Sequence[Placement], into: Path) -> Tree:
    """What every file of a pool costs, and whether it is already there.

    One request per file the pool has not got, so a complete pool plans with
    ``$HF_HUB_OFFLINE`` set. The free space is the pool's own, which is a different
    filesystem in the common container where the store is one volume.
    """
    wanted = []
    for one in items:
        if one.target.is_file():
            wanted.append(Placed(one, one.target.stat().st_size, True))
            continue
        try:
            answer = hf_hub_download(one.component.repo_id, one.component.path,
                                     revision=one.revision or None, dry_run=True)
        except Exception as problem:
            raise _refusal(problem, one.component, one.label) from problem
        wanted.append(Placed(one, int(answer.file_size or 0), False))
    return Tree(wanted=tuple(wanted), free=free_space(into))


def fetch_tree(items: Sequence[Placement], into: Path, *, planned: Tree | None = None,
               on_progress: Callable[[int, int, Component], None] | None = None,
               show: bool = True) -> int:
    """Write what the pool has not got, and answer the bytes asked for.

    ``into`` is refused before anything is fetched, because a pool that cannot be written
    can still be served from — that is a read-only ``/models`` in a container, which is a
    way of running we support. Each file lands where the entry says, so a control map's
    three files sit in the one directory ``transformers`` is then pointed at.
    """
    todo = planned if planned is not None else plan_tree(items, into)
    if todo.needed:
        if refusal := write_refusal(into):
            raise FetchError(f"{refusal}: a pool that cannot be written can be served "
                             f"from and listed, but nothing is fetched into it",
                             "read-only")
        if not todo.fits:
            raise FetchError(
                f"needs {todo.bytes_needed / GB:.2f} GB plus {HEADROOM / GB:.0f} GB of "
                f"room, and there is {todo.free / GB:.2f} GB free in {into}", "no-space")

    for one in todo.needed:
        placed = one.placement
        watch = _AbortWatch()
        watch.start()
        try:
            hf_hub_download(placed.component.repo_id, placed.component.path,
                            revision=placed.revision or None,
                            local_dir=str(placed.local_dir),
                            tqdm_class=_bar(on_progress, placed.component, show=show,
                                            cancel=watch.cancel))
        except Exception as problem:
            raise _refusal(problem, placed.component, placed.label) from problem
        finally:
            watch.finish()
        if placed.landed != placed.target:
            # `os.replace` blames the source for a missing destination directory.
            placed.target.parent.mkdir(parents=True, exist_ok=True)
            placed.landed.replace(placed.target)
            prune(placed.landed, placed.local_dir)

    absent = [str(one.placement.target) for one in todo.needed
              if not one.placement.target.is_file()]
    if absent:
        raise FetchError(f"fetched, and still not there: {', '.join(absent)}", "not-found")
    return todo.bytes_needed


def registry_files(repo: str, *, revision: str = "") -> list[str]:
    """Every path a repository holds, as it is right now, sorted.

    Asked before a byte is moved, because a repository that holds a LoRA usually holds more
    than one: the listing is what lets the tool ask which file the caller meant instead of
    picking one. It costs one HTTPS request and no disk.
    """
    try:
        return sorted(list_repo_files(repo, revision=revision or None))
    except Exception as problem:
        raise _refusal(problem, Component("lora", "", repo), label="lora") from problem


def resolve(component: Component, root: Path) -> str | None:
    """The file a component names, or ``None`` when it is not on this machine. A
    component that named a path is that path, if it exists."""
    if component.local:
        path = Path(component.path)
        return str(path) if path.is_file() else None
    found = try_to_load_from_cache(component.repo_id, component.path,
                                   cache_dir=str(root))
    if isinstance(found, str):
        return found
    # Absent at the revision ``refs/main`` names is not absent from the store: a file
    # downloaded before the repository moved on lives in an older snapshot.
    return _newest_snapshot(root, component.repo_id, component.path)


def _newest_snapshot(root: Path, repo: str, path: str) -> str | None:
    """Where the snapshot of ``repo`` most recently written holds ``path``, if any
    does. Disk only."""
    folder = root / repo_folder_name(repo_id=repo, repo_type="model") / "snapshots"
    inside = Path(*path.split("/"))
    copies: list[tuple[float, str]] = []
    try:
        revisions = list(folder.iterdir())
    except OSError:
        return None
    for revision in revisions:
        one = revision / inside
        try:
            held = one.stat()
        except OSError:  # absent here, or a blob pruned from under the symlink
            continue
        if stat.S_ISREG(held.st_mode):
            copies.append((held.st_mtime, str(one)))
    return max(copies)[1] if copies else None

STATUS = {"no-entry": 400, "no-spec": 400, "bad-name": 400, "ambiguous": 400,
          "not-found": 404, "gated": 403, "empty-pool": 409, "read-only": 409,
          "no-space": 409, "offline": 503}


class FetchError(Exception):
    """A component that cannot be fetched, in the words a caller shows.

    ``kind`` outlives the message: a transport turns it into a status code.
    """

    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind

    @property
    def http_status(self) -> int:
        return STATUS.get(self.kind, 500)


def _refusal(problem: Exception, component: Component, label: str = "") -> FetchError:
    """What went wrong, naming the repository and the file inside it.

    ``label`` is what to call the thing that failed. A recipe's component is a role, so
    that is the default; a pool's is an entry nobody reaches by flag.

    The order of the tests is the exception hierarchy: a gated repo is a kind of missing
    repo, offline mode and an unreachable registry both arrive as
    ``LocalEntryNotFoundError``, and ``HfHubHTTPError`` subclasses ``OSError``, so the
    disk case is last.
    """
    named = (f"{component.repo_id}:{component.path}" if component.path
             else component.repo_id)
    where = f"{named} (the {label or role_label(component.role)})"
    if isinstance(problem, hub_errors.GatedRepoError):
        return FetchError(f"{where} is behind a licence: accept its terms on Hugging "
                          f"Face, then set HF_TOKEN", "gated")
    if isinstance(problem, hub_errors.LocalEntryNotFoundError):
        return FetchError(f"{where} is not in the store and cannot be fetched now: "
                          f"offline mode ($HF_HUB_OFFLINE) or no route to the registry",
                          "offline")
    if isinstance(problem, (hub_errors.RepositoryNotFoundError,
                            hub_errors.HFValidationError)):
        return FetchError(f"no repository {component.repo_id!r}, for {where}",
                          "not-found")
    if isinstance(problem, hub_errors.RevisionNotFoundError):
        return FetchError(f"no such revision of {component.repo_id}, for {where}",
                          "not-found")
    if isinstance(problem, hub_errors.EntryNotFoundError) or isinstance(
            problem, hub_errors.RemoteEntryNotFoundError):
        return FetchError(f"no file {component.path!r} in {component.repo_id}, "
                          f"for {where}", "not-found")
    if isinstance(problem, hub_errors.HfHubHTTPError):
        return FetchError(f"{where}: {problem}", "registry")
    if isinstance(problem, OSError):
        return FetchError(f"{where}: the store cannot be written — {problem}", "disk")
    raise problem


@dataclass(frozen=True)
class Wanted:
    """One component of a plan: what it costs, and whether it is already here."""

    component: Component
    size: int
    present: bool

    @property
    def to_fetch(self) -> bool:
        return not self.present and not self.component.local


@dataclass(frozen=True)
class Plan:
    """What a download would do: the bytes, the free space, and what cannot be fetched."""

    wanted: tuple[Wanted, ...]
    free: int

    @property
    def needed(self) -> tuple[Wanted, ...]:
        return tuple(one for one in self.wanted if one.to_fetch)

    @property
    def bytes_needed(self) -> int:
        return sum(one.size for one in self.needed)

    @property
    def stranded(self) -> tuple[Wanted, ...]:
        """Recipe paths that are not there — no registry holds them."""
        return tuple(one for one in self.wanted
                     if one.component.local and not one.present)

    @property
    def fits(self) -> bool:
        return self.free >= self.bytes_needed + HEADROOM


def free_space(root: Path) -> int:
    """Bytes free where ``root`` is, or will be, written."""
    return shutil.disk_usage(_existing(root)).free


def _existing(root: Path) -> Path:
    """``root``, or the directory it would have to be created in."""
    while not root.is_dir() and root != root.parent:
        root = root.parent
    return root


def prune(unit: Path, stop: Path) -> None:
    """Take away the directories ``unit`` needed to exist, now that it is gone, stopping at
    ``stop``. A file that arrived through ``esrgan/`` or ``loras/`` should not leave the
    directory holding an empty folder that reads as something of its own."""
    here = unit.parent
    while here != stop and here.is_dir() and not any(here.iterdir()):
        here.rmdir()
        here = here.parent


def write_refusal(root: Path) -> str | None:
    """Why nothing can be written to this store, or ``None`` when it can.

    A store mounted read-only is a thing people do on purpose — the container's
    ``/models`` once the downloads are done — and both a load and a listing work fine
    from it, so only the two actions that write ask. The nearest existing directory is
    the one asked, since the store itself need not exist yet.

    A courtesy, not a promise: an ACL or an idmapped mount answers wrong either way, and
    a write that goes ahead anyway fails into ``_refusal``.
    """
    somewhere = _existing(root)
    return None if os.access(somewhere, os.W_OK) else f"{somewhere} cannot be written"


def plan(components: Mapping[str, Component], root: Path) -> Plan:
    """What every component costs, and whether the store has it.

    One request per component not already on disk, which is what lets a plan work with
    ``$HF_HUB_OFFLINE`` set. ``local_files_only`` is not used: a file nobody has still
    has to be sized.
    """
    wanted: list[Wanted] = []
    for component in components.values():
        if component.local:
            here = Path(component.path)
            wanted.append(Wanted(component, here.stat().st_size if here.is_file() else 0,
                                 here.is_file()))
            continue
        # Offline first, as a load is: what is here is not asked of the registry, in
        # either of the shapes a writer leaves it in.
        found = resolve(component, root)
        if found is not None:
            wanted.append(Wanted(component, Path(found).stat().st_size, True))
            continue
        try:
            answer = hf_hub_download(component.repo_id, component.path,
                                     cache_dir=str(root), dry_run=True)
        except Exception as problem:
            raise _refusal(problem, component) from problem
        wanted.append(Wanted(component, int(answer.file_size or 0),
                             bool(answer.is_cached)))
    return Plan(wanted=tuple(wanted), free=free_space(root))


def _bar(on_progress: Callable[[int, int, Component], None] | None,
         component: Component, *, show: bool,
         cancel: Callable[[], None] | None = None) -> type[tqdm]:
    """A ``tqdm`` for one file's transfer, with a hook into it.

    A raise from ``on_progress`` aborts the transfer, which is how a caller cancels one
    — when the bar is updated on the thread making the call, which is how a plain HTTP
    download updates it. A Xet download updates it on the library's own reporting thread
    instead, where a raise aborts nothing and only prints; there the bar hands the
    cancellation to ``cancel`` and goes quiet, and the ``_AbortWatch`` beside this call
    stops the transfer with the one lever that reaches it. Bytes are counted here
    because a disabled ``tqdm`` stops counting, and ``show=False`` must not cost a job
    its progress or a caller its cancel.
    """
    class Following(tqdm):
        def __init__(self, *args, total=None, initial=0, **kwargs):
            self.total_bytes = int(total or 0)
            self.transferred = int(initial or 0)
            # The thread that makes the transfer is the one that hears a raise.
            self.transfer_thread = threading.current_thread()
            self.stopped = False
            kwargs.setdefault("disable", not show)
            kwargs.setdefault("unit", "B")
            kwargs.setdefault("unit_scale", True)
            super().__init__(*args, total=total, initial=initial, **kwargs)

        def update(self, count=None):
            result = super().update(count)
            self.transferred += int(count or 0)
            if on_progress is None or self.stopped:
                return result
            try:
                on_progress(self.transferred, self.total_bytes, component)
            except BaseException:
                if cancel is None or threading.current_thread() is self.transfer_thread:
                    raise
                self.stopped = True
                cancel()
            return result

    return Following


class _AbortWatch(threading.Thread):
    """Stops a transfer that cannot hear the raise, from a thread that can.

    Xet reports progress on its own thread, where a cancelled caller's exception
    reaches neither the thread blocked in the transfer nor anyone else. The lever that
    does reach is the one ``huggingface_hub`` pulls on Ctrl+C: aborting the session
    cancels every in-flight Rust operation, and the next fetch gets a fresh one. This
    thread — not that callback — pulls it, so no runtime is aborted from inside its own
    callback; what survives is a ``<etag>.<incomplete>`` scratch file, never a
    half-file that loads.

    One download runs at a time in this process, which is what lets one abort stand for
    the one file: the job queue holds a single worker, and the CLI is another process.
    """

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self._cancel = threading.Event()
        self._finished = threading.Event()

    def run(self) -> None:
        while not self._cancel.wait(0.1) and not self._finished.is_set():
            pass
        if not self._finished.is_set():
            abort_xet_session()

    def cancel(self) -> None:
        self._cancel.set()

    def finish(self) -> None:
        self._finished.set()


def fetch(components: Mapping[str, Component], root: Path, *,
          on_progress: Callable[[int, int, Component], None] | None = None,
          show: bool = True, planned: Plan | None = None) -> dict[str, str]:
    """Fetch what the store has not got, and answer role -> path for all of it. A recipe
    partly here fetches only the rest; a recipe's own path is never fetched, and if it is
    missing there is nowhere to fetch it from.

    ``planned`` is a plan the caller has already shown somebody, so the registry is not
    asked the same questions twice.
    """
    todo = planned if planned is not None else plan(components, root)
    if todo.stranded:
        raise FetchError(
            "\n".join(["no registry holds a recipe's own file paths, so these cannot "
                        "be fetched from a registry"]
                      + [f"  {role_label(one.component.role):16s} {one.component}"
                         for one in todo.stranded]), "local-missing")
    if todo.needed:
        if refusal := write_refusal(root):
            raise FetchError(f"{refusal}: a store that is read-only can be served from "
                             f"and listed, but nothing can be fetched into it", "read-only")
        if not todo.fits:
            raise FetchError(
                f"needs {todo.bytes_needed / GB:.2f} GB plus {HEADROOM / GB:.0f} GB of "
                f"room, and the store has {todo.free / GB:.2f} GB free", "no-space")

    for one in todo.needed:
        watch = _AbortWatch()
        watch.start()
        try:
            hf_hub_download(one.component.repo_id, one.component.path,
                            cache_dir=str(root),
                            tqdm_class=_bar(on_progress, one.component, show=show,
                                            cancel=watch.cancel))
        except Exception as problem:
            raise _refusal(problem, one.component) from problem
        finally:
            watch.finish()

    resolved = {role: resolve(component, root) for role, component in components.items()}
    unseen = [role for role, one in resolved.items() if one is None]
    if unseen:
        for role in unseen:
            component = components[role]
            if component.local:
                continue
            try:
                hf_hub_download(component.repo_id, component.path, cache_dir=str(root),
                                tqdm_class=_bar(on_progress, component, show=show))
            except Exception as problem:
                raise _refusal(problem, component) from problem
            resolved[role] = resolve(component, root)
        unseen = [role for role, one in resolved.items() if one is None]
    if unseen:
        raise FetchError(f"{', '.join(role_label(role) for role in unseen)}: fetched, and "
                         f"still not in the store", "not-found")
    return {role: str(one) for role, one in resolved.items()}

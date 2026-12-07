"""CLI ``models``: the recipes on this machine, the checkpoints they name, fetching what
is missing, and putting the files back.

``list`` and ``show`` read the recipe directories and the store, load nothing and fetch
nothing. What is not here is reported as not here, with the repository and path it would
have to come from, because those are usually somebody else's files and that is the answer
wanted. ``download`` is the one action that reaches the registry, and says so before it
writes anything. ``rm`` is the one that deletes, and it deletes the bytes rather than an
index entry: the recipe stays, since it is configuration rather than a download, and the
listing goes back to reading the disk.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import scan_cache_dir
from huggingface_hub.errors import CacheNotFound, CorruptedCacheException
from huggingface_hub.utils import CachedFileInfo, HFCacheInfo

from .hub import (GB, FetchError, Placement, cache_root, fetch, fetch_tree, plan,
                  plan_tree, write_refusal)
from .manager import presence, resolve
from .pools import Pool, load_pools
from .recipes import Component, Recipe, RecipeIndex, flag_of, role_label, wire_options


def _entry(recipe: Recipe, complete: bool) -> str:
    size = f"{recipe.size:6.2f} GB" if recipe.size else " " * 9
    return f"{recipe.short:34s}  {recipe.medium_hint:5s}  {size}  {'here' if complete else 'incomplete'}"


def _record(recipe: Recipe, root) -> dict:
    result = presence(recipe, root)
    return {"name": recipe.short, "full_name": recipe.name, "family": recipe.family,
            "registry": recipe.registry,
            "file": str(recipe.source), "medium": recipe.medium_hint,
            "size_gb": recipe.size, "complete": result.complete,
            "components": {role: {"source": str(one), "path": one.path,
                                  "repo": one.repo_id, "local": one.local,
                                  "file": result.files.get(role)}
                           for role, one in recipe.components.items()},
            "defaults": wire_options(recipe.options)}


def _shown(recipe: Recipe, root) -> str:
    """One recipe, each file it names, and where each was found."""
    result = presence(recipe, root)
    lines = [recipe.short, f"{recipe.source} — {recipe.registry}, "
                          f"{len(recipe.components)} checkpoints",
             f"store: {root}"]
    for role, component in recipe.components.items():
        found = result.files.get(role)
        lines.append(f"  {role}")
        lines.append(f"    {component}")
        lines.append(f"    {'found: ' + found if found else 'not in the store'}")
    if recipe.options:
        options = ", ".join(f"{one}={recipe.options[one]}" for one in sorted(recipe.options))
        lines.append(f"  defaults, the recipe's rather than the engine's: {options}")
    return "\n".join(lines)


def _listing(index: RecipeIndex, root, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"store": str(root),
                          "recipes": [_record(recipe, root)
                                      for recipe in index.recipes]}, indent=2))
        return
    print(f"{len(index.recipes)} recipes, store: {root}")
    for recipe in index.recipes:
        print(_entry(recipe, presence(recipe, root).complete))


def _size(n: int) -> str:
    return f"{n / GB:.2f} GB"


def _plan_record(todo, recipe: Recipe, root) -> dict:
    return {"name": recipe.short, "store": str(root),
            "components": [{"role": one.component.role, "source": str(one.component),
                            "repo": one.component.repo_id, "path": one.component.path,
                            "bytes": one.size, "present": one.present}
                           for one in todo.wanted],
            "fetch": [one.component.role for one in todo.needed],
            "bytes_to_write": todo.bytes_needed,
            "free_bytes": todo.free,
            "fits": todo.fits}


def _planned(recipe: Recipe, todo, root) -> str:
    """What a download would do, before it does any of it."""
    lines = [f"{recipe.short}: {len(todo.needed)} of {len(todo.wanted)} checkpoints to "
             f"fetch into {root}"]
    for one in todo.wanted:
        # What is missing leads the line: this is read to decide whether to fetch.
        state = ("here" if one.present else
                 "path, not here" if one.component.local else
                 f"fetch {_size(one.size)}")
        lines.append(f"  {state:15s} {role_label(one.component.role):16s} "
                     f"{one.component}")
    lines.append(f"{_size(todo.bytes_needed)} to write, {_size(todo.free)} free in {root}"
                 + ("" if todo.fits else "  — not enough room"))
    return "\n".join(lines)


def _cancelled(root) -> SystemExit:
    """Ctrl-C is expected mid-transfer, so it says what survives it."""
    return SystemExit("cancelled: nothing half-written is a checkpoint — what did not "
                      f"finish stays in {root} as an .incomplete scratch file")


def _download(recipe: Recipe, root, *, dry_run: bool, as_json: bool, store_flag: str,
              show: bool = True) -> None:
    """Fetch what the store has not got. The only action here that reaches the network."""
    try:
        todo = plan(recipe.components, root)
    except KeyboardInterrupt:
        raise _cancelled(root) from None
    except FetchError as problem:
        # What went wrong names the repository and the file, never this machine's
        # directory: that is the CLI's to say, and this is where it belongs.
        raise SystemExit(f"models download: {problem}\nstore: {root}") from None

    if dry_run:
        print(json.dumps(_plan_record(todo, recipe, root), indent=2) if as_json
              else _planned(recipe, todo, root))
        if todo.needed and (refusal := write_refusal(root)):
            print(f"  and {refusal}, so this cannot be fetched here")
        if not todo.fits or (todo.needed and write_refusal(root)):
            raise SystemExit(1)
        return

    if as_json:
        show = False
    else:
        print(_planned(recipe, todo, root))
    try:
        files = fetch(recipe.components, root, show=show, planned=todo)
    except KeyboardInterrupt:
        raise _cancelled(root) from None
    except FetchError as problem:
        raise SystemExit(f"models download: {problem}\nstore: {root}") from None

    if as_json:
        print(json.dumps({"name": recipe.short, "full_name": recipe.name,
                          "store": str(root), "bytes_written": todo.bytes_needed,
                          "components": files}, indent=2))
        return
    print(f"here now: {len(files)} of {len(recipe.components)} checkpoints")
    if store_flag:
        print(f"serve it with: thenoise serve --recipe {recipe.short} "
              f"--store-dir {store_flag}")
    else:
        print(f"serve it with: thenoise serve --recipe {recipe.short}")


def _spellings(roles) -> dict[str, str]:
    """Every way a caller might name role ``role`` in a ``--keep``.

    The recipe's own word (``main``, ``dit_low``, ``extra:style``) and the flag it is
    reached by on the command line (``dit``, ``dit-low``), under either spelling of the
    separator, because ``--keep`` is typed at a keyboard and the recipe is read out of a
    file.
    """
    found: dict[str, str] = {}
    for role in roles:
        for word in (role, flag_of(role)):
            lowered = word.lower().lstrip("-")
            for spelling in (lowered, lowered.replace("-", "_"), lowered.replace("_", "-")):
                found[spelling] = role
    return found


def _scan(root: Path) -> tuple[dict[str, CachedFileInfo], HFCacheInfo | None]:
    """The store as its own scanner sees it: every cached file, by snapshot path.

    Deleting is left to that scanner because it is what knows a snapshot entry is a
    symlink to a blob, which blobs two revisions of one repository share, and where a
    cache-wide shared blob store keeps the bytes. Its strategy also removes the symlinks
    before the blobs, so an interrupted removal leaves a store that still reads. A store
    that is not there is an empty one: removing nothing from it is not a failure.
    """
    try:
        cache = scan_cache_dir(str(root))
    except CacheNotFound:
        return {}, None
    except CorruptedCacheException as problem:
        raise SystemExit(f"models rm: {root} cannot be walked as a store: {problem}") from None
    return {str(one.file_path): one
            for repo in cache.repos
            for revision in repo.revisions
            for one in revision.files}, cache


def _choosen(recipe: Recipe, root: Path, keep: list[str], entries: dict):
    """Which checkpoints of ``recipe`` are to go, which are kept, and which are not here.

    The store's own boundary is the only guard: a component naming somebody's file is
    theirs to remove. That a part another recipe also names goes with it is the caller's
    doing — the other recipe then reads as incomplete, and loading it is refused with the
    parts named, which is a state the listing already speaks.
    """
    kept = _spellings(recipe.components)
    wanted = [one.lower().lstrip("-").replace("-", "_") for one in keep]
    if unknown := [one for one in wanted if one not in kept]:
        raise SystemExit(f"models rm: {recipe.short} has no {' nor '.join(unknown)} "
                         f"checkpoint — it has {', '.join(recipe.components)}")
    held = {kept[one] for one in wanted}
    going, left, absent = [], [], []
    for role, component in recipe.components.items():
        if role in held:
            left.append((role, component))
            continue
        found = resolve(component, root)
        if found is None:
            absent.append(role)
        elif not Path(found).is_relative_to(root):
            absent.append(f"{role} (a path, not the store's)")
        elif found not in entries:
            absent.append(f"{role} (not what the store lists)")
        else:
            going.append((role, component, entries[found]))
    return going, left, absent


def _removed(recipe: Recipe, root, going, left, absent, *, freed: int, shared: int,
             named_by: list[str], planned: bool) -> str:
    """One line per checkpoint, then the bytes, then who else is now exposed."""
    verb = "would delete" if planned else "deleted"
    lines = [f"{recipe.short}: {verb} {len(going)} of {len(recipe.components)} checkpoints "
             f"from {root}"]
    for role, component, info in going:
        lines.append(f"  {verb:12s} {role_label(role):16s} {component}  "
                     f"{info.size_on_disk / GB:.2f} GB")
    for role, component in left:
        lines.append(f"  {'kept':12s} {role_label(role):16s} {component}")
    tail = f"{freed / GB:.2f} GB {'would free' if planned else 'freed'}"
    if shared:
        tail += f", {shared / GB:.2f} GB stays: another revision shares those bytes"
    if absent:
        tail += f", {len(absent)} not here"
    lines.append(tail)
    if named_by:
        lines.append(f"named by: {', '.join(named_by)} — "
                     f"{'it reads' if len(named_by) == 1 else 'they read'} as incomplete now")
    return "\n".join(lines)


def _remove(recipe: Recipe, index: RecipeIndex, root: Path, keep: list[str], *,
            dry_run: bool, as_json: bool) -> None:
    """Put the checkpoints a recipe names back; the recipe itself stays, since it is
    configuration rather than a download and the listing reads the disk either way."""
    entries, cache = _scan(root)
    going, left, absent = _choosen(recipe, root, keep, entries)
    if going and not dry_run and (refusal := write_refusal(root)):
        raise SystemExit(f"models rm: {refusal}, so nothing was removed")
    strategy = cache.delete_files(*[one[2] for one in going]) if going else None
    freed = strategy.expected_freed_size if strategy else 0
    shared = sum(one[2].size_on_disk for one in going) - freed
    sources = {str(one) for _, one, _ in going}
    named_by = [other.short for other in index.recipes
                if other.name != recipe.name
                and any(str(one) in sources for one in other.components.values())]

    if strategy and not dry_run:
        strategy.execute()

    if as_json:
        print(json.dumps({"name": recipe.short, "full_name": recipe.name,
                          "store": str(root), "dry_run": dry_run,
                          "bytes_freed": freed, "bytes_shared": shared,
                          "removed": [{"role": role, "source": str(component),
                                       "file": str(info.file_path),
                                       "bytes": info.size_on_disk}
                                      for role, component, info in going],
                          "kept": [role for role, _ in left], "absent": absent,
                          "named_by": named_by}, indent=2))
        return

    print(_removed(recipe, root, going, left, absent, freed=freed, shared=shared,
                   named_by=named_by, planned=dry_run))
    if not dry_run and going:
        print(f"bring it back with: thenoise models download {recipe.short}")


# ------------------------------------------------------------------- pools of checkpoints

def _units(entry, into: Path) -> list[Path]:
    """What to speak of, and to delete: a checkpoint's directory, or each loose file.

    A control map is a directory the engine loads whole, so ``rtdetr_r18vd`` is the unit
    a caller cares about; a pixel upscaler is the file itself.
    """
    units = []
    for part in entry.checkpoints:
        if part.directory:
            units.append(into / part.directory)
        else:
            units.extend(part.paths(into))
    return units


def _prune(unit: Path, into: Path) -> None:
    """Take away the directories the file's own path had made, now that it is gone. A net
    that landed in ``esrgan/`` should not leave the pool holding an empty folder that
    reads as something of its own."""
    here = unit.parent
    while here != into and here.is_dir() and not any(here.iterdir()):
        here.rmdir()
        here = here.parent


def _bytes_of(unit: Path) -> int:
    if unit.is_file():
        return unit.stat().st_size
    return sum(one.stat().st_size for one in unit.rglob("*") if one.is_file())


def _placements(pool: Pool, entries, into: Path) -> list[Placement]:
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


def _pool_entry_line(entry, into: Path, width: int) -> str:
    size = f"{entry.size:6.2f} GB" if entry.size else " " * 9
    state = "here" if entry.here(into) else "not here"
    return f"  {entry.id:{width}s}  {size}  {state:8s}  {entry.note}"


def _unmanaged(pool: Pool, into: Path) -> list[str]:
    """What is in the pool but came from no manifest: a net or a checkpoint the user put
    there. The engine offers those too, so a listing that showed only the manifest's own
    entries would read as "nothing here" over a full directory."""
    named = {one.relative_to(into).parts[0] for entry in pool.entries
             for part in entry.checkpoints for one in part.paths(into)}
    if not into.is_dir():
        return []
    return sorted(one.name for one in into.iterdir()
                  if one.name not in named and not one.name.startswith("."))


def _extras_record(pool: Pool, into: Path) -> dict:
    return {"pool": pool.name, "directory": str(into), "note": pool.note,
            "manifest": str(pool.source), "unmanaged": _unmanaged(pool, into),
            "entries": [{"id": one.id, "default": one.default, "size_gb": one.size,
                         "present": one.here(into), "note": one.note,
                         "checkpoints": [{"repo": part.repo, "directory": part.directory,
                                          "files": list(part.files), "size_gb": part.size,
                                          "missing": [str(one) for one in part.paths(into)
                                                      if not one.is_file()]}
                                         for part in one.checkpoints]}
                        for one in pool.entries]}


def _extras(pools, root, as_json: bool) -> None:
    """Every pool, and which of its entries are on disk."""
    if as_json:
        print(json.dumps({"store": str(root),
                          "pools": [_extras_record(one, one.directory(str(root)))
                                    for one in pools]}, indent=2))
        return
    if not pools:
        print("no pools are shipped here")
        return
    for pool in pools:
        into = pool.directory(str(root))
        print(f"{pool.name}: {into}")
        width = max(len(one.id) for one in pool.entries)
        for entry in pool.entries:
            print(_pool_entry_line(entry, into, width))
        if other := _unmanaged(pool, into):
            print(f"  also here, from no manifest: {', '.join(other)}")


def _pool_planned(pool: Pool, entries, todo, into: Path) -> str:
    lines = [f"{pool.name}: {len(todo.needed)} of {len(todo.wanted)} files to fetch "
             f"into {into}"]
    for one in todo.wanted:
        state = "here" if one.present else f"fetch {_size(one.size)}"
        lines.append(f"  {state:15s} {one.placement.component}")
    lines.append(f"{_size(todo.bytes_needed)} to write, {_size(todo.free)} free in {into}"
                 + ("" if todo.fits else "  — not enough room"))
    return "\n".join(lines)


def _download_pool(pool: Pool, entries, into: Path, *, dry_run: bool, as_json: bool,
                   store_flag: str, show: bool = True) -> None:
    """Fetch a pool's checkpoints. The files land where the engine looks by default, so
    nothing has to be pointed at them afterwards."""
    items = _placements(pool, entries, into)
    try:
        todo = plan_tree(items, into)
    except KeyboardInterrupt:
        raise _cancelled(into) from None
    except FetchError as problem:
        raise SystemExit(f"models download: {problem}\npool: {into}") from None

    named = ", ".join(one.id for one in entries)
    if dry_run:
        print(json.dumps({"pool": pool.name, "directory": str(into), "asked": named,
                          "files": [{"source": str(one.placement.component),
                                     "file": str(one.placement.target), "bytes": one.size,
                                     "present": one.present} for one in todo.wanted],
                          "bytes_to_write": todo.bytes_needed, "free_bytes": todo.free,
                          "fits": todo.fits}, indent=2) if as_json
              else _pool_planned(pool, entries, todo, into))
        if todo.needed and (refusal := write_refusal(into)):
            print(f"  and {refusal}, so this cannot be fetched here")
        if not todo.fits or (todo.needed and write_refusal(into)):
            raise SystemExit(1)
        return

    if as_json:
        show = False
    else:
        print(_pool_planned(pool, entries, todo, into))
    try:
        fetch_tree(items, into, planned=todo, show=show)
    except KeyboardInterrupt:
        raise _cancelled(into) from None
    except FetchError as problem:
        raise SystemExit(f"models download: {problem}\npool: {into}") from None

    if as_json:
        print(json.dumps({"pool": pool.name, "directory": str(into), "asked": named,
                          "bytes_written": todo.bytes_needed,
                          "files": [str(one.placement.target) for one in todo.wanted]},
                         indent=2))
        return
    files = "file" if len(todo.wanted) == 1 else "files"  # "1 files" is not English
    print(f"here now: {len(todo.wanted)} {files} in {into}")
    print(f"serve {'--store-dir ' + store_flag + ' ' if store_flag else ''}"
          f"reads them from there")


def _removed_pool(pool: Pool, entries, into: Path, going, absent, freed, needed_by,
                  *, planned: bool) -> str:
    verb = "would delete" if planned else "deleted"
    words = "checkpoint" if len(going) == 1 else "checkpoints"
    lines = [f"{pool.name}: {verb} {len(going)} {words} from {into}"]
    for unit, size, is_dir in going:
        where = str(unit.relative_to(into)) + ("/" if is_dir else "")
        lines.append(f"  {verb:12s} {where}  {_size(size)}")
    tail = f"{freed / GB:.2f} GB {'would free' if planned else 'freed'}"
    if absent:
        tail += f", {len(absent)} not here"
    lines.append(tail)
    if needed_by:
        reads = "it reads" if len(needed_by) == 1 else "they read"
        lines.append(f"also asked for by: {', '.join(needed_by)} — {reads} as "
                     f"incomplete now")
    return "\n".join(lines)


def _remove_pool(pool: Pool, entries, into: Path, *, dry_run: bool, as_json: bool) -> None:
    """Put a pool's checkpoints back.

    Only what the manifest names is ever touched: a pool is a directory a user fills by
    hand as well, and a checkpoint nobody recognises is left where it is. That taking out
    the ViTPose leaves ``pose`` and ``pose-r50vd`` both short is reported, not prevented —
    they share a file, and the caller is the one who knows which detector they want back.
    """
    if not dry_run and (refusal := write_refusal(into)):
        raise SystemExit(f"models rm: {refusal}, so nothing was removed")

    going, absent, removed = [], [], set()
    for entry in entries:
        for unit in _units(entry, into):
            if not unit.exists():
                absent.append(str(unit.relative_to(into)))
                continue
            going.append((unit, _bytes_of(unit), unit.is_dir()))
            removed.add(unit)
    freed = sum(one for _, one, _ in going)
    kept = [one.id for one in pool.entries
            if not any(one.id == entry.id for entry in entries)
            and any(unit in removed for unit in _units(one, into))]

    if not dry_run:
        for unit, _, is_dir in going:
            shutil.rmtree(unit) if is_dir else unit.unlink()
            if not is_dir:
                _prune(unit, into)

    if as_json:
        print(json.dumps({"pool": pool.name, "directory": str(into), "dry_run": dry_run,
                          "asked": [one.id for one in entries],
                          "bytes_freed": freed,
                          "removed": [str(one.relative_to(into)) for one, _, _ in going],
                          "absent": absent, "needed_by": kept}, indent=2))
        return
    print(_removed_pool(pool, entries, into, going, absent, freed, kept,
                        planned=dry_run))
    if going and not dry_run:
        print(f"bring them back with: thenoise models download {pool.name} "
              f"--variant {entries[0].id}")


def _pool_named(name: str, pools) -> Pool | None:
    """The pool a caller named, or ``None``: names are shared with the recipes."""
    want = name.strip().lower()
    return next((one for one in pools if one.name.lower() == want), None) if want else None


def _pool_shown(pool: Pool, into: Path) -> str:
    """One pool: where it is read from, and every entry that can fill it."""
    lines = [f"{pool.name} — {pool.source}", pool.note, f"directory: {into}"]
    for entry in pool.entries:
        head = f"  {entry.id}{' (default)' if entry.default else ''}"
        lines.append(f"{head:32s} {'here' if entry.here(into) else 'not here'}  "
                     f"{entry.size:.2f} GB")
        if entry.note:
            lines.append(f"      {entry.note}")
        for part in entry.checkpoints:
            landed = (f"{part.directory}/" if part.directory
                      else ", ".join(str(one.relative_to(into))
                                     for one in part.paths(into)))
            lines.append(f"      {part.repo}  ->  {landed}")
    return "\n".join(lines)


def run_models(args) -> None:
    """List what can be loaded, show one thing, fetch it, or put its files back.

    A name is answered by a recipe or by a pool, and by both at once never: a word that
    matches each of them is refused rather than guessed at.
    """
    from .recipes import load_recipes, spellings

    root = cache_root(args.store_dir)
    pools = load_pools()
    pool = _pool_named(args.name, pools)
    if args.variant and (pool is None or args.action not in ("download", "rm")):
        raise SystemExit("models: --variant names an entry of a pool, which only "
                         "download and rm of a pool have")

    if args.action == "extras":
        _extras(pools, root, args.json)
        return

    index: RecipeIndex = load_recipes(args.recipe_dir)
    if pool is not None:
        both = [one for one in index.recipes
                if args.name.strip().lower() in [one.lower() for one in spellings(one)]]
        if both:
            raise SystemExit(f"models: {args.name!r} is both a recipe "
                             f"({', '.join(one.short for one in both)}) and a pool of "
                             f"shared checkpoints. Rename one of them: neither is the "
                             f"better guess")
        if args.keep:
            raise SystemExit("models rm: a pool entry goes whole or not at all; --keep "
                             "names a checkpoint of a recipe")
        into = pool.directory(args.store_dir)
        try:
            entries = pool.get(args.variant)
        except ValueError as problem:
            raise SystemExit(f"models: {problem}") from None
        if args.action == "show":
            print(json.dumps(_extras_record(pool, into), indent=2) if args.json
                  else _pool_shown(pool, into))
            return
        if args.action == "rm":
            _remove_pool(pool, entries, into, dry_run=args.dry_run, as_json=args.json)
            return
        _download_pool(pool, entries, into, dry_run=args.dry_run, as_json=args.json,
                       store_flag=args.store_dir)
        return

    if not index.recipes:
        print("no recipes found: pass --recipe-dir", file=sys.stderr)
        raise SystemExit(1)

    if args.action == "list":
        _listing(index, root, args.json)
        return

    if args.keep and args.action != "rm":
        raise SystemExit("models rm: --keep goes with a removal")
    if not args.name:
        raise SystemExit(f"models {args.action}: names a recipe or a pool")
    try:
        recipe = index.get(args.name)
    except ValueError as problem:
        raise SystemExit(f"models: {problem}{index.searched_text()}") from None

    if args.action == "show":
        print(json.dumps(_record(recipe, root), indent=2) if args.json
              else _shown(recipe, root))
        return

    if args.action == "rm":
        _remove(recipe, index, root, args.keep, dry_run=args.dry_run, as_json=args.json)
        return

    _download(recipe, root, dry_run=args.dry_run, as_json=args.json,
              store_flag=args.store_dir)

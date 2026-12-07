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
import sys
from pathlib import Path

from huggingface_hub import scan_cache_dir
from huggingface_hub.errors import CacheNotFound, CorruptedCacheException
from huggingface_hub.utils import CachedFileInfo, HFCacheInfo

from .hub import GB, FetchError, cache_root, fetch, plan, write_refusal
from .manager import presence, resolve
from .recipes import Recipe, RecipeIndex, flag_of, role_label, wire_options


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


def run_models(args) -> None:
    """List the recipes, show one of them, or fetch one of them."""
    from .recipes import load_recipes

    index = load_recipes(args.recipe_dir)
    if not index.recipes:
        print("no recipes found: pass --recipe-dir", file=sys.stderr)
        raise SystemExit(1)
    root = cache_root(args.store_dir)

    if args.action == "list":
        _listing(index, root, args.json)
        return

    if args.keep and args.action != "rm":
        raise SystemExit("models rm: --keep goes with a removal")
    if not args.name:
        raise SystemExit(f"models {args.action}: names one recipe")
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

"""CLI ``models``: the recipes on this machine, the checkpoints they name, and fetching
what is missing.

``list`` and ``show`` read the recipe directories and the store, load nothing and fetch
nothing. What is not here is reported as not here, with the repository and path it would
have to come from, because those are usually somebody else's files and that is the answer
wanted. ``download`` is the one action that reaches the registry, and says so before it
writes anything.
"""
from __future__ import annotations

import json
import sys

from .hub import GB, FetchError, cache_root, fetch, plan
from .manager import presence
from .recipes import Recipe, RecipeIndex, role_label, wire_options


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
        if not todo.fits:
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

    _download(recipe, root, dry_run=args.dry_run, as_json=args.json,
              store_flag=args.store_dir)

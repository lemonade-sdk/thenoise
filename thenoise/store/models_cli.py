"""CLI ``models``: the recipes on this machine, and the checkpoints they name.

Reads the recipe directories and the store, loads nothing and fetches nothing. What is
not here is reported as not here, with the repository and path it would have to come
from, because those are usually somebody else's files and that is the answer wanted.
"""
from __future__ import annotations

import json
import sys

from .hub import cache_root
from .manager import presence
from .recipes import Recipe, RecipeIndex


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
            "defaults": dict(recipe.options)}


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


def run_models(args) -> None:
    """List the recipes, or show one of them."""
    from .recipes import load_recipes

    index = load_recipes(args.recipe_dir)
    if not index.recipes:
        print("no recipes found: pass --recipe-dir", file=sys.stderr)
        raise SystemExit(1)
    root = cache_root(args.store_dir)

    if args.action == "show":
        if not args.name:
            raise SystemExit("models show: names one recipe")
        try:
            recipe = index.get(args.name)
        except ValueError as problem:
            raise SystemExit(f"models: {problem}") from None
        print(json.dumps(_record(recipe, root), indent=2) if args.json
              else _shown(recipe, root))
        return

    _listing(index, root, args.json)

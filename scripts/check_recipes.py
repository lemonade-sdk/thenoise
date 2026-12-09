#!/usr/bin/env python3
"""Are the recipes still true? Sizes, liveness, and nothing written.

Every component of every recipe is asked of the registry with ``dry_run``, which answers
a file's size without fetching it. So this catches the two ways a recipe goes stale on
its own: a file upstream is gone, renamed, or has gone behind a licence, and a ``size``
field that no longer matches the bytes — nothing in the code reads ``size``, so only a
person notices when it drifts.

Roughly one request per component, so a couple of hundred for the shipped set. Run it by
hand before a release, or nightly; nothing here is worth that traffic per commit.

    .venv/bin/python scripts/check_recipes.py
    .venv/bin/python scripts/check_recipes.py --family flux --json
    .venv/bin/python scripts/check_recipes.py --store-dir /models --only Krea-2

``--pools`` asks the same questions of ``pools/``, which is the other place a file is named
and a size is written by hand: one request per file of every checkpoint, so twenty-two for
what ships, and none at all once the pool is full.

A gated repository is not a broken recipe: it needs ``HF_TOKEN`` and says whose terms to
accept. It is reported as ``gated`` and does not fail the run unless ``--strict`` asks.
A component that is a path is somebody's file, so nothing is asked of any registry; it
counts as neither.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from thenoise.store.hub import (GB, FetchError, Placement, cache_root, plan, plan_tree)
from thenoise.store.pools import load_pools
from thenoise.store.recipes import Component, built_in_dir, load_recipes, role_label

#: How far a declared ``size`` may sit from the bytes before it is worth a line.
SIZE_TOLERANCE = 0.03

#: Half of the last digit the field carries. A 64 MB net written as ``0.06`` GB is 3.7%
#: off by rounding alone, so a relative tolerance alone reports every small file.
SIZE_ROUNDING = 0.005 * GB


def _ask(component, root: Path) -> dict:
    """One component as the registry answers it: its size, or the refusal."""
    if component.local:
        return {"component": str(component), "role": component.role, "path": True}
    try:
        todo = plan({component.role: component}, root)
    except FetchError as problem:
        return {"component": str(component), "role": component.role,
                "kind": problem.kind, "why": str(problem)}
    one = todo.wanted[0]
    return {"component": str(component), "role": component.role, "bytes": one.size,
            "cached": one.present}


def _line(answer: dict) -> str:
    state = ("path" if answer.get("path") else answer.get("kind", "ok"))
    if "why" in answer:
        return f"  {state:6s} {role_label(answer['role']):16s} {answer['why']}"
    size = "" if "bytes" not in answer else f"  {answer['bytes'] / GB:7.2f} GB"
    return (f"  {state:6s} {role_label(answer['role']):16s} {answer['component']}"
            f"{size}{'  (cached)' if answer.get('cached') else ''}")


def _drift(recipe, answers) -> str | None:
    """The declared size against the bytes, when they disagree by more than rounding."""
    bytes_up = sum(one.get("bytes", 0) for one in answers)
    if not recipe.size or not bytes_up or any("kind" in one for one in answers):
        return None                      # a missing file explains any difference
    declared = recipe.size * GB
    if (abs(bytes_up - declared) > SIZE_ROUNDING
            and abs(bytes_up - declared) / bytes_up > SIZE_TOLERANCE):
        return (f"{recipe.short}: the recipe says {recipe.size:.2f} GB, upstream it is "
                f"{bytes_up / GB:.2f} GB")
    return None


def _ask_checkpoint(entry, part, into: Path) -> dict:
    """One checkpoint of an entry, asked of the registry file by file."""
    items = [Placement(Component(entry.id, name, part.repo), target,
                       f"{entry.id} checkpoint")
             for name, target in zip(part.files, part.paths(into))]
    try:
        todo = plan_tree(items, into)
    except FetchError as problem:
        return {"checkpoint": part.repo, "kind": problem.kind, "why": str(problem)}
    return {"checkpoint": part.repo, "bytes": sum(one.size for one in todo.wanted),
            "declared": part.size, "here": all(one.present for one in todo.wanted)}


def _pool_drift(pool, entry, bytes_up: int) -> str | None:
    """The manifest's ``size`` against the bytes, per entry."""
    if not entry.size or not bytes_up:
        return None
    declared = sum(one.size for one in entry.checkpoints) * GB
    if (abs(bytes_up - declared) > SIZE_ROUNDING
            and abs(bytes_up - declared) / bytes_up > SIZE_TOLERANCE):
        return (f"{pool.name}/{entry.id}: the manifest says {entry.size:.2f} GB, upstream "
                f"it is {bytes_up / GB:.2f} GB")
    return None


def _pool_line(answer: dict) -> str:
    if "why" in answer:
        return f"  {answer['kind']:6s} {answer['why']}"
    return (f"  {'ok':6s} {answer['checkpoint']:44s} "
            f"{answer['bytes'] / GB:7.2f} GB{'  (here)' if answer['here'] else ''}")


def _check_pools(args, root) -> tuple[list, list, int]:
    """Every entry of every manifest, planned into the pool it would be fetched to."""
    report, notes, asked = [], [], 0
    for pool in load_pools():
        if args.only and args.only.lower() not in pool.name.lower():
            continue
        into = pool.directory(args.store_dir)
        entries = []
        for entry in pool.entries:
            answers = [_ask_checkpoint(entry, part, into) for part in entry.checkpoints]
            asked += sum(1 for one in answers if "bytes" in one)
            if note := _pool_drift(pool, entry,
                                   sum(one.get("bytes", 0) for one in answers)):
                notes.append(note)
            entries.append({"id": entry.id, "default": entry.default,
                            "declared_gb": entry.size,
                            "bytes": sum(one.get("bytes", 0) for one in answers),
                            "checkpoints": answers})
            if not (args.quiet or args.json):
                print(f"{pool.name}/{entry.id}  {entry.size:.2f} GB declared"
                      f"{'  (here)' if all(one.get('here') for one in answers) else ''}")
                for answer in answers:
                    print(_pool_line(answer))
        report.append({"pool": pool.name, "directory": str(into), "entries": entries})
    return report, notes, asked


def _chosen(index, families, only) -> list:
    return [one for one in index.recipes
            if (not families or Path(one.source).parent.name in families)
            and (not only or only.lower() in one.short.lower())]


def main(argv=None) -> int:
    shipped = built_in_dir()
    if shipped is None:
        print("no recipes beside this install: pass --recipe-dir", file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(
        description="Ask the registry whether every recipe's files are where the recipe "
                    "says, and what they size to.",
        epilog="A family is the directory a recipe file lives in: "
               + ", ".join(sorted({one.parent.name for one in shipped.glob("*/*.json")})))
    parser.add_argument("--recipe-dir", action="append", default=[], metavar="DIR",
                       help="a recipe directory, repeatable; searched before the "
                            "shipped set")
    parser.add_argument("--store-dir", default="", metavar="DIR",
                       help="the store to report as cached (default: $HF_HUB_CACHE)")
    parser.add_argument("--family", action="append", default=[], metavar="NAME",
                       help="only recipes of this family, repeatable")
    parser.add_argument("--only", default="", metavar="SUBSTRING",
                       help="only recipes whose name contains this, whether the listing "
                            "shows it short or in full")
    parser.add_argument("--pools", action="store_true",
                       help="ask about pools/ instead of the recipes: every file of every "
                            "entry, and whether the manifest's size still matches")
    parser.add_argument("--strict", action="store_true",
                       help="a gated repository fails the run as a missing one does")
    parser.add_argument("--quiet", action="store_true", help="refusals and drift only")
    parser.add_argument("--json", action="store_true", help="answer as JSON")
    args = parser.parse_args(argv)

    if args.pools and args.family:
        parser.error("--family names a recipe family; a pool has entries, and --only "
                     "reaches them")
    root = cache_root(args.store_dir)
    report, notes, asked = [], [], 0
    if args.pools:
        report, notes, asked = _check_pools(args, root)
        refused = [{"pool": one["pool"], **answer} for one in report
                   for entry in one["entries"] for answer in entry["checkpoints"]
                   if "kind" in answer]
        if args.json:
            print(json.dumps({"store": str(root), "report": report,
                              "summary": {"pools": len(report), "checkpoints": asked,
                                          "refused": refused, "size_drift": notes}},
                             indent=2))
        else:
            print(f"\n{len(report)} pools, {asked} checkpoints asked of the registry")
            for one in refused:
                print(f"  {one['pool']}: {one['why']}")
            for note in notes:
                print(f"  {note}")
            if not refused and not notes:
                print("  every checkpoint is where the manifest says, at the size it says")
        fatal = {one["kind"] for one in refused} - (set() if args.strict else {"gated"})
        return 1 if (fatal or notes) else 0

    for recipe in _chosen(load_recipes(args.recipe_dir), args.family, args.only):
        answers = [_ask(component, root) for component in recipe.components.values()]
        asked += sum(1 for one in answers if not one.get("path"))
        if note := _drift(recipe, answers):
            notes.append(note)
        report.append({"name": recipe.short, "full_name": recipe.name,
                       "declared_gb": recipe.size,
                       "bytes": sum(one.get("bytes", 0) for one in answers),
                       "checkpoints": answers})
        if not (args.quiet or args.json):
            print(f"{recipe.short}  {recipe.size:.2f} GB declared")
            for answer in answers:
                print(_line(answer))

    refused = [{"recipe": one["name"], **answer} for one in report
               for answer in one["checkpoints"] if "kind" in answer]
    if not report:
        print("no recipe matched", file=sys.stderr)
    if args.json:
        print(json.dumps({"store": str(root), "report": report,
                          "summary": {"recipes": len(report), "components": asked,
                                      "refused": refused, "size_drift": notes}},
                         indent=2))
    else:
        print(f"\n{len(report)} recipes, {asked} components asked of the registry")
        for one in refused:
            print(f"  {one['recipe']}: {one['why']}")
        for note in notes:
            print(f"  {note}")
        if not refused and not notes:
            print("  every component is where the recipe says, at the size it says")

    fatal = {one["kind"] for one in refused} - ({set()} if args.strict else {"gated"})
    return 1 if (fatal or notes) else 0


if __name__ == "__main__":
    sys.exit(main())

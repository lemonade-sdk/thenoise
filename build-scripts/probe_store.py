#!/usr/bin/env python3
"""What a checkpoint store actually holds, for a download that just failed.

Run with the bundle's interpreter, after ``models download`` came back with
``fetched, and still not in the store``. That message cannot say which of three
states the store is in — the snapshot entry absent, present but dangling, or marked
known-absent — and the three have different fixes. This prints enough to tell them
apart from the job log, since the runner may not be reachable afterwards.

Diagnostic, so it reads and never writes, and never fails: an answer of ``ERROR`` on
one row is still an answer about the others.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def show(label: str, value) -> None:
    print(f"    {label:22s} {value}")


def attempt(what):
    try:
        return what()
    except Exception as problem:            # noqa: BLE001 - a probe that dies is useless
        return f"ERROR {type(problem).__name__}: {problem}"


def listing(root: Path, repo_dir: Path) -> None:
    for folder in ("refs", "snapshots", ".no_exist"):
        here = repo_dir / folder
        if not here.is_dir():
            continue
        for entry in sorted(here.rglob("*")):
            kind = attempt(lambda e=entry: "link" if e.is_symlink() else
                           ("file" if e.is_file() else "dir"))
            body = ""
            if entry.is_file():
                body = attempt(lambda e=entry: f" {e.stat().st_size}B"
                               + (f" = {e.read_text()[:64]}" if e.stat().st_size <= 64 else ""))
            print(f"      {kind:4s} {entry.relative_to(root)}{body}")
    blobs = repo_dir / "blobs"
    if blobs.is_dir():
        for entry in sorted(blobs.iterdir()):
            target = attempt(lambda e=entry: os.readlink(e) if e.is_symlink() else "-")
            size = attempt(lambda e=entry: e.stat().st_size)      # follows the link
            print(f"      blob {entry.name[:24]}… -> {target} {size}B")
    shared = root / "blobs"                                        # cache-wide Xet store
    if (shared / ".huggingface-shared-blobs").exists():
        for entry in sorted(shared.glob("*/*")):
            if entry.name.endswith((".lock", ".refs")):
                continue
            print(f"      shared {entry.relative_to(shared)} {attempt(lambda e=entry: e.stat().st_size)}B")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--recipe-dir", action="append", default=[])
    ap.add_argument("--repair", action="store_true",
                    help="ask huggingface_hub for what the engine cannot find: the only "
                         "call that relinks a blob whose snapshot entry is missing")
    args = ap.parse_args()

    import huggingface_hub
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from huggingface_hub.file_download import are_symlinks_supported, repo_folder_name

    from thenoise.store import hub
    from thenoise.store.recipes import load_recipes

    root = hub.cache_root(args.store_dir)
    print(f"probe: store {root}")
    show("huggingface_hub", huggingface_hub.__version__)
    show("python", sys.version.split()[0])
    for var in ("HF_HUB_CACHE", "HF_HOME", "HF_ENDPOINT", "HF_HUB_OFFLINE",
                "HF_HUB_DISABLE_SYMLINKS", "HF_HUB_DISABLE_XET", "HOME"):
        show(var, os.environ.get(var, "(unset)"))
    show("symlinks here", attempt(lambda: are_symlinks_supported(str(root))))
    show("disk free", attempt(lambda: f"{os.statvfs(root).f_bavail * os.statvfs(root).f_frsize / 2**30:.1f} GiB"))

    recipe = attempt(lambda: load_recipes(args.recipe_dir).get(args.recipe))
    if not hasattr(recipe, "components"):
        print(f"    recipe                 {recipe}")
        return 1
    print(f"    recipe                 {recipe.name} ({len(recipe.components)} components)")

    for role, component in recipe.components.items():
        print(f"  {role}: {component}")
        show("resolve()", attempt(lambda c=component: hub.resolve(c, root)))
        cached = attempt(lambda c=component: try_to_load_from_cache(
            c.repo_id, c.path, cache_dir=str(root)))
        show("try_to_load_from_cache", cached if isinstance(cached, str)
             else f"{cached!r} ({type(cached).__name__})")
        preview = attempt(lambda c=component: hf_hub_download(
            c.repo_id, c.path, cache_dir=str(root), dry_run=True))
        if hasattr(preview, "commit_hash"):
            show("dry_run", f"is_cached={preview.is_cached} will_download={preview.will_download} "
                            f"commit={preview.commit_hash[:12]} size={preview.file_size}")
            commits = [preview.commit_hash]
        else:
            show("dry_run", preview)
            commits = []
        repo_dir = root / attempt(lambda c=component: repo_folder_name(
            repo_id=c.repo_id, repo_type="model"))
        ref = repo_dir / "refs" / "main"
        shown = attempt(lambda: ref.read_text()) if ref.is_file() else "(no refs/main)"
        show("refs/main", shown)
        for commit in {*(commits + ([shown] if isinstance(shown, str) else []))}:
            if not isinstance(commit, str):
                continue
            snap = repo_dir / "snapshots" / commit
            show(f"snapshot @{commit[:12]}",
                 attempt(lambda s=snap: f"{len(list(s.iterdir()))} entries"
                         if s.is_dir() else "(no such directory)"))
            pointer = snap / component.path
            kind = attempt(lambda p=pointer: "dangling-link" if p.is_symlink() and not p.exists()
                           else ("link" if p.is_symlink() else
                                 ("file" if p.is_file() else "absent")))
            show(f"entry @{commit[:12]}", f"{kind} {pointer.relative_to(root)}")
        elsewhere = attempt(lambda cc=component:
                            [str(p.relative_to(repo_dir))
                             for p in (repo_dir / "snapshots").glob(f"*/{cc.path}")])
        show("path under any snapshot", elsewhere)
        named = attempt(lambda cc=component:
                        [str(p.relative_to(repo_dir))
                         for p in sorted(repo_dir.rglob(Path(cc.path).name))][:5])
        show("name anywhere in repo", named)
        marker = attempt(lambda cc=component: [str(p.relative_to(root))
                                               for p in (repo_dir / ".no_exist").glob(cc.path)])
        show(".no_exist markers", marker)
        if args.repair:
            # `models download` skips a component the hub's preview calls cached, so the
            # call below may be the first this store gets: it decides whether the bytes
            # here are usable and the snapshot entry is all that was missing.
            if attempt(lambda c=component: hub.resolve(c, root)) is None:
                got = attempt(lambda c=component: hf_hub_download(
                    c.repo_id, c.path, cache_dir=str(root)))
                show("hf_hub_download()", str(got)[:120])
                show("resolve() after", attempt(lambda c=component: hub.resolve(c, root)))

    print("  store contents")
    seen = set()
    for entry in sorted(root.glob("models--*")):
        if entry.name not in seen:
            seen.add(entry.name)
            listing(root, entry)
    return 0


if __name__ == "__main__":
    sys.exit(main())

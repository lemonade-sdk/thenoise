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

from ..utils.model_dir import strip_safetensors
from . import acquire, loras
from .hub import GB, FetchError, cache_root, fetch, plan, pool_dir, write_refusal
from .manager import presence, resolve
from .pools import Pool, load_pools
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


# ------------------------------------------------------------------- pools of checkpoints
#
# `acquire` holds the policy — which entries a variant names, where a file lands, whether
# the directory can be written, what a removal takes and what it leaves short. What is left
# here is the shape of a line.

def _pool_entry_line(entry, into: Path, width: int) -> str:
    size = f"{entry.size:6.2f} GB" if entry.size else " " * 9
    state = "here" if entry.here(into) else "not here"
    return f"  {entry.id:{width}s}  {size}  {state:8s}  {entry.note}"


def _pool_listing(pools, root, as_json: bool) -> None:
    """Every pool, and which of its entries are on disk.

    A pool with no entries — LoRAs — is still a pool the engine reads, so it is listed
    with its note, which says how its files arrive.
    """
    if as_json:
        print(json.dumps({"store": str(root),
                          "pools": [acquire.record(one, one.directory(str(root)))
                                    for one in pools]}, indent=2))
        return
    if not pools:
        print("no pools are shipped here")
        return
    for pool in pools:
        into = pool.directory(str(root))
        print(f"{pool.name}: {into}")
        if pool.entries:
            width = max(len(one.id) for one in pool.entries)
            for entry in pool.entries:
                print(_pool_entry_line(entry, into, width))
        elif pool.note:
            print(f"  {pool.note}")
        if other := acquire.unmanaged(pool, into):
            print(f"  {'also here' if pool.entries else 'here'}, from no manifest: "
                  f"{', '.join(other)}")
        elif not pool.entries:
            print("  nothing here yet")


def _print_plan(plan: acquire.Plan) -> None:
    print(_pool_planned(plan))


def _pool_planned(plan: acquire.Plan) -> str:
    """The plan for a download: where each file lands, what it costs, and whether it fits.

    The landing is named inside the pool — the full path is this report's own header — and
    the repository beside it, because a renamed file leaves nothing else to say where it
    came from.
    """
    files = "file" if len(plan.files) == 1 else "files"
    lines = [f"{plan.pool}: {len(plan.needed)} of {len(plan.files)} {files} to fetch into "
             f"{plan.into}"]
    for one in plan.files:
        state = "here" if one.present else f"fetch {_size(one.bytes)}"
        landed = str(one.target.relative_to(plan.into))
        from_repo = one.repo + (f"@{one.revision}" if one.revision else "")
        lines.append(f"  {state:15s} {landed:40s}  {from_repo}")
    lines.append(f"{_size(plan.bytes_to_write)} to write, {_size(plan.free)} free in "
                 f"{plan.into}" + ("" if plan.fits else "  — not enough room"))
    return "\n".join(lines)


def _fetch_body(plan: acquire.Plan) -> dict:
    return {"pool": plan.pool, "directory": str(plan.into), "asked": list(plan.asked),
            "files": [{"source": one.source, "file": str(one.target), "bytes": one.bytes,
                       "present": one.present,
                       **({"revision": one.revision} if one.revision else {})}
                      for one in plan.files],
            "bytes_to_write": plan.bytes_to_write, "free_bytes": plan.free,
            "fits": plan.fits}


def _download_pool(pool: Pool, entries, into: Path, *, dry_run: bool, as_json: bool,
                   store_flag: str, show: bool = True) -> None:
    """Fetch a pool's entries. The files land where the engine looks by default, so nothing
    has to be pointed at them afterwards."""
    try:
        result = acquire.fetch(pool, entries, into, dry_run=dry_run,
                               on_plan=None if as_json else _print_plan,
                               show=show and not as_json)
        plan = result.plan
    except KeyboardInterrupt:
        raise _cancelled(into) from None
    except FetchError as problem:
        raise SystemExit(f"models download: {problem}\npool: {into}") from None

    if dry_run:
        if as_json:
            print(json.dumps(_fetch_body(plan), indent=2))
        if plan.needed and plan.refusal:
            print(f"  and {plan.refusal}, so this cannot be fetched here")
        if not plan.fits or (plan.needed and plan.refusal):
            raise SystemExit(1)
        return

    if as_json:
        print(json.dumps({"pool": plan.pool, "directory": str(into),
                          "asked": list(plan.asked),
                          "bytes_written": plan.bytes_to_write,
                          "files": [str(one) for one in plan.files]}, indent=2))
        return
    files = "file" if len(plan.files) == 1 else "files"  # "1 files" is not English
    print(f"here now: {len(plan.files)} {files} in {into}")
    print(f"serve {'--store-dir ' + store_flag + ' ' if store_flag else ''}"
          f"reads them from there")


def _removed_body(removed: acquire.Removed) -> dict:
    return {"pool": removed.pool, "directory": str(removed.into),
            "dry_run": removed.dry_run, "asked": list(removed.asked),
            "bytes_freed": removed.bytes_freed,
            "removed": [one.where for one in removed.going],
            "absent": list(removed.absent), "needed_by": list(removed.needed_by)}


def _removed_pool(removed: acquire.Removed, *,
                  nouns: tuple[str, str] = ("checkpoint", "checkpoints")) -> str:
    verb = "would delete" if removed.dry_run else "deleted"
    words = nouns[0] if len(removed.going) == 1 else nouns[1]
    lines = [f"{removed.pool}: {verb} {len(removed.going)} {words} from {removed.into}"]
    for one in removed.going:
        lines.append(f"  {verb:12s} {one.where}{'/' if one.is_dir else ''}  "
                     f"{_size(one.bytes)}")
    tail = f"{removed.bytes_freed / GB:.2f} GB {'would free' if removed.dry_run else 'freed'}"
    if removed.absent:
        tail += f", {len(removed.absent)} not here"
    lines.append(tail)
    if removed.needed_by:
        reads = "it reads" if len(removed.needed_by) == 1 else "they read"
        lines.append(f"also asked for by: {', '.join(removed.needed_by)} — {reads} as "
                     f"incomplete now")
    return "\n".join(lines)


def _remove_pool(pool: Pool, entries, into: Path, *, dry_run: bool, as_json: bool) -> None:
    try:
        removed = acquire.remove(pool, entries, into, dry_run=dry_run)
    except FetchError as problem:
        raise SystemExit(f"models rm: {problem}"
                         + ("" if problem.kind != "read-only" else ", so nothing was removed"))
    if as_json:
        print(json.dumps(_removed_body(removed), indent=2))
        return
    print(_removed_pool(removed))
    if removed.going and not dry_run:
        print(f"bring them back with: thenoise models download {pool.name} "
              f"--variant {removed.asked[0]}")


# --------------------------------------------------------------------------------- LoRAs

#: Both spellings reach the same command: the pool is `loras`, and a single file reads
#: better as `models download lora …`.
LORA = ("lora", "loras")


def _lora_request(args) -> tuple[str, str] | None:
    """`download lora <spec>` or `rm lora <name>`, when this is one of them.

    A name with nothing after it is not: `models download loras` is the pool, whose refusal
    says how a LoRA arrives.
    """
    want = args.name.strip().lower()
    if want not in LORA:
        return None
    if args.action == "show" and want == "lora":
        raise SystemExit("models show lora: singular names nothing to show — `models show "
                         "loras` is the pool, and `models pools` every one of them")
    if args.action not in ("download", "rm"):
        return None
    if not args.extra.strip():
        if want == "loras":
            return None
        raise SystemExit(f"models {args.action} lora: "
                         + ("name the LoRA: <org>/<repo>, <org>/<repo>:<path>, or a "
                            "huggingface.co URL of one file" if args.action == "download"
                            else "name the file to take back, as `models pools` lists it"))
    if args.variant:
        raise SystemExit("models: --variant names an entry of a pool; a LoRA is named "
                         "outright")
    if args.action == "rm" and (args.keep or args.as_name or args.into):
        raise SystemExit("models rm lora: one file goes, by the name it is listed under; "
                         "--keep, --as and --into belong elsewhere")
    if args.action == "download" and args.keep:
        raise SystemExit("models rm: --keep goes with a removal")
    return args.action, args.extra.strip()


def _lora_offered(target: Path, into: Path) -> str:
    """What the engine will call a file that has landed in the pool: its path inside the
    pool, without the suffix every one of them has."""
    return strip_safetensors(str(target.relative_to(into)))


def _download_lora(spec: str, into: Path, *, dry_run: bool, as_json: bool, store_flag: str,
                   as_name: str = "", sub: str = "", show: bool = True) -> None:
    """Fetch one LoRA, and end by saying what to call it — which is the part a caller acts
    on, and not the same string as the repository it came from."""
    try:
        result = acquire.fetch_lora(spec, into, as_name=as_name, sub=sub, dry_run=dry_run,
                                    on_plan=None if as_json else _print_plan,
                                    show=show and not as_json)
    except KeyboardInterrupt:
        raise _cancelled(into) from None
    except FetchError as problem:
        raise SystemExit(f"models download lora: {problem}\npool: {into}") from None

    plan = result.plan
    if dry_run:
        if as_json:
            print(json.dumps({**_fetch_body(plan),
                              "lora": _lora_offered(plan.files[0].target, into)}, indent=2))
        if plan.needed and plan.refusal:
            print(f"  and {plan.refusal}, so this cannot be fetched here")
        if not plan.fits or (plan.needed and plan.refusal):
            raise SystemExit(1)
        return

    name = _lora_offered(plan.files[0].target, into)
    if as_json:
        print(json.dumps({**_fetch_body(plan), "lora": name,
                          "bytes_written": plan.bytes_to_write}, indent=2))
        return
    print(f"here now: {name} in {into}")
    print(f"apply it with --lora {name}"
          + (f", or serve --store-dir {store_flag} first" if store_flag else ""))


def _remove_lora(name: str, into: Path, *, dry_run: bool, as_json: bool) -> None:
    """Take one LoRA back. Nothing records where it came from, so there is no "bring it
    back with" line to print.
    """
    try:
        removed = acquire.remove_lora(name, into, dry_run=dry_run)
    except FetchError as problem:
        raise SystemExit(f"models rm lora: {problem}"
                         + ("" if problem.kind != "read-only" else ", so nothing was removed"))
    if as_json:
        print(json.dumps(_removed_body(removed), indent=2))
        return
    print(_removed_pool(removed, nouns=("LoRA", "LoRAs")))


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
    lora = _lora_request(args)
    if lora is None and (args.extra or args.as_name or args.into):
        raise SystemExit("models: a second name, --as and --into belong to "
                         "`models download lora` and `models rm lora`")
    pool = _pool_named(args.name, pools)
    if args.variant and (pool is None or args.action not in ("download", "rm")):
        raise SystemExit("models: --variant names an entry of a pool, which only "
                         "download and rm of a pool have")

    if lora is not None:
        into = pool_dir(loras.LORAS, args.store_dir)
        if lora[0] == "download":
            _download_lora(lora[1], into, dry_run=args.dry_run, as_json=args.json,
                           store_flag=args.store_dir, as_name=args.as_name, sub=args.into)
        else:
            _remove_lora(lora[1], into, dry_run=args.dry_run, as_json=args.json)
        return

    if args.action == "pools":
        _pool_listing(pools, root, args.json)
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
            entries = acquire.entries_of(pool, args.variant,
                                         may_be_empty=args.action == "show")
        except FetchError as problem:
            raise SystemExit(f"models {args.action} {pool.name}: {problem}") from None
        if args.action == "show":
            print(json.dumps(acquire.record(pool, into), indent=2) if args.json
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

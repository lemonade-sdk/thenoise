"""What a load is going to read: a recipe's files, or the paths a command was handed.

``Store`` is the same question for a running server — the recipes it may be told to load,
the hub cache their checkpoints come from, and the queued swap that makes one of them
resident. Nothing here imports torch, so listing and planning stay cheap and safe.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import (TYPE_CHECKING, Callable, Mapping, Sequence)

if TYPE_CHECKING:
    from thenoise.runtime import ModelPaths

from thenoise.errors import NotInStore
from thenoise.jobs import JobPlan, Progress

from .hub import cache_root, fetch, plan, resolve
from .recipes import (EXTRA_ROLES, ROLES, Component, Recipe, RecipeIndex,
                      component_role, flag_of, load_recipes, role_label,
                      wire_options)


@dataclass(frozen=True)
class Presence:
    """Which of a recipe's checkpoints are on this machine, and which are not."""

    recipe: Recipe
    files: Mapping[str, str]
    missing: Sequence[Component]

    @property
    def complete(self) -> bool:
        return not self.missing


def presence(recipe: Recipe, root: Path) -> Presence:
    """What the store holds for ``recipe``. Reads the disk, never the network."""
    files: dict[str, str] = {}
    missing: list[Component] = []
    for role, component in recipe.components.items():
        found = resolve(component, root)
        if found is None:
            missing.append(component)
        else:
            files[role] = found
    return Presence(recipe=recipe, files=files, missing=missing)


def missing_text(recipe: Recipe, missing: Sequence[Component],
                 root: Path | None = None) -> str:
    """The refusal of a load whose files are not there, naming every one of them.

    These are usually third-party repositories, so which repo and which path is the
    answer the caller needs, not the bare fact that a file was absent.

    ``root`` is for a reader who can act on a directory, which is a person at a command
    line. A client is not: the store's place is the server's own business, so the wire
    leaves it out, and its advice is the one thing a client can still do.
    """
    lines = [f"{recipe.short}: {len(missing)} of {len(recipe.components)} checkpoints "
             + (f"are not in {root}" if root else "are not in this server's store")]
    lines += [f"  {role_label(component.role):16s} {component}" for component in missing]
    lines.append("nothing here fetched them yet: put them in that store, pass "
                 "--store-dir to point at another one, or say where one is with its "
                 "own flag" if root else
                 "nothing here fetched them yet: ask again with download, or have "
                 "this server fetch them first")
    return "\n".join(lines)


def model_paths(files: Mapping[str, str]) -> ModelPaths:
    """The checkpoints found under each recipe role, as :class:`ModelPaths`.

    Recipe roles are the wire's, so ``main`` becomes the DiT and the extra roles keep
    their internal names (:func:`component_role`).
    """
    from thenoise.runtime import ModelPaths

    return ModelPaths(
        dit_path=files.get("main", ""),
        vae_path=files.get("vae", ""),
        text_encoder_path=files.get("text_encoder", ""),
        dit_low_path=files.get("dit_low", ""),
        extra_paths={component_role(role): value for role, value in files.items()
                     if role in EXTRA_ROLES},
    )


def paths_of(args) -> ModelPaths:
    """The checkpoints a command named, without the recipe they came from."""
    return model_of(args)[0]


def model_of(args) -> tuple[ModelPaths, Recipe | None]:
    """The checkpoints a command named, and the recipe they came from.

    See :meth:`Store.model_of`, which is the one that reads this command's own store.
    """
    return Store(getattr(args, "recipe_dir", ()),
                 getattr(args, "store_dir", "")).model_of(args)


class Store:
    """The recipes one set of directories holds, and the store their files live in.

    Read once at startup and reused: the same index a load was resolved from is what a
    listing reports, so ``GET /models`` can say which of its entries is resident.
    """

    def __init__(self, recipe_dirs: Sequence[str] = (), store_dir: str = ""):
        self.index: RecipeIndex = load_recipes(recipe_dirs)
        self.root = cache_root(store_dir)

    def __repr__(self) -> str:
        return f"Store({len(self.index.recipes)} recipes, root={self.root})"

    def recipe(self, name: str) -> Recipe:
        """The recipe a caller named; a name that answers to nothing says what was close."""
        return self.index.get(name)

    def presence(self, recipe: Recipe) -> Presence:
        return presence(recipe, self.root)

    def entry(self, recipe: Recipe) -> dict:
        """What one recipe looks like to a client: the listing's fields, and where each
        checkpoint is. Reads the disk only — sizes come from the recipe, not the registry.

        ``defaults`` is in the names a request sends them, which is what makes it the same
        word as ``/health.defaults``.
        """
        found = presence(recipe, self.root)
        return {
            "name": recipe.short, "full_name": recipe.name, "family": recipe.family,
            "registry": recipe.registry,
            "labels": list(recipe.labels), "medium": recipe.medium_hint,
            "size_gb": recipe.size, "downloaded": found.complete,
            "defaults": wire_options(recipe.options),
            "components": {role: {"source": str(one), "path": one.path,
                                  "repo": one.repo_id, "local": one.local,
                                  "present": role in found.files}
                           for role, one in recipe.components.items()},
        }

    def entries(self) -> list[dict]:
        return [self.entry(one) for one in self.index.recipes]

    def model_of(self, args) -> tuple["ModelPaths", Recipe | None]:
        """The checkpoints a command named, as :class:`ModelPaths`, and the recipe they
        came from — ``None`` when the path flags named them alone.

        Either the path flags say them, or ``--recipe`` does and any flag the command was
        also given overrides the role it names — which is how one checkpoint of a recipe is
        replaced by a file the recipe says nothing about, and how a single file is still
        loadable on its own.

        Raises ``ValueError`` for a name no recipe answers to, or a component that is not on
        this machine. Nothing here fetches anything.
        """
        files = {role: value for role in ROLES if (value := getattr(args, flag_of(role), ""))}
        recipe = None
        name = getattr(args, "recipe", "")
        if name:
            try:
                recipe = self.recipe(name)
            except ValueError as problem:
                # A command line can act on a directory; a client reading the same refusal
                # through ``Store.recipe`` cannot, so the places are added here.
                raise ValueError(f"{problem}{self.index.searched_text()}") from None
            # A flag can stand in for a file the store has not got, so only what neither
            # the store nor a flag provides is missing from this load.
            result = presence(recipe, self.root)
            wanted = [one for one in result.missing if one.role not in files]
            if wanted:
                raise ValueError(missing_text(recipe, wanted, self.root))
            files = {**result.files, **files}

        return model_paths(files), recipe


def clock(progress: Progress, total: int) -> Callable[[int, int, Component], None]:
    """One clock over a download, out of the per-file counts ``fetch`` reports.

    ``step`` and ``of`` are bytes while the stage is ``downloading``, and the denominator
    is what the plan said: a clock that grew as files started would make a job look like it
    was running backwards. Files are counted apart by what they are, not by the role they
    were asked under — a control map is three files under one entry.
    """
    seen = {"file": None, "before": 0, "of": 0}

    def tick(done: int, of: int, component: Component) -> None:
        where = str(component)
        if seen["file"] != where:
            seen["before"] += seen["of"]
            seen["file"], seen["of"] = where, max(of, 0)
        step = seen["before"] + max(done, 0)
        progress("downloading", step, max(total, step))

    return tick


def load_plan(store: Store, runtime, name: str, *, download: bool) -> JobPlan:
    """The queued swap: fetch what the store has not got, then make one model resident.

    Only the cheap parts run here, so a refusal reaches the caller as an answer to its
    request rather than as a job record: the name is resolved, and where no download was
    asked for the store is read. The registry and the weights are the job's business.
    """
    from thenoise.runtime import STATE_DOWNLOADING, STATE_LOADING

    recipe = store.recipe(name)
    here = presence(recipe, store.root)
    if not download and not here.complete:
        raise NotInStore(missing_text(recipe, here.missing))

    def swap(payload, token, progress, destination) -> None:
        files = dict(here.files)
        if download and here.missing:
            with runtime.phase(STATE_DOWNLOADING):
                todo = plan(recipe.components, store.root)
                progress("downloading", 0, todo.bytes_needed)
                files.update(fetch(recipe.components, store.root, planned=todo,
                                   show=False, on_progress=clock(progress,
                                                                  todo.bytes_needed)))
        with runtime.phase(STATE_LOADING):
            progress("loading", 0, 0)
            # The previous model is put down inside ``load``, under the inference lock, so
            # a swap queues behind a generation instead of interrupting it.
            runtime.load(model_paths(files), recipe)

    return JobPlan(kind="model", model=recipe.short, payload=None,
                   public={"action": "load", "name": recipe.name,
                           "download": download},
                   render=swap)


def unload_plan(runtime) -> JobPlan:
    """The queued teardown of the resident model. The pools of model-free checkpoints —
    pixel upscalers and control maps — are server configuration and stay up.
    """
    name = runtime.model_name   # nothing loaded is a refusal of the request, not of the job
    recipe = runtime.recipe

    def drop(payload, token, progress, destination) -> None:
        progress("unloading", 0, 0)
        runtime.unload()

    return JobPlan(kind="model", model=name, payload=None,
                   public={"action": "unload", "name": recipe.name if recipe else name},
                   render=drop)

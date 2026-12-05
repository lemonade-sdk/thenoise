"""What a command is going to load: a recipe's files, or the paths it was handed."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

if TYPE_CHECKING:
    from thenoise.runtime import ModelPaths

from .hub import cache_root, resolve
from .recipes import (EXTRA_ROLES, ROLES, Component, Recipe, component_role,
                      flag_of, load_recipes, role_label)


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


def missing_text(recipe: Recipe, missing: Sequence[Component], root: Path) -> str:
    """The refusal of a load whose files are not there, naming every one of them.

    These are usually third-party repositories, so which repo and which path is the
    answer the caller needs, not the bare fact that a file was absent.
    """
    lines = [f"{recipe.short}: {len(missing)} of {len(recipe.components)} checkpoints "
             f"are not in {root}"]
    lines += [f"  {role_label(component.role):16s} {component}" for component in missing]
    lines.append("nothing here fetched them yet: put them in that store, pass "
                 "--store-dir to point at another one, or say where one is with its "
                 "own flag")
    return "\n".join(lines)


def paths_of(args) -> ModelPaths:
    """The checkpoints a command named, without the recipe they came from."""
    return model_of(args)[0]


def model_of(args) -> tuple[ModelPaths, Recipe | None]:
    """The checkpoints a command named, as :class:`~thenoise.runtime.ModelPaths`, and the
    recipe they came from — ``None`` when the path flags named them alone.

    Either the path flags say them, or ``--recipe`` does and any flag the command was
    also given overrides the role it names — which is how one checkpoint of a recipe is
    replaced by a file the recipe says nothing about, and how a single file is still
    loadable on its own.

    Raises ``ValueError`` for a name no recipe answers to, or a component that is not on
    this machine. Nothing here fetches anything.
    """
    from thenoise.runtime import ModelPaths

    files = {role: value for role in ROLES if (value := getattr(args, flag_of(role), ""))}
    recipe = None
    name = getattr(args, "recipe", "")
    if name:
        recipe = load_recipes(getattr(args, "recipe_dir", ())).get(name)
        root = cache_root(getattr(args, "store_dir", ""))
        result = presence(recipe, root)
        # A flag can stand in for a file the store has not got, so only what neither
        # the store nor a flag provides is missing from this load.
        wanted = [one for one in result.missing if one.role not in files]
        if wanted:
            raise ValueError(missing_text(recipe, wanted, root))
        files = {**result.files, **files}

    paths = ModelPaths(
        dit_path=files.get("main", ""),
        vae_path=files.get("vae", ""),
        text_encoder_path=files.get("text_encoder", ""),
        lora_dir=getattr(args, "lora_dir", ""),
        dit_low_path=files.get("dit_low", ""),
        extra_paths={component_role(role): value for role, value in files.items()
                     if role in EXTRA_ROLES},
    )
    return paths, recipe

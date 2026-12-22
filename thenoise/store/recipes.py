"""Recipes: named sets of checkpoints, in the schema Lemonade imports.

A recipe says which files make one model, and nothing else is read out of it by choice:
its ``recipe_options`` are reported on ``/health`` for a client to prefill a form with,
never applied as defaults, because the engine already answers an unset request field from
the checkpoint and the adapter (`models/base.py:pref`).

Unknown keys are ignored rather than refused. Lemonade's own importer drops what it does
not know, so a TheNoise-only key survives in the file and is invisible there; it must
therefore stay optional, and a recipe with nothing but the fields below works in both.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

#: The ``recipe`` value that says a recipe is ours. Anything else is another backend's
#: file in the same directory, and is left alone.
RECIPE = "thenoise"

#: The registry a component can come from.
HUGGINGFACE = "huggingface"

#: A value's scheme, and the registry it names.
_SCHEMES = {"hf": HUGGINGFACE, "ms": "modelscope"}

#: The roles ``ModelPaths`` holds a field for: the transformers, the codec and the text
#: encoder. Every other role is a component handed to the adapter beside those.
PATH_ROLES: tuple[str, ...] = ("main", "dit_low", "vae", "text_encoder")
EXTRA_ROLES: tuple[str, ...] = ("audio_vae", "spatial_upscaler", "text_projection",
                                "clip_vision", "shape_vae", "texture_vae")

#: The namespaces a model name can carry: `user.` for one a user added (what every
#: recipe here says), `builtin.` and `extra.` for what a server ships and pulls. They
#: say who provided a model, which says nothing about loading it, so a listing shows the
#: name without one and a caller may leave it out. Only these three are stripped: a model
#: genuinely called `foo.Bar` keeps its name, prefix and all.
NAME_PREFIXES: tuple[str, ...] = ("user.", "builtin.", "extra.")


def without_prefix(name: str) -> str:
    """Model ``name`` with a leading namespace removed, case-insensitively."""
    text = name.strip()
    lowered = text.lower()
    for prefix in NAME_PREFIXES:
        if lowered.startswith(prefix):
            return text[len(prefix):]
    return text


#: The roles a recipe may name, in the order they are reported. ``main`` is our DiT,
#: ``spatial_upscaler`` the internal ``UPSCALER_ROLE``, and the rest are the same words
#: our flags use.
ROLES: tuple[str, ...] = PATH_ROLES + EXTRA_ROLES


def component_role(role: str) -> str:
    """The role a component checkpoint is handed to its adapter under.

    ``spatial_upscaler`` is :data:`thenoise.upscale.UPSCALER_ROLE`, which the committed
    Sesqui and transcode nets stage under as well: the recipe's word becomes the
    internal one here and nowhere else, so renaming the internal one is not on the table.
    Read late because this module is on the CLI's import path, where torch is not.
    """
    from thenoise.upscale import UPSCALER_ROLE

    return UPSCALER_ROLE if role == "spatial_upscaler" else role


def flag_of(role: str) -> str:
    """The command-line flag that names role ``role``.

    Every role's own name, except ``main``: a file on the command line is called what
    it is. ``cli.py`` declares them.
    """
    return "dit" if role == "main" else role


def role_label(role: str) -> str:
    """Role ``role`` as the flag a caller would have typed it: hyphens, not the
    underscores of the attribute the parser stores it under."""
    return f"--{flag_of(role).replace('_', '-')}"


@dataclass(frozen=True)
class Component:
    """One checkpoint a recipe names, and where it comes from.

    ``repo_id`` is empty for a value that was a path: a recipe may point at files no
    registry has — a checkpoint behind a login, one built locally — and those are used
    exactly as they are.
    """

    role: str
    path: str
    repo_id: str = ""

    @property
    def local(self) -> bool:
        return not self.repo_id

    def __str__(self) -> str:
        return self.path if self.local else f"{self.repo_id}:{self.path}"


def component_of(role: str, value: Any) -> Component:
    """One ``checkpoints`` entry as a :class:`Component`.

    ``org/repo:the/file.safetensors``, or ``hf://`` over it; a rooted value is a file
    that is already here. Anything else is refused rather than guessed: Lemonade's
    grammar also carries self-managed tags (``gemma3:4b``) that name no file here, and a
    mistyped path that quietly became a repo id is found at download time instead.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{role_label(role)}: no checkpoint named")
    text = value.strip()

    scheme, sep, rest = text.partition("://")
    if sep:
        registry = _SCHEMES.get(scheme.lower())
        if registry is None:
            raise ValueError(f"{role_label(role)}: unknown scheme {scheme!r} in {value!r}")
        if registry != HUGGINGFACE:
            raise ValueError(f"{role_label(role)}: registry {registry!r} is not supported "
                             f"(only {HUGGINGFACE!r})")
        text = rest

    if _is_path(text):
        return Component(role, os.path.expanduser(text))

    repo, colon, path = text.partition(":")
    if not colon or "/" not in repo or not path:
        raise ValueError(
            f"{role_label(role)}: {value!r} names no checkpoint; expected "
            "<org>/<repo>:<path/inside/it>, an hf:// URL of one, or an absolute path")
    return Component(role, path, repo)


def _is_path(text: str) -> bool:
    """Whether a value is a file rather than a repository's contents.

    Rooted, as Lemonade reads it, or a Windows drive: a repo id is ``org/repo``, so the
    one-letter segment before a colon cannot be one. ``~/`` is included although
    Lemonade's own test rejects it, because a flag is typed by hand.
    """
    if text.startswith(("/", "\\", "~/", "~\\")):
        return True
    return len(text) > 2 and text[1] == ":" and text[2] in "/\\"


@dataclass(frozen=True)
class Recipe:
    """One recipe file: what to load, and what to tell a client about it."""

    name: str
    source: Path
    family: str
    components: Mapping[str, Component]
    registry: str = HUGGINGFACE
    labels: tuple[str, ...] = ()
    size: float = 0.0
    options: Mapping[str, Any] = field(default_factory=dict)

    @property
    def short(self) -> str:
        """The name as a listing shows it and as a caller types it: ``Anima-Base``."""
        return without_prefix(self.name)

    @property
    def alias(self) -> str:
        """The file's own name, accepted besides ``model_name``: the two differ for some
        of the shipped recipes, and a reader reaches for the name they typed."""
        return self.source.stem

    @property
    def medium_hint(self) -> str:
        """What a listing calls the medium, from ``labels``.

        A hint only. What a model produces is read off the loaded model, because a label
        is whatever whoever wrote the recipe believed.
        """
        for medium, label in (("mesh", "3d"), ("video", "video")):
            if label in self.labels:
                return medium
        return "image"


class _Skip(ValueError):
    """Not a recipe of ours, so the directory is simply not holding one here."""


def parse_recipe(path: Path) -> Recipe:
    """The recipe in ``path``, refused if it is ours and malformed.

    A file whose JSON cannot be read, or whose ``recipe`` names another backend, is not
    ours to judge: only a file that claims to be TheNoise's is held to the schema, so a
    directory of everyone's recipes reads without a warning per foreign file.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as problem:
        raise _Skip(f"{path}: {problem}") from problem
    if not isinstance(document, dict):
        raise _Skip(f"{path}: not a recipe object")
    mine = document.get("recipe")
    if mine is not None and mine != RECIPE:
        raise _Skip(f"{path}: recipe {mine!r} is not {RECIPE!r}")

    name = document.get("model_name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{path}: no model_name")
    given = document.get("checkpoints")
    if not isinstance(given, dict) or not given:
        raise ValueError(f"{path}: no checkpoints")
    unknown = sorted(set(given) - set(ROLES))
    if unknown:
        raise ValueError(f"{path}: unknown checkpoint roles {', '.join(unknown)} "
                         f"(known: {', '.join(ROLES)})")
    if "main" not in given:
        raise ValueError(f"{path}: no main checkpoint — every model starts with its DiT")

    # The key Lemonade's schema calls `source`, with `registry_source` accepted because
    # some of the shipped recipes were written against that older word.
    registry = document.get("source") or document.get("registry_source") or HUGGINGFACE
    if registry != HUGGINGFACE:
        raise ValueError(f"{path}: source {registry!r} is not supported "
                         f"(only {HUGGINGFACE!r})")

    components = {}
    for role in ROLES:
        if role not in given:
            continue
        try:
            components[role] = component_of(role, given[role])
        except ValueError as problem:
            # Which file is the point of the message: a directory of them reads at once.
            raise ValueError(f"{path}: {problem}") from problem

    labels = document.get("labels") or ()
    if not isinstance(labels, (list, tuple)):
        raise ValueError(f"{path}: labels are not a list")
    options = document.get("recipe_options") or {}
    if not isinstance(options, dict):
        raise ValueError(f"{path}: recipe_options are not an object")

    return Recipe(name=name.strip(), source=path, family=path.parent.name,
                  registry=registry, components=components, labels=tuple(str(one) for one in labels),
                  size=float(document.get("size") or 0.0), options=options)


def built_in_dir(package: Path | None = None, executable: Path | None = None,
                 name: str = "recipes") -> Path | None:
    """The set of ``name`` shipped with this install, or ``None`` when it has none.

    ``pools/`` is found the same way as ``recipes/``, which is why the directory name is
    an argument rather than a second copy of the answer.

    A checkout keeps the directory at the repository root, two levels above the package.
    A portable bundle keeps it beside the bundle's root — which is the interpreter's own
    directory on Windows, where ``python.exe`` sits at the root, and one level up on
    POSIX, where the interpreter sits in ``bin/``. A checkout's own set is asked first,
    so a venv that happens to hold a ``recipes/`` cannot win over it. An installed wheel
    has neither around it and carries its set inside the package.

    Answering ``None`` is the point: an install without them says so when asked rather
    than failing at import. Any other directory is ``--recipe-dir``, which is the
    only way to point somewhere else — one mechanism, named on the command line where it
    takes effect. The two arguments are the locations the answer is read from, which is
    how a test stands in a bundle's layout; production passes neither.
    """
    here = (package or Path(__file__)).resolve()
    interpreter = (executable or Path(sys.executable)).resolve()
    candidates = (here.parents[2] / name, interpreter.parent / name,
                  interpreter.parent.parent / name, here.parents[1] / name)
    return next((one for one in candidates if one.is_dir()), None)


#: A recipe names two options differently from the wire, because Lemonade's schema uses one
#: name across its engines and a recipe has to stay portable. Everything else passes through.
OPTION_NAMES = {"cfg_scale": "guidance_scale", "video_frames": "frames"}


def wire_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """A recipe's ``recipe_options`` in the names a request sends: a renaming, not a
    whitelist — an engine key nobody has heard of is still somebody's default."""
    return {OPTION_NAMES.get(one, one): value for one, value in options.items()}


def spellings(recipe: Recipe) -> tuple[str, ...]:
    """Every name a recipe answers to: as it is written, as a listing shows it, and the
    file's own name."""
    return (recipe.name, recipe.short, recipe.alias)


@dataclass(frozen=True)
class RecipeIndex:
    """The recipes a set of directories holds, by every name they answer to."""

    recipes: tuple[Recipe, ...]
    searched: tuple[Path, ...]
    by_name: Mapping[str, Recipe] = field(default_factory=dict, compare=False)
    #: Names two recipes answer to, which is why they answer to neither.
    ambiguous: Mapping[str, tuple[Recipe, ...]] = field(default_factory=dict,
                                                        compare=False)

    @property
    def known_names(self) -> tuple[str, ...]:
        """The names a listing shows, which is what a message about a name that is not
        one should offer. Both spellings of one recipe would only be noise."""
        return tuple(without_prefix(one.name) for one in self.recipes)

    def get(self, name: str) -> Recipe:
        """The recipe a caller named: bare, fully qualified, or the file's own name.

        Case-insensitive, and a name that answers to nothing says what was close, because
        the useful answer to ``Anima-Turbo`` next to ``Anima-Turbo-1.2`` is that name.

        Where the directories are is left out: this refusal goes to clients too, and a
        client can do nothing with a path on the server. ``searched_text`` is the part a
        reader at a command line wants, added by whoever is standing there.
        """
        key = name.strip().lower()
        found = self.by_name.get(key)
        if found is not None:
            return found
        clash = self.ambiguous.get(key)
        if clash:
            raise ValueError(f"{name!r} is more than one recipe "
                             f"({', '.join(one.name for one in clash)}): name one in full")
        close = get_close_matches(name.strip(), self.known_names, n=3)
        raise ValueError(f"no recipe {name!r}"
                         + (f"; did you mean "
                            f"{', '.join(repr(one) for one in close)}?" if close else ""))

    def searched_text(self) -> str:
        """Where this index looked, and how much it found: for a reader holding the machine."""
        return (f" ({len(self.recipes)} recipes in "
                f"{', '.join(str(one) for one in self.searched)})")


def load_recipes(dirs: Sequence[str] = ()) -> RecipeIndex:
    """Every recipe in ``dirs``, then the shipped ones.

    Searched in order, first name wins: a ``--recipe-dir`` replaces a recipe of the same
    name instead of joining with it, which is how a user overrides what we shipped. A
    file that claims to be ours and does not parse is reported and left out — one broken
    recipe takes no index down with it.
    """
    searched = [Path(one).expanduser() for one in dirs]
    built_in = built_in_dir()
    if built_in is not None and built_in not in searched:
        searched.append(built_in)

    chosen: dict[str, Recipe] = {}
    for directory in searched:
        for path in sorted(directory.rglob("*.json")):
            try:
                recipe = parse_recipe(path)
            except _Skip as skip:
                logger.debug("%s", skip)
                continue
            except ValueError as problem:
                logger.warning("%s", problem)
                continue
            if recipe.name.lower() in chosen:
                logger.debug("%s: superseded by an earlier %r", path, recipe.name)
                continue
            chosen[recipe.name.lower()] = recipe

    #: Every name a recipe answers to. A name two of them answer to is taken out of the
    #: index rather than decided: `user.Anima` and `builtin.Anima` are different models,
    #: and the one that wins a coin toss is the bug.
    by_name: dict[str, Recipe] = {}
    ambiguous: dict[str, list[Recipe]] = {}

    def claim(key: str, recipe: Recipe) -> None:
        if key in ambiguous:
            if not any(one is recipe for one in ambiguous[key]):
                ambiguous[key].append(recipe)
        elif key in by_name:
            if by_name[key] is not recipe:
                ambiguous[key] = [by_name.pop(key), recipe]
        else:
            by_name[key] = recipe

    for recipe in chosen.values():
        for key in spellings(recipe):
            claim(key.lower(), recipe)

    return RecipeIndex(recipes=tuple(chosen.values()), searched=tuple(searched),
                       by_name=by_name, ambiguous={key: tuple(one) for key, one
                                                   in ambiguous.items()})

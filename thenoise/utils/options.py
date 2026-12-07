"""The plumbing behind a declared knob: one dataclass field carrying its own words,
bounds and step, so that the CLI flags, the request schema, the PNG record and the
web UI form all come from the same line.

Two surfaces are built on it: the per-kind control-map options
(:mod:`thenoise.controlmap.options`) and the post-decode filter chain
(:mod:`thenoise.postprocess.options`). It is torch-free on purpose — the CLI derives
its flags from a declaration and must not need the GPU stack to parse them.

A knob is declared with :func:`option`, which is an ordinary ``dataclass`` field plus
metadata:

* ``label`` — the words the UI shows, ``help`` — the words ``--help`` shows;
* ``ge``/``le``/``step`` — what the knob accepts (``step`` is only ever a control
  granularity, never a validation rule);
* ``choices``/``pool`` — a pick-list instead of a number, the values being names the
  request sends and the pool naming the list the UI fills from;
* ``hint``/``ui_min``/``ui_max`` — what the control shows when the honest declared
  range is wider than a useful slider;
* anything else is stored untouched for the owning surface to interpret
  (``filter``/``stage`` for a filter chain, and ``whole``/``pref``/``stage``/``rungs``
  for a shape option).

Only ``label`` is required, so a knob nobody may leave at an unusable value cannot
forget to say what it accepts.
"""
from __future__ import annotations

import argparse
import numbers
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Optional, Sequence, Tuple, get_type_hints

#: The JSON type the web UI builds each knob's control from.
_JSON_TYPE = {bool: "boolean", int: "integer", float: "number", str: "string"}

#: ``dataclasses`` metadata key -> the word the schema and the UI use for it.
_WIRE_KEYS = (
    ("ge", "min"),
    ("le", "max"),
    ("step", "step"),
    ("choices", "choices"),
    ("pool", "pool"),
    ("hint", "hint"),
    ("ui_min", "ui_min"),
    ("ui_max", "ui_max"),
)


def option(
    default,
    *,
    label: str,
    help: str = "",
    ge: Optional[float] = None,
    le: Optional[float] = None,
    step: Optional[float] = None,
    choices: Optional[Sequence[str]] = None,
    pool: Optional[str] = None,
    hint: Optional[str] = None,
    ui_min: Optional[float] = None,
    ui_max: Optional[float] = None,
    **extra: Any,
):
    """One tunable: its default, the words shown for it, and what it accepts.

    Every knob on both surfaces has a *simple* default — the declaration doubles as
    the class attribute a flat request reads its default off.
    """
    meta: Dict[str, Any] = {"label": label}
    if help:
        meta["help"] = help
    for key, value in (
        ("ge", ge), ("le", le), ("step", step), ("choices", choices),
        ("pool", pool), ("hint", hint), ("ui_min", ui_min), ("ui_max", ui_max),
    ):
        if value is not None:
            meta[key] = value
    meta.update(extra)
    return field(default=default, metadata=meta)


def option_names(cls: type) -> tuple:
    """Every declared knob name, in declaration order."""
    return tuple(entry.name for entry in fields(cls))


def option_values(options) -> Dict[str, Any]:
    """A declaration's knob values as a flat ``{name: value}`` record."""
    return {entry.name: getattr(options, entry.name) for entry in fields(options)}


def option_meta(cls: type, name: str) -> Dict[str, Any]:
    """What one knob declared — used by surfaces that need a single field's bounds."""
    for entry in fields(cls):
        if entry.name == name:
            return entry.metadata
    raise KeyError(f"{cls.__name__} declares no knob {name!r}")


def declared_knobs(source: type):
    """A class decorator appending another class's declared knobs as ordinary fields.

    The target gains a real field per knob — same name, annotation and default — so a
    request object can carry the knobs flat without restating any of them:

    .. code-block:: python

        @dataclass
        @declared_knobs(PostprocessOptions)
        class GenerateRequest:
            prompt: str

    ``@dataclass`` must sit *above* it, so the fields exist by the time the dataclass
    collects them.
    """
    hints = get_type_hints(source)

    def decorate(target):
        declared = dict(getattr(target, "__annotations__", {}))
        for entry in fields(source):
            if entry.name in declared:
                raise ValueError(
                    f"{target.__name__} already declares {entry.name}, which "
                    f"{source.__name__} declares too"
                )
            declared[entry.name] = hints[entry.name]
            setattr(target, entry.name, entry.default)
        target.__annotations__ = declared
        return target

    return decorate


@dataclass(frozen=True)
class FilterSpec:
    """One filter in a declared chain: the knobs it reads, and the stage it runs in."""

    name: str
    options: Tuple[str, ...]
    stage: str


def defaults_of(cls: type) -> Dict[str, Any]:
    """Every knob's default: the value that asks for nothing."""
    return {entry.name: entry.default for entry in fields(cls)}


def chain_in_stage(chain: Tuple[FilterSpec, ...],
                   stage: str) -> Tuple[FilterSpec, ...]:
    """The filters of one stage, in chain order."""
    return tuple(spec for spec in chain if spec.stage == stage)


def apply_chain(carrier, options, specs: Tuple[FilterSpec, ...], filters: Dict,
                defaults: Dict[str, Any], check=None, on_filter=None):
    """Every filter ``specs`` names, in order, over ``carrier``.

    A filter whose knobs all still hold their default is skipped, so a request that asks
    for nothing returns the very object it was handed: a declared chain costs nothing
    when nobody asks anything of it.
    """
    for spec in specs:
        values = {name: getattr(options, name) for name in spec.options}
        if all(values[name] == defaults[name] for name in values):
            continue
        if on_filter is not None:
            on_filter(spec)
        carrier = filters[spec.name](carrier, **values)
        if check is not None:
            check()
    return carrier


def declared_chain(cls: type) -> Tuple[FilterSpec, ...]:
    """The filters of a declared surface, in field order, which is chain order."""
    chain, declared = [], set()
    for entry in fields(cls):
        meta = entry.metadata
        for key in ("filter", "stage"):
            if key not in meta:
                raise ValueError(f"{entry.name} declares no {key}")
        name, stage = meta["filter"], meta["stage"]
        if name in declared and chain[-1][0] != name:
            # a filter is handed all its knobs at once, so they cannot be split
            raise ValueError(
                f"{name} knobs must be declared together: {entry.name} splits them"
            )
        declared.add(name)
        if chain and chain[-1][0] == name:
            chain[-1] = (name, chain[-1][1] + (entry.name,), stage)
        else:
            chain.append((name, (entry.name,), stage))
    return tuple(FilterSpec(name, options, stage) for name, options, stage in chain)


def flat_values(source: type, holder: Any, noun: str = "knob") -> Dict[str, Any]:
    """The knobs of ``source`` read off anything that carries them flat — a request, an
    argparse namespace, a wire model — naming what a holder is missing."""
    missing = [entry.name for entry in fields(source) if not hasattr(holder, entry.name)]
    if missing:
        raise ValueError(f"{type(holder).__name__} carries no {noun} field "
                         f"{', '.join(missing)}")
    return {entry.name: getattr(holder, entry.name) for entry in fields(source)}


def _edge(meta: Dict[str, Any]) -> str:
    """How a declared knob says what it accepts, in the words a refusal shows."""
    low, high = meta.get("ge"), meta.get("le")
    return (f">= {low}" if high is None
            else f"<= {high}" if low is None
            else f"in [{low}, {high}]")


def validate(options) -> None:
    """Reject a value outside ``ge``/``le``, a choice that is not offered, a count that is
    not whole."""
    kind = getattr(options, "kind", "")
    for entry in fields(options):
        meta, value = entry.metadata, getattr(options, entry.name)
        if value is None:
            continue
        if (meta.get("whole") or meta.get("ge") is not None
                or meta.get("le") is not None) and not isinstance(value, numbers.Real):
            raise ValueError(f"{entry.name} is not a number: {value!r}")
        if meta.get("whole") and int(value) != value:
            raise ValueError(f"{entry.name} is a whole count, got {value}")
        low, high = meta.get("ge"), meta.get("le")
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"{entry.name} must be {_edge(meta)}, got {value}")
        choices = meta.get("choices")
        if choices is not None and value not in choices:
            named = f"{kind} " if kind else ""
            raise ValueError(
                f"unknown {named}{entry.name} {value!r}; expected one of {tuple(choices)}"
            )


def options_schema(cls: type) -> list:
    """One class's knobs as a form description: label, control, default, bounds."""
    hints = get_type_hints(cls)
    described = []
    for entry in fields(cls):
        meta = entry.metadata
        item: Dict[str, Any] = {
            "name": entry.name,
            "label": meta.get("label", entry.name),
            "type": _JSON_TYPE[hints[entry.name]],
            "default": entry.default,
        }
        for key, wire in _WIRE_KEYS:
            if key in meta:
                item[wire] = tuple(meta[key]) if key == "choices" else meta[key]
        described.append(item)
    return described


def _bounded(kind: type, name: str, meta: Dict[str, Any]):
    """A number parser that refuses a value outside the declared bounds."""
    if meta.get("ge") is None and meta.get("le") is None:
        return kind

    def parse(text: str):
        value = kind(text)
        low, high = meta.get("ge"), meta.get("le")
        if (low is not None and value < low) or (high is not None and value > high):
            raise argparse.ArgumentTypeError(f"{name} must be {_edge(meta)}, got {value}")
        return value

    return parse


def _simple(hint):
    """``Optional[X]`` parses as ``X``."""
    held = getattr(hint, "__args__", ())
    if type(None) in held:
        rest = [one for one in held if one is not type(None)]
        if len(rest) == 1:
            return rest[0]
    return hint


def wire_fields(source: type, *, ask_the_model: bool = False):
    """A declaration as ``pydantic.create_model`` field specs."""
    from pydantic import Field  # imported here: the CLI reads declarations, not models

    hints = get_type_hints(source)
    return {entry.name: (
        hints[entry.name],
        Field(default=None if ask_the_model else entry.default,
              **{key: entry.metadata[key] for key in ("ge", "le")
                 if key in entry.metadata},
              description=entry.metadata.get("help", "")),
    ) for entry in fields(source)}


def add_flags(
    parser: argparse.ArgumentParser,
    cls: type,
    *,
    prefix: str = "",
    dest_prefix: str = "",
    suppress_unset: bool = False,
    bounds: bool = False,
) -> None:
    """One flag per declared knob, named, typed and described from the declaration.

    ``prefix``/``dest_prefix`` namespace a shared parser (the control maps use
    ``--canny-low`` for the ``canny`` kind's ``low``). ``suppress_unset`` leaves a
    flag nobody passed off the namespace instead of stamping the declared default on
    it, which is what a parser holding several kinds' flags needs. ``bounds`` refuses
    an out-of-range number where argparse parses it rather than letting the
    :func:`validate` of the options dataclass catch it later.
    """
    hints = get_type_hints(cls)
    for entry in fields(cls):
        meta = entry.metadata
        flag = f"--{prefix}-" if prefix else "--"
        flag += entry.name.replace("_", "-")
        said = "the model's" if entry.default is None else entry.default
        help = f"{meta.get('help', '')} (default: {said})".strip()
        kind = _simple(hints[entry.name])
        default = argparse.SUPPRESS if suppress_unset else entry.default
        if kind is bool:
            parser.add_argument(
                flag, dest=f"{dest_prefix}{entry.name}", action=argparse.BooleanOptionalAction,
                default=default, help=help,
            )
            continue
        kwargs: Dict[str, Any] = {
            "dest": f"{dest_prefix}{entry.name}",
            "type": _bounded(kind, entry.name, meta) if bounds else kind,
            "default": default,
            "help": help,
        }
        if meta.get("choices"):
            kwargs["choices"] = list(meta["choices"])
        parser.add_argument(flag, **kwargs)


__all__ = [
    "FilterSpec",
    "add_flags",
    "apply_chain",
    "chain_in_stage",
    "declared_chain",
    "defaults_of",
    "declared_knobs",
    "flat_values",
    "option",
    "option_meta",
    "option_names",
    "option_values",
    "options_schema",
    "validate",
    "wire_fields",
]

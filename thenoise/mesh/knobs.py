"""The mechanism of a shape knob: a model declares its own in ``MESH_KNOBS``."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple


@dataclass(frozen=True)
class Knob:
    """One knob: what it accepts, the reason for the edges, and where a pane puts it."""

    label: str
    low: float
    high: float
    why: str
    whole: bool = False
    rungs: Tuple[Tuple[Optional[str], float], ...] = ()
    relative: bool = True
    pref: Optional[str] = None
    step: int = 1
    stage: Optional[str] = None
    block: Optional[str] = None


DEFAULT_MESH_SCALE = 1.0

SHARED: Dict[str, Knob] = {
    "scale": Knob("Export scale", 0.001, 1000.0,
                  "a mesh is read at about ±1, so past this someone is reading a unit, "
                  "not sizing a shape",
                  rungs=(("×0.5", 0.5), ("×1", 1), ("×2", 2), ("×4", 4))),
}


def edges(knobs: Mapping[str, Knob], name: str) -> tuple[float, float, str]:
    """``name``'s edges and the reason for them: the check, the refusal and the menu."""
    try:
        one = knobs[name]
    except KeyError:
        raise KeyError(f"no knob named {name!r}; this model has "
                       f"{', '.join(sorted(knobs)) or 'none'}") from None
    return one.low, one.high, one.why


def rung_values(knob: Knob, own: float) -> list[dict]:
    """Each rung's word against the model's own figure, a rung a request would be refused
    for left out whole. A rung with no word is called by the number it gives."""
    offered = []
    for word, ratio in knob.rungs:
        figure = own * ratio if knob.relative else ratio
        value = round(figure) if knob.whole else round(figure, 10)
        if knob.low <= value <= knob.high and value not in [one["value"] for one in offered]:
            offered.append({"value": value, "name": word or str(value)})
    return offered


def pane_menu(knobs: Mapping[str, Knob], prefs: Mapping[str, Any]) -> dict:
    """What a pane may draw for one model. ``menus`` steps every knob the model varies;
    ``blocks`` names the fields only it has, by the block they belong in.

    A knob the model has no figure for is in neither, so its field is never drawn"""
    menus: Dict[str, list] = {}
    blocks: Dict[str, list] = {}
    for name, knob in knobs.items():
        own = prefs.get(knob.pref or name)
        if own is None:
            continue
        menus[name] = rung_values(knob, own)
        if knob.block:
            blocks.setdefault(knob.block, []).append({"name": name, "label": knob.label,
                                                      "default": own})
    return {"menus": menus, "blocks": blocks,
            "labels": {name: knobs[name].label for name in menus}}


def values_of(request: Any, knobs: Mapping[str, Knob],
              prefs: Mapping[str, Any]) -> Dict[str, Any]:
    """What this run's knobs are worth: the request's figure, else the model's. A name this model does not declare is dropped rather than refused"""
    asked = dict(request.model_extra or {})
    solved = {}
    for name, knob in knobs.items():
        value = asked.get(name)
        if value is None:
            value = prefs.get(knob.pref or name)
        if value is None:
            continue
        if knob.step > 1 and value % knob.step:
            raise ValueError(f"{name} comes in multiples of {knob.step}, got {value}: "
                             f"{knob.why}")
        if not knob.low <= value <= knob.high:
            raise ValueError(f"{name} must be between {knob.low} and {knob.high}, "
                             f"got {value}: {knob.why}")
        solved[name] = value
    return solved


__all__ = ["DEFAULT_MESH_SCALE", "Knob", "SHARED", "edges", "pane_menu", "rung_values",
           "values_of"]

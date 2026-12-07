"""What can be extracted, and one resident control map at a time: model-free,
device-bound, and last-used stays loaded, like ``PixelUpscalerManager``.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

from thenoise.store.hub import pool_dir
from thenoise.utils.device import release_device_memory
from .base import ControlMapOptions, ControlMap
from .canny import CannyControlMap
from .depth import DepthControlMap
from .lineart import LineartControlMap
from .options import OPTIONS_BY_KIND, options_schema
from .pose import PoseControlMap
from .softedge import SoftedgeControlMap

#: Control-map kind -> the weights-free implementations it always has; the rest come from discovery.
REGISTRY: Dict[str, List[Type[ControlMap]]] = {
    CannyControlMap.kind: [CannyControlMap],
    LineartControlMap.kind: [LineartControlMap],
    SoftedgeControlMap.kind: [SoftedgeControlMap],
}

#: A checkpoint's ``model_type`` -> what it is for, by reading ``config.json`` rather
#: than trusting a directory name. A person detector is a pose companion, not a kind.
_MODEL_TYPE_KINDS = {
    "depth_anything": "depth",
    "vitpose": "pose",
    "rt_detr": "detector",
}

#: The class behind each discoverable kind.
_KIND_CLASSES = {
    DepthControlMap.kind: DepthControlMap,
    PoseControlMap.kind: PoseControlMap,
}

#: The companion checkpoints a kind needs, as ``kind -> (load keyword, discovered kind)``.
_RESOURCES = {PoseControlMap.kind: ("detectors", "detector")}

logger = logging.getLogger(__name__)


def _kind_of_config(path: str) -> Optional[str]:
    """The kind a checkpoint directory's ``config.json`` implements, or ``None``.

    Unreadable answers ``None`` rather than raising: one half-written checkpoint may not
    take the listing of the others down.
    """
    try:
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
        model_type = config.get("model_type", "")
    except (OSError, ValueError, AttributeError):
        logger.warning("%s is not a control-map checkpoint", path)
        return None
    return _MODEL_TYPE_KINDS.get(model_type)


class ControlMapManager:
    """Availability and residency for the control-map pool."""

    def __init__(self, device: Any, controlmap_dir: str = "", store_dir: str = ""):
        self.device = device
        self.controlmap_dir = controlmap_dir
        self._store_dir = store_dir
        self._resident: Optional[ControlMap] = None
        self._resident_holds_weights = False
        # None, not an empty stamp: the first look must walk whatever the directory is.
        self._seen: Optional[tuple] = None
        self._paths: Dict[str, Dict[str, str]] = self._current()

    def available(self) -> Dict[str, List[str]]:
        """The kinds on offer, each with the names of the implementations it has."""
        result = {}
        for kind in self._known_kinds():
            entries = self._implementations(kind)
            if entries and not self._missing(kind):
                result[kind] = [name for name, _, _ in entries]
        return result

    def missing(self) -> Dict[str, str]:
        """Each kind the engine knows that cannot run yet, with what would complete it."""
        return {kind: f"{reason}; {self._fetch(kind)}"
                for kind in self._known_kinds() if (reason := self._missing(kind))}

    def detectors(self) -> List[str]:
        """The person detectors on disk, which a ``pose`` request picks from."""
        return sorted(self._current().get("detector", {}))

    def defaults(self) -> Dict[str, str]:
        """Each kind's default implementation: the first one on offer."""
        return {kind: names[0] for kind, names in self.available().items() if names}

    def options_for(self, kind: str, **values: Any) -> ControlMapOptions:
        """The option dataclass of ``kind`` filled from the caller's fields."""
        cls = OPTIONS_BY_KIND.get(kind)
        if cls is None:
            raise ValueError(
                f"no control map for {kind!r}; available: {', '.join(OPTIONS_BY_KIND)}"
            )
        return cls(**values)

    def option_schemas(self) -> Dict[str, List[Dict[str, Any]]]:
        """Each kind's request fields, described for the web UI to build its form from."""
        return {kind: options_schema(cls) for kind, cls in OPTIONS_BY_KIND.items()}

    def get(self, kind: str, name: str = "") -> ControlMap:
        """The resident control map for ``kind``, loading it when the resident differs.
        An empty ``name`` is the kind's default; the caller holds the inference lock."""
        if reason := self._missing(kind):
            raise ValueError(f"the {kind} control map {reason}; {self._fetch(kind)}")
        entries = self._implementations(kind)
        if not entries:
            raise ValueError(
                f"no control map for {kind!r}; "
                f"available: {', '.join(self.available())}"
            )
        chosen = next((entry for entry in entries if not name or entry[0] == name), None)
        if chosen is None:
            raise ValueError(
                f"no {kind} control map named {name!r}; "
                f"available: {', '.join(entry[0] for entry in entries)}"
            )
        name, cls, path = chosen
        if self._resident is not None and self._resident.name != name:
            self.unload()
        if self._resident is None:
            controlmap = cls()
            controlmap.load(self.device, path, **self._resources(kind))
            self._resident = controlmap
            # A weights-free kind has nothing on the device to give back.
            self._resident_holds_weights = path is not None
        return self._resident

    def _implementations(self, kind: str) -> List[Tuple[str, Type[ControlMap], Optional[str]]]:
        """``(name, class, weights path)`` per implementation of ``kind`` on offer."""
        entries = [(cls.name, cls, None) for cls in REGISTRY.get(kind, ())]
        for name, path in self._current().get(kind, {}).items():
            entries.append((name, _KIND_CLASSES[kind], path))
        return entries

    def _controlmap_class(self, kind: str) -> Type[ControlMap]:
        """The class behind ``kind`` (registry or discoverable), or a ValueError for an unknown kind."""
        classes = REGISTRY.get(kind)
        if classes:
            return classes[0]
        cls = _KIND_CLASSES.get(kind)
        if cls:
            return cls
        raise ValueError(
            f"no controlmap for {kind!r}; "
            f"available: {', '.join(self.available())}"
        )

    def _missing(self, kind: str) -> str:
        """What ``kind`` still needs before it can run, or ``""`` when it can: a
        discoverable one needs its checkpoint, and pose needs a person detector too."""
        if kind in _KIND_CLASSES and not self._implementations(kind):
            return (f"has no checkpoint in {self.controlmap_dir}" if self.controlmap_dir
                    else "has no checkpoint in the control-map directory")
        if kind == PoseControlMap.kind and not self.detectors():
            return "needs a person detector (RT-DETR) beside its keypoint model"
        return ""

    def _fetch(self, kind: str) -> str:
        """How to fill the gap, quoted with every reason.

        Our own command fills the store's pool and no other, so it is quoted only when
        that is the directory being read: a caller who pointed ``--controlmap-dir`` at a
        mounted volume is told where to put files, not sent to fetch them where they will
        never be read.
        """
        if self.controlmap_dir and Path(self.controlmap_dir) != Path(
            pool_dir("controlmaps", self._store_dir)
        ):
            return "nothing fetches into that directory: put a checkpoint there by hand"
        return f"run '{self._controlmap_class(kind).DOWNLOAD}' to fetch it"

    def _resources(self, kind: str) -> Dict[str, Any]:
        """The companion checkpoints ``kind`` loads beside its own weights."""
        companion = _RESOURCES.get(kind)
        if not companion:
            return {}
        keyword, discovered = companion
        return {keyword: dict(self._current().get(discovered, {}))}

    def _known_kinds(self) -> List[str]:
        """Every kind the engine knows, whether or not a checkpoint is on disk."""
        return sorted(set(REGISTRY) | set(_KIND_CLASSES))

    def _current(self) -> Dict[str, Dict[str, str]]:
        """The pool as it is on disk now, walked again when its contents changed: the
        checkpoints arrive while a server runs, and a listing that stopped reading at
        startup would report the fetch did nothing. Checking is a stat per entry.
        """
        stamp = self._stamp()
        if stamp != self._seen:
            self._seen, self._paths = stamp, self._discover()
        return self._paths

    def _stamp(self) -> tuple:
        """What the pool holds and when each part last changed, two levels deep because a
        checkpoint is one flat directory: a file finished in place then changes the answer
        too, not only a directory appearing.
        """
        found: list[tuple] = []
        try:
            with os.scandir(self.controlmap_dir) as entries:
                for one in entries:
                    found.append((one.name, "", one.stat().st_mtime_ns))
                    if one.is_dir():
                        with os.scandir(one.path) as inside:
                            found.extend((one.name, sub.name, sub.stat().st_mtime_ns)
                                         for sub in inside)
        except OSError:
            return ()
        return tuple(sorted(found))

    def _discover(self) -> Dict[str, Dict[str, str]]:
        """``kind -> name -> directory``, from each subdirectory's ``config.json``."""
        paths: Dict[str, Dict[str, str]] = {}
        if not self.controlmap_dir or not os.path.isdir(self.controlmap_dir):
            return paths
        for entry in sorted(os.listdir(self.controlmap_dir)):
            directory = os.path.join(self.controlmap_dir, entry)
            config = os.path.join(directory, "config.json")
            if not os.path.isfile(config):
                continue
            kind = _kind_of_config(config)
            if kind:
                paths.setdefault(kind, {})[entry] = directory
        return paths

    def unload(self) -> None:
        """Drop the resident control map; a no-op when nothing is loaded."""
        if self._resident is None:
            return
        had_weights = self._resident_holds_weights
        self._resident.unload()
        self._resident = None
        self._resident_holds_weights = False
        if had_weights:
            release_device_memory(self.device)


__all__ = ["ControlMapManager", "REGISTRY"]

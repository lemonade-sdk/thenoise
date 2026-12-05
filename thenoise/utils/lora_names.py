"""Every name a LoRA may give a layer that can carry one.

Trainers name the same layer several ways: the module path a model builds, the name the
checkpoint stores it under, another library's name for it (``to_q`` for one third of a
fused ``qkv``), and each of those with a container prefix or flattened kohya-style. A
model declares the names that are its own business as ``Alias`` entries; the rest is
spelled out here, once, for every model.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, Iterable, Mapping, NamedTuple, Optional, Sequence, Tuple

from thenoise.utils.setup_logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


class Alias(NamedTuple):
    """Other names for every layer whose path fully matches ``target``.

    ``names`` are ``re.sub`` templates over that match. One name stands for the whole
    layer; several name its stacked row blocks in order, such as ``to_q``, ``to_k`` and
    ``to_v`` of a fused ``qkv``.
    """

    target: str
    names: Tuple[str, ...]


class Name(NamedTuple):
    """What a LoRA module name stands for: a layer, or block ``part`` of its ``parts``."""

    path: str
    part: int = 0
    parts: int = 1


def stacked(fused: str, parts: Tuple[str, ...]) -> Alias:
    """A fused layer named ``fused`` is also its ``parts``, trained apart, in row order."""
    return Alias(rf"(.*\.)?{re.escape(fused)}", tuple(rf"\g<1>{p}" for p in parts))


QKV = stacked("qkv", ("to_q", "to_k", "to_v"))
GATE_UP = stacked("gate_up", ("gate_layer", "proj"))


def renamed(renames: Iterable[Tuple[str, str]]) -> Tuple[Alias, ...]:
    """Aliases from a checkpoint's ``(old, new)`` substring renames: ``new`` is also ``old``."""
    return tuple(
        Alias(rf"(.*?){re.escape(new.rstrip('.'))}((?:\..*)?)", (rf"\g<1>{old.rstrip('.')}\g<2>",))
        for old, new in renames
    )


def spellings(name: str) -> Tuple[str, ...]:
    """Every spelling of a dotted module name a LoRA may use, in match order."""
    flat = name.replace(".", "_")
    return (
        f"lora_unet_{flat}",
        flat,
        f"diffusion_model.{name}",
        f"model.diffusion_model.{name}",
        f"transformer.{name}",
        name,
        f"base_model.model.{name}",
        f"diffusion_model.transformer.{name}",
        f"lycoris_{flat}",
        f"lora_transformer_{flat}",
        f"lora_unet__{flat}",
    )


def lora_names(
    paths: Sequence[str],
    aliases: Sequence[Alias] = (),
    native: Optional[Mapping[str, str]] = None,
) -> Dict[str, Tuple[int, Name]]:
    """Every name a LoRA may use for each of ``paths``, with its rank in match order.

    A layer goes by its own path, by ``native[path]`` (the name its checkpoint stores it
    under), and by every alias whose target it matches. Every layer's own path is claimed
    before any other name, so another layer's alias can't take it. Past that, when two
    layers share a spelling, the first path keeps it and the clash is logged.
    """
    native = native or {}
    names: Dict[str, Tuple[int, Name]] = {}
    clashes: Dict[Tuple[str, str], str] = {}

    def claim(dotted: str, name: Name) -> None:
        for rank, spelling in enumerate(spellings(dotted)):
            claimed = names.setdefault(spelling, (rank, name))[1]
            if claimed.path != name.path:
                clashes.setdefault((claimed.path, name.path), dotted)

    for path in paths:
        claim(path, Name(path))
    for path in paths:
        if native.get(path, path) != path:
            claim(native[path], Name(path))
        for alias in aliases:
            if (m := re.fullmatch(alias.target, path)) is None:
                continue
            count = len(alias.names)
            for i, template in enumerate(alias.names):
                claim(m.expand(template), Name(path, i, count))
    for (kept, lost), dotted in clashes.items():
        logger.warning("LoRA name %s fits both %s and %s; using %s", dotted, kept, lost, kept)
    return names

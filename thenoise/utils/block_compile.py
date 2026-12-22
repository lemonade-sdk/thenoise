"""One home for the ``torch.compile`` policy on model blocks.

Compilation is lenient: a graph break costs speed, never correctness.
``breaks`` is not a runtime switch — every region compiles identically — it
pins the region's graph-break baseline for the ``compile_audit``.
"""
from __future__ import annotations

import torch

#: ``<module>.<qualname>`` -> the pinned graph-break baseline of the region.
REGIONS: dict[str, int] = {}


def compile_block(*, breaks: int):
    """Decorate a block's ``torch.compile``; ``breaks`` records the audit
    baseline and has no runtime effect."""
    def decorate(fn):
        REGIONS[f"{fn.__module__}.{fn.__qualname__}"] = breaks
        return torch.compile(fn, fullgraph=False)
    return decorate

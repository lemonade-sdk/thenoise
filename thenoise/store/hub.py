"""Where checkpoints live, and which of them are already here.

The store is the Hugging Face hub cache — ``models--org--repo/refs/main`` over
``snapshots/<revision>/``, the layout ``hf download`` writes. Lemonade resolves the same
directory and writes the same layout (``lemonade``'s ``resolve_hf_cache_dir()`` and
``docs/dev/model-registries.md``), so a model either tool pulled is the other's, and
nothing is copied to make that true.

Nothing here reaches the network: ``try_to_load_from_cache`` answers from what is on
disk. A component that is not there is reported, not fetched.
"""
from __future__ import annotations

from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from huggingface_hub import constants

from .recipes import Component


def cache_root(store_dir: str = "") -> Path:
    """The store: ``--store-dir`` when given, else the hub's own answer.

    ``HF_HUB_CACHE`` and ``HF_HOME`` are read by ``huggingface_hub`` and not repeated
    here, which is what keeps the two tools looking in one place.
    """
    root = Path(store_dir).expanduser() if store_dir else Path(constants.HF_HUB_CACHE)
    return root.resolve()


def resolve(component: Component, root: Path) -> str | None:
    """The file a component names, or ``None`` when it is not on this machine.

    A component whose value was a path is that path, if it exists: a recipe may map a
    checkpoint nobody can download, and it is then the only place it is looked for.
    """
    if component.local:
        path = Path(component.path)
        return str(path) if path.is_file() else None
    found = try_to_load_from_cache(component.repo_id, component.path,
                                   cache_dir=str(root))
    # ``None`` is absent, ``_CACHED_NO_EXIST`` absent at the revision we would use.
    return found if isinstance(found, str) else None

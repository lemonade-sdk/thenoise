from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional, Sequence

from thenoise.utils.device import elapsed
from thenoise.utils.pipeline_cache import PipelineCache

logger = logging.getLogger(__name__)


class Stages:
    """The stage boundary of one controller: residency, retried work, cache slot."""

    def __init__(self, model, cache: PipelineCache):
        self._model = model
        self._cache = cache

    def run(self, work: Callable[..., Any], *args, resident: Sequence[str], pixels: int,
            cache: Optional[str] = None, key: Any = None,
            prepare: Optional[Callable[[], None]] = None, **kwargs) -> Any:
        """``work(*args)`` with ``resident`` held, cached under ``cache`` when named."""
        if cache is not None and self._cache.hit(cache, key):
            return self._cache.get(cache)
        since = time.perf_counter()
        with self._model.memory.stage(*resident, pixels=pixels) as stage:
            if prepare is not None:
                prepare()
            value = stage.run(work, *args, **kwargs)
        logger.info("stage %s: %.1f s", getattr(work, "__name__", work), elapsed(since))
        if cache is not None:
            self._cache.store(cache, key, value)
        return value


__all__ = ["Stages"]

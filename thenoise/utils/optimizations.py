"""The ``optimizations`` seam: lossy accelerations a run may permit.

A name is a permission, not a switch: the engine takes one where the model ships
it, the hardware answers for it, and the step says it pays.
"""

from typing import Iterable, Tuple

#: Quantized attention on the heads SDPA serves badly.
INT8_ATTENTION = "int8_attention"
#: Block-sparse routing, per the family's own ``sparse`` recipe.
SPARSE_ATTENTION = "sparse_attention"
#: The step-invariant-prefix K/V cache of ``thenoise.dit.kvcache``.
KVCACHE = "kv_cache"
#: Coarse-to-fine early steps, per the model's own fitted spectrum (C2S).
COARSE_PHASE = "coarse_phase"

#: Every name the engine knows; anything else a request names is a typo.
OPTIMIZATIONS = (INT8_ATTENTION, SPARSE_ATTENTION, KVCACHE, COARSE_PHASE)

#: What an unset request permits; models override it in their ``DEFAULT_PREFS``.
DEFAULT_OPTIMIZATIONS = (INT8_ATTENTION,)

#: The word for exact-everything; never joined with other names.
NONE = "none"

OPTIMIZATIONS_HELP = (
    "comma-separated list of the lossy accelerations this run permits, replacing the "
    "model's defaults; none computes everything exactly. A name permits, it does not "
    "force: the engine takes one only where it pays off. /health lists what the "
    "loaded model answers.")


def parse_optimizations(value: str) -> Tuple[str, ...]:
    """``a,b`` text as a name tuple; ``none`` as the empty one."""
    return checked(text.split(",") if (text := value.strip()) else ())


def checked(values: Iterable[str]) -> Tuple[str, ...]:
    """A request's names as a deduplicated tuple, refusals and all.

    An empty list is a legitimate answer -- exact-everything; an empty *name* is a
    stray comma.
    """
    names = tuple(part.strip() for part in values)
    if not all(names):
        raise ValueError(f"an empty name is not an optimization: {', '.join(names)}")
    if names == (NONE,):
        return ()
    unknown = [one for one in names if one not in OPTIMIZATIONS]
    if unknown:
        raise ValueError(
            f"unknown optimization(s) {', '.join(unknown)}: the engine answers "
            f"{', '.join(OPTIMIZATIONS)}, or {NONE} for none")
    return tuple(dict.fromkeys(names))


#: The run's permitted names. Read inside compiled blocks, so switching it retraces
#: the gated regions: only run setup writes it, never a trace.
_allowed: Tuple[str, ...] = DEFAULT_OPTIMIZATIONS


def set_run(names: Iterable[str]) -> None:
    """Permit ``names`` for the run. Call outside a trace."""
    global _allowed
    _allowed = tuple(names)


def allowed() -> Tuple[str, ...]:
    """What this run permits."""
    return _allowed


__all__ = ["INT8_ATTENTION", "SPARSE_ATTENTION", "KVCACHE", "COARSE_PHASE",
           "OPTIMIZATIONS", "DEFAULT_OPTIMIZATIONS", "NONE",
           "OPTIMIZATIONS_HELP",
           "parse_optimizations", "checked", "set_run", "allowed"]

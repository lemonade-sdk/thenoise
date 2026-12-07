"""The pools over HTTP: what may be fetched here, and the queued fetch that fills one.

A pool is model-free, so filling one neither waits for the resident model nor disturbs it.
What makes it safe is what makes ``POST /models/load`` safe: a name can only be an entry of a
shipped manifest, never a path and never a repository a client chose. Fetching one LoRA from
a named repository is therefore not offered — this server cannot tell who is asking — and
stays a command the owner runs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from fastapi import FastAPI
from pydantic import BaseModel

from ..jobs import JobPlan, JobQueue
from ..jobs_http import submit_job
from . import acquire
from .hub import FetchError, write_refusal
from .manager import clock
from .pools import Pool, get_pool


class PoolRequest(BaseModel):
    """Nothing is the manifest's defaults, ``all`` is every entry, else one id."""

    variant: str = ""


def pool_view(pools: Sequence[Pool], name: str, directory: str) -> dict:
    """The two keys a listing says about filling: ``fetchable`` and ``writable``.

    No manifest, no offer: a wheel install has none and its listing still has the nets a user
    put in the directory. ``writable`` is ``write_refusal``'s courtesy, so a fill re-checks.
    """
    found = [one for one in pools if one.name.lower() == name.strip().lower()]
    where = Path(directory) if found and directory else None
    return {
        "fetchable": acquire.offer(found[0], where) if where else [],
        "writable": bool(where) and write_refusal(where) is None,
    }


def download_plan(pool: Pool, into: Path, variant: str) -> JobPlan:
    """The queued fill. The manifest and the directory are read here, so a bad name or a
    read-only pool answers the request; the registry, the sizes and the free space are read
    when the job runs, which is also what stops two identical requests fetching twice.
    """
    entries = acquire.entries_of(pool, variant)
    if any(not one.here(into) for one in entries) and (refusal := write_refusal(into)):
        raise FetchError(f"nothing can be fetched into {into}: {refusal}", "read-only")

    def fill(payload, token, progress, destination) -> None:
        todo = acquire.plan(pool, entries, into)
        progress("downloading", 0, todo.bytes_to_write)
        acquire.fetch(pool, entries, into, planned=todo, show=False,
                      on_progress=clock(progress, todo.bytes_to_write))

    return JobPlan(kind="pool", model=pool.name, payload=None,
                   public={"action": "download", "pool": pool.name,
                           "variant": variant.strip().lower() or "default",
                           "entries": [one.id for one in entries],
                           "size_gb": round(sum(one.size for one in entries), 3)},
                   render=fill)


def install_pool_routes(app: FastAPI, queue: JobQueue, runtime,
                        pools: Sequence[Pool]) -> None:
    """Mount the fills. ``pools`` is read once at startup, as the recipe index is.

    What gets filled is the directory this server reads, so the bytes are usable without a
    restart wherever ``--upscaler-dir`` and ``--controlmap-dir`` pointed it.
    """

    def fill(name: str, directory: str, req: PoolRequest):
        pool = get_pool(name, pools)
        return submit_job(queue, f"{name} download",
                          lambda: download_plan(pool, Path(directory or pool.directory()),
                                                req.variant))

    @app.post("/controlmaps/download", status_code=202)
    def download_controlmaps(req: PoolRequest):
        """Fetch the control-map checkpoints, which is how a pose or depth request that
        answered "has no checkpoint" gets answered."""
        return fill("controlmaps", runtime.controlmaps.controlmap_dir, req)

    @app.post("/upscalers/download", status_code=202)
    def download_upscalers(req: PoolRequest):
        """Fetch the pixel upscaler nets."""
        return fill("upscalers", runtime.pixel_upscalers.upscaler_dir, req)


__all__ = ["PoolRequest", "download_plan", "install_pool_routes", "pool_view"]

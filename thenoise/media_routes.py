"""The write routes of a queued medium: the file at once, and the job."""

#: No `from __future__ import annotations` here: FastAPI must see the live request class.

from typing import Callable

from fastapi import FastAPI

from .api_errors import WRONG_MEDIUM, error, guarded
from .jobs import JobPlan, JobQueue
from .jobs_http import content_response, submit_job
from .store.recipes import name_matches


def check_model(identity: Callable[[], tuple], name: str | None) -> None:
    """Refuse a request that names a model other than the resident one.

    ``identity()`` is asked per request rather than captured at mount, because a load can
    be swapped under a route that outlived it. A caller may name the resident model by the
    recipe it was loaded from or by the engine name, which is how a client written before
    recipes keeps working.
    """
    recipe, engine = identity()
    if name and name != engine and not (recipe and name_matches(recipe, name)):
        raise ValueError(f"model {name!r} is not loaded")


def install_media_routes(app: FastAPI, queue: JobQueue, planner: Callable[..., JobPlan],
                         identity: Callable[[], tuple], medium: str,
                         request_model: type) -> None:
    """Mount ``/{medium}`` and ``/jobs/{medium}``: one plan, so both refuse a request alike."""
    def checked_plan(req) -> JobPlan:
        check_model(identity, req.model)
        return planner(req.to_spec())

    @app.post(f"/{medium}")
    def generate(req: request_model):
        """Return the rendered file directly, using the same renderer as the medium's jobs."""
        return guarded(f"{medium} generation", lambda: queue.render_sync(checked_plan(req)),
                       content_response, envelope=error, statuses=WRONG_MEDIUM)

    @app.post(f"/jobs/{medium}", status_code=202)
    def create_job(req: request_model):
        return submit_job(queue, f"{medium} job", lambda: checked_plan(req))


__all__ = ["check_model", "install_media_routes"]

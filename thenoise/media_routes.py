"""The write routes of a queued medium: the file at once, and the job."""

#: No `from __future__ import annotations` here: FastAPI must see the live request class.

from typing import Callable

from fastapi import FastAPI

from .api_errors import WRONG_MEDIUM, error, guarded
from .jobs import JobPlan, JobQueue
from .jobs_http import content_response, submit_job


def install_media_routes(app: FastAPI, queue: JobQueue, planner: Callable[..., JobPlan],
                         medium: str, request_model: type) -> None:
    """Mount ``/{medium}`` and ``/jobs/{medium}``: one plan, so both refuse a request alike."""

    def planned(req) -> JobPlan:
        return planner(req.to_spec())

    @app.post(f"/{medium}")
    def generate(req: request_model):
        """Return the rendered file directly, using the same renderer as the medium's jobs."""
        return guarded(f"{medium} generation", lambda: queue.render_sync(planned(req)),
                       content_response, envelope=error, statuses=WRONG_MEDIUM)

    @app.post(f"/jobs/{medium}", status_code=202)
    def create_job(req: request_model):
        return submit_job(queue, f"{medium} job", lambda: planned(req))


__all__ = ["install_media_routes"]

"""The model API: what may be loaded here, and the queued swap that loads or unloads it.

A load answers 202 and is polled on ``/jobs/{id}``, because fetching a checkpoint takes
minutes and no request here may wait for one. The index is the opposite: it reads the
recipe directories and the disk, so it answers offline, at any time, whatever is loaded.
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from ..api_errors import MODEL_LOAD, guarded, json_error
from ..jobs import JobQueue
from ..jobs_http import submit_job
from .manager import load_plan, unload_plan


class LoadRequest(BaseModel):
    """Which recipe to make resident, and whether fetching it is allowed.

    ``download: false`` loads only if every checkpoint is already in the store, and the
    refusal then lists what is missing and what each would cost.
    """

    name: str
    download: bool = True


def install_model_routes(app: FastAPI, queue: JobQueue, runtime) -> None:
    """Mount the index and the two swaps. No gate: this server has no authentication at
    all, so what makes the surface safe is that a name here can only be a recipe, never a
    path (:mod:`thenoise.store.manager`).
    """

    def resident() -> str | None:
        recipe = runtime.recipe
        return recipe.name if recipe else None

    @app.get("/models")
    def list_models():
        store = runtime.store
        name = resident()
        return {"loaded": name,
                "models": [{**store.entry(one), "loaded": one.name == name}
                           for one in store.index.recipes]}

    @app.get("/models/{name}")
    def get_model(name: str):
        """One recipe, by any name it answers to. A name that is not one is answered the
        same way the CLI answers it: with the names that were close.
        """
        def found():
            store = runtime.store
            entry = store.entry(store.recipe(name))
            return {**entry, "loaded": entry["full_name"] == resident()}

        return guarded("model lookup", found, lambda entry: entry, envelope=json_error)

    @app.post("/models/load", status_code=202)
    def load_model(req: LoadRequest):
        return submit_job(queue, "model load",
                          lambda: load_plan(runtime.store, runtime, req.name,
                                            download=req.download),
                          statuses=MODEL_LOAD)

    @app.post("/models/unload", status_code=202)
    def unload_model():
        return submit_job(queue, "model unload", lambda: unload_plan(runtime))


__all__ = ["LoadRequest", "install_model_routes"]

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .errors import MediumMismatch


@dataclass(frozen=True)
class Medium:
    """What a medium runs through, and what it answers on the wire."""

    controller: Callable[[Any, Any], Any]
    routes: Callable[[Any, Any, Any], None]
    figures: Callable[[Any], dict] | None = None
    tail: Callable[[], type] | None = None


def _image_controller(model, pixel_upscalers):
    from .pipeline import PipelineController

    return PipelineController(model, pixel_upscalers)


def _video_controller(model, pixel_upscalers):
    from .video.controller import VideoPipelineController

    return VideoPipelineController(model)


def _mesh_controller(model, pixel_upscalers):
    from .mesh.controller import MeshPipelineController

    return MeshPipelineController(model)


def _image_routes(app, jobs, runtime):
    from .api import install_image_job_routes

    install_image_job_routes(app, jobs, runtime)


def _video_routes(app, jobs, runtime):
    from .video.http import install_video_routes
    from .video.service import video_planner

    install_video_routes(app, jobs, video_planner(runtime))


def _mesh_figures(model):
    from .mesh.options import figures
    return figures(model.MESH_OPTIONS, model.default_prefs)


def _mesh_tail():
    from .mesh.finish.options import MeshFinishOptions
    return MeshFinishOptions


def _mesh_routes(app, jobs, runtime):
    from .mesh.http import install_mesh_routes
    from .mesh.service import mesh_planner

    install_mesh_routes(app, jobs, mesh_planner(runtime))


#: Imports are inside the factories: building one medium's controller does not read another
#: medium's module, and only the route mount walks every entry.
MEDIUMS: dict[str, Medium] = {
    "image": Medium(controller=_image_controller, routes=_image_routes),
    "video": Medium(controller=_video_controller, routes=_video_routes),
    "mesh": Medium(controller=_mesh_controller, routes=_mesh_routes, figures=_mesh_figures,
                   tail=_mesh_tail),
}

#: The route each medium's synchronous work arrives on, for a refusal that names the one
#: to post to instead.
ROUTES: dict[str, str] = {"image": "/text2image", "video": "/video", "mesh": "/mesh"}

#: What a refusal blames when nothing is loaded yet, so the queue refuses a submit rather
#: than the router.
DEFAULT_MEDIUM = "image"


def controller_for(model, pixel_upscalers):
    """The controller of a loaded model's medium."""
    return _entry(model.MEDIUM).controller(model, pixel_upscalers)


def install_routes(app, jobs, runtime) -> None:
    """Every medium's routes, whatever is loaded.

    The resident model answers a request or refuses it by name (:func:`require`), so a
    model swap needs no remount — and a client posting ``/video`` to an image server gets
    a refusal naming the model rather than a 404 that tells it nothing.
    """
    for entry in MEDIUMS.values():
        entry.routes(app, jobs, runtime)


def require(medium: str, runtime) -> None:
    """Refuse the work the resident model does not make, naming the route that does."""
    loaded = runtime.medium
    if loaded != medium:
        raise MediumMismatch(runtime.model_name, medium, ROUTES[loaded or DEFAULT_MEDIUM])


def model_figures(medium: str, model) -> dict:
    """What a pane scales its own shortcuts by; empty where no model resizes its numbers."""
    figures = _entry(medium).figures
    return figures(model) if figures else {}


def tail_options(medium: str) -> type:
    """The options class describing what a medium runs after the medium's own work."""
    from .postprocess.options import PostprocessOptions

    tail = _entry(medium).tail
    return tail() if tail else PostprocessOptions


def _entry(medium: str) -> Medium:
    try:
        return MEDIUMS[medium]
    except KeyError:
        raise ValueError(f"no medium {medium!r} is registered "
                         f"(known: {', '.join(sorted(MEDIUMS))})") from None


__all__ = ["DEFAULT_MEDIUM", "MEDIUMS", "Medium", "ROUTES", "controller_for",
           "install_routes", "model_figures", "require", "tail_options"]

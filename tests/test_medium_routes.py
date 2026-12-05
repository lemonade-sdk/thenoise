"""Every medium's routes are mounted whatever is loaded; the model answers or refuses.

The stub model refuses with a `ValueError` of its own once a request reaches it, so a test
can tell 409 "the resident model makes something else" from any other answer.
"""
from __future__ import annotations

import base64
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from thenoise.api import create_app
from thenoise.jobs import JobQueue

FOX = {"prompt": "a fox"}


def _picture() -> str:
    """A base64 PNG: an edit asks for a picture, and the medium guard runs after its decode."""
    canvas = BytesIO()
    Image.new("RGB", (8, 8), "red").save(canvas, "PNG")
    return base64.b64encode(canvas.getvalue()).decode()


ROUTES = {"image": ["/text2image", "/jobs/text2image", "/edit", "/jobs/edit"],
          "video": ["/video", "/jobs/video"],
          "mesh": ["/mesh", "/jobs/mesh"]}
#: A body each route accepts, so an answer is about the medium and not about validation.
BODIES = {route: {**FOX, "image": _picture()} if "edit" in route else
          (FOX if "text2image" in route or "video" in route else {})
          for medium in ROUTES for route in ROUTES[medium]}


class _Stub:
    """A runtime whose resident model makes one medium and reaches the stub otherwise."""

    def __init__(self, medium: str, name: str = "Stub-Model"):
        self.medium = medium
        self.model_name = name
        self.pipeline = self          # controller and pipeline are the same object here

    def run(self, action):
        return action(self)

    def resolve(self, spec, **over):
        raise ValueError("reached the model")

    def generate(self, request):
        raise ValueError("reached the model")

    def edit(self, request):
        raise ValueError("reached the model")

    def render(self, spec, token, progress, output):
        raise ValueError("reached the model")


@pytest.fixture
def client(tmp_path):
    def build(medium: str):
        return TestClient(create_app(_Stub(medium), jobs=JobQueue(tmp_path)))
    return build


def refusal(answer) -> str:
    """What a refusal says, in the envelope the route speaks."""
    return (answer.json()["error"] if "/jobs/" in answer.url.path else answer.text)


@pytest.mark.parametrize("loaded", ["image", "video", "mesh"])
def test_every_medium_has_routes_whatever_is_loaded(client, loaded):
    """The routes are no longer chosen by the model, so a swap needs no remount."""
    mounted = set(client(loaded).app.openapi()["paths"])
    for medium, routes in ROUTES.items():
        for route in routes:
            assert route in mounted, f"{route} missing from a {loaded} server"


@pytest.mark.parametrize("asked", ["image", "video", "mesh"])
@pytest.mark.parametrize("loaded", ["image", "video", "mesh"])
def test_a_medium_the_resident_model_does_not_make_is_refused_by_name(client, asked,
                                                                      loaded):
    if asked == loaded:
        pytest.skip("the resident model makes this one")
    for route in ROUTES[asked]:
        answer = client(loaded).post(route, json=BODIES[route])
        assert answer.status_code == 409, f"{route}: {answer.status_code}"
        reason = refusal(answer)
        assert "does not serve" in reason and asked in reason
        # A refusal is only useful if it names the route this server does answer.
        assert ROUTES[loaded][0] in reason


@pytest.mark.parametrize("loaded", ["image", "video", "mesh"])
def test_a_request_the_resident_model_can_make_is_not_refused_for_its_medium(
        client, loaded):
    for route in ROUTES[loaded]:
        answer = client(loaded).post(route, json=BODIES[route])
        assert answer.status_code == 400, f"{route}: {answer.status_code}"
        assert "reached the model" in refusal(answer)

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
from thenoise.store.recipes import load_recipes

from conftest import recipe_file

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

    def __init__(self, medium: str, recipe=None, name: str = "Stub-Model"):
        self.medium = medium
        self.model_name = name
        self.recipe = recipe
        self.pipeline = self          # controller and pipeline are the same object here

    def identity(self):
        return self.recipe, self.model_name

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
    def build(medium: str, recipe=None):
        return TestClient(create_app(_Stub(medium, recipe), jobs=JobQueue(tmp_path)))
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


@pytest.mark.parametrize("route", ["/video", "/jobs/video"])
@pytest.mark.parametrize("spelling", ["user.Test", "Test", "Test-File"])
def test_the_resident_model_answers_to_its_recipe_however_it_is_written(
        tmp_path, client, route, spelling):
    """The name a listing shows, the name a file writes, and the file's own name."""
    recipe_file(tmp_path, "user.Test", stem="Test-File")
    recipe = load_recipes([str(tmp_path)]).get("Test")
    answer = client("video", recipe).post(route, json={**BODIES[route],
                                                       "model": spelling})
    assert answer.status_code == 400            # the stub, not a refusal of the name
    assert "reached the model" in refusal(answer)


@pytest.mark.parametrize("route", ["/video", "/jobs/video"])
def test_a_model_that_is_not_the_one_loaded_is_refused_by_name(client, route):
    answer = client("video").post(route, json={**BODIES[route], "model": "Other"})
    assert answer.status_code == 400 and "is not loaded" in refusal(answer)


def test_a_load_named_by_paths_answers_to_its_engine_only(client):
    """No recipe, so no second name: the engine name is all a caller has."""
    ok = client("video").post("/video", json={**BODIES["/video"], "model": "Stub-Model"})
    assert ok.status_code == 400 and "reached the model" in ok.text
    named = client("video").post("/video", json={**BODIES["/video"], "model": "Test"})
    assert named.status_code == 400 and "is not loaded" in named.text

"""The model API over HTTP: the index, and the two queued swaps.

No adapter is built and no byte moves: the catalog answers with a weight-free class and the
registry is the test hub, so what is under test is the wire — which request is accepted, what
the job says about itself, and what ``/health`` reports afterwards.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import thenoise.models as model_catalog
from conftest import FakeHub, hub_file, recipe_file
from thenoise.api import create_app
from thenoise.jobs import JobPlan, JobQueue
from thenoise.runtime import Runtime, Settings
from thenoise.store import hub as hub_module
from thenoise.store import manager as manager_module
from thenoise.store.hub import GB
from thenoise.store.hub import fetch as hub_fetch

DIT = "dit/main.safetensors"
VAE = "vae/vae.safetensors"
PROJ = "proj/projection.safetensors"
SIZES = {DIT: 3 * GB, VAE: GB // 2}


def settled(queue: JobQueue, job: str, timeout: float = 10) -> dict:
    """Poll one job to a terminal state; its worker is a thread of the queue's own."""
    limit = time.monotonic() + timeout
    while time.monotonic() < limit:
        record = queue.status(job)
        if record and record["status"] in ("completed", "failed", "canceled"):
            return record
        time.sleep(0.005)
    raise AssertionError(f"job {job} never settled: {queue.status(job)}")


@pytest.fixture
def world(tmp_path, monkeypatch, no_shipped_recipes, fake_model_cls):
    """Two recipes, a store holding one of them complete, weight-free engines behind it.

    Which engine a DiT is stays the catalog's answer, read off the repository the file
    came from — so a swap is a different engine because the recipe named a different file.
    """
    recipes, store = tmp_path / "recipes", tmp_path / "store"
    loras, upscalers, controlmaps = (tmp_path / n for n in
                                     ("loras", "upscalers", "controlmaps"))
    for one in (loras, upscalers, controlmaps):
        one.mkdir()
    (loras / "style.safetensors").write_bytes(b"x")
    built: list = []
    one = fake_model_cls(name="one", constructed=built, REQUIRED_COMPONENTS=("vae",))
    two = fake_model_cls(name="two", MEDIUM="video", constructed=built,
                         REQUIRED_COMPONENTS=("vae",))

    def resolve(dit_path):
        # What the catalog is handed is the file in the store, where a repository is a
        # folder named `models--org--two`.
        return SimpleNamespace(model_cls=two if "org--two" in str(dit_path) else one)

    monkeypatch.setattr(model_catalog, "resolve", resolve)
    hub = FakeHub(SIZES, missing=[DIT, VAE])
    monkeypatch.setattr(hub_module, "hf_hub_download", hub)

    recipe_file(recipes, "user.One", checkpoints={"main": f"org/one:{DIT}",
                                                  "vae": f"org/one:{VAE}"},
                labels=["custom", "image"],
                recipe_options={"steps": 8, "cfg_scale": 1.0})
    recipe_file(recipes, "user.Two", checkpoints={"main": f"org/two:{DIT}",
                                                  "vae": f"org/two:{VAE}"},
                labels=["custom", "video"],
                recipe_options={"steps": 20, "video_frames": 81})
    for path in (DIT, VAE):
        hub_file(store, "org/one", path)

    runtime = Runtime(Settings(device="cpu", offload_device="cpu",
                               recipe_dir=(str(recipes),), store_dir=str(store),
                               lora_dir=str(loras), upscaler_dir=str(upscalers),
                               controlmap_dir=str(controlmaps)))
    queue = JobQueue(tmp_path / "jobs")
    client = TestClient(create_app(runtime, jobs=queue))
    try:
        yield SimpleNamespace(runtime=runtime, client=client, queue=queue, hub=hub,
                              built=built, recipes=recipes, store=store,
                              loras=loras, upscalers=upscalers,
                              controlmaps=controlmaps)
    finally:
        queue.close()


def config_of(world, index: int = -1) -> dict:
    """The ``ModelConfig`` the ``index``th engine of this test was built with."""
    return world.built[index]["config"]


def health(world) -> dict:
    return world.client.get("/health").json()


def loaded(world, name: str, **body) -> dict:
    """Load one recipe over the API and wait for the job to settle."""
    answer = world.client.post("/models/load", json={"name": name, **body})
    assert answer.status_code == 202, answer.text
    return settled(world.queue, answer.json()["id"])


# ------------------------------------------------------------------- the index


def test_the_index_lists_every_recipe_and_where_its_files_are(world):
    body = world.client.get("/models").json()
    assert body["loaded"] is None
    assert "store" not in body, "where the checkpoints live is nobody's business but the host's"
    listed = {one["name"]: one for one in body["models"]}
    assert set(listed) == {"One", "Two"}
    assert listed["One"]["downloaded"] is True
    assert listed["One"]["components"]["vae"]["present"] is True
    assert listed["Two"]["downloaded"] is False
    assert listed["Two"]["components"]["main"]["repo"] == "org/two"
    assert listed["Two"]["medium"] == "video"        # a hint, read off the labels
    assert listed["One"]["size_gb"] == 1.25
    assert listed["One"]["defaults"] == {"steps": 8, "guidance_scale": 1.0}, \
        "one vocabulary for `defaults` on this server, and it is the request's"
    assert world.hub.asked(DIT) == [], "listing a recipe asks the registry nothing"


def test_one_recipe_by_any_of_its_names(world):
    assert world.client.get("/models/user.One").json()["medium"] == "image"
    assert world.client.get("/models/one").json()["full_name"] == "user.One"


def test_a_name_that_is_not_a_recipe_answers_with_the_names_that_are(world):
    refused = world.client.get("/models/Onee")
    assert refused.status_code == 400
    assert "One" in refused.json()["error"]
    assert str(world.recipes) not in refused.json()["error"]


def test_the_model_api_rides_the_queue(tmp_path):
    """Without a queue there is nothing to answer 202 with, so the routes are not there."""
    runtime = Runtime(Settings(recipe_dir=(), store_dir=str(tmp_path)))
    assert TestClient(create_app(runtime)).get("/models").status_code == 404


# ------------------------------------------------------------------------ load


def test_a_load_by_name_makes_it_resident(world):
    accepted = world.client.post("/models/load", json={"name": "One"})
    assert accepted.status_code == 202
    assert accepted.json() == {**accepted.json(), "kind": "model", "status": "queued"}
    assert list(accepted.json()) == ["id", "kind", "status", "model", "created_at"]

    record = settled(world.queue, accepted.json()["id"])
    assert record["status"] == "completed", record["error"]
    assert record["resolved"] == {"action": "load", "name": "user.One", "download": True}

    answer = health(world)
    assert answer["engine"] == "one" and answer["medium"] == "image"
    assert answer["recipe"] == "user.One" and answer["models"] == ["one"]
    assert answer["model_state"] == "ready"
    assert answer["defaults"] == {"steps": 8, "guidance_scale": 1.0}


def test_a_swap_replaces_the_resident_model_and_everything_read_off_it(world):
    assert loaded(world, "One")["status"] == "completed"
    assert loaded(world, "Two")["status"] == "completed"
    answer = health(world)
    assert answer["engine"] == "two"
    assert answer["medium"] == "video", "the medium is read off the model, not the listing"
    assert answer["recipe"] == "user.Two"
    assert answer["defaults"] == {"steps": 20, "frames": 81}
    assert len(world.built) == 2
    assert world.client.get("/models").json()["loaded"] == "user.Two"
    by_name = {one["name"]: one for one in world.client.get("/models").json()["models"]}
    assert by_name["Two"]["loaded"] is True and by_name["One"]["loaded"] is False


def test_the_checkpoint_directories_outlive_the_model_used_with_them(world):
    """A load through this API names no path at all — that is what makes it safe — so the
    server's ``--lora-dir`` is the only place one can come from. The model-free pools are
    the server's too, and a swap has no business rebuilding them."""
    assert loaded(world, "One")["status"] == "completed"
    assert config_of(world).lora_dir == str(world.loras)
    pools = (id(world.runtime.pixel_upscalers), id(world.runtime.controlmaps))

    assert loaded(world, "Two")["status"] == "completed"
    assert config_of(world).lora_dir == str(world.loras)
    assert (id(world.runtime.pixel_upscalers), id(world.runtime.controlmaps)) == pools
    assert world.runtime.pixel_upscalers.upscaler_dir == str(world.upscalers)
    assert world.runtime.controlmaps.controlmap_dir == str(world.controlmaps)


def test_a_load_the_store_cannot_serve_without_a_download_is_refused_with_the_list(world):
    answer = world.client.post("/models/load", json={"name": "Two", "download": False})
    assert answer.status_code == 409
    reason = answer.json()["error"]
    assert "org/two" in reason and VAE in reason, "which repository, which file"
    assert str(world.store) not in reason, "where the checkpoints live is the host's own"
    assert health(world)["model_state"] == "empty"
    assert world.hub.asked(VAE) == [], "a refusal asks the registry nothing"


def test_a_load_fetches_what_the_store_lacks(world):
    assert loaded(world, "Two")["status"] == "completed"
    assert world.hub.asked(DIT) == ["dry", "fetch"]
    assert health(world)["engine"] == "two"
    assert world.client.get("/models").json()  # presence, after the fetch


def test_a_download_reports_bytes_as_the_job_runs(world, monkeypatch):
    """While a swap fetches, its progress is bytes over the whole download, not per file."""
    real = hub_fetch
    seen = []

    def watching(components, root, **kwargs):
        sink = kwargs.pop("on_progress")

        def tick(done, total, component):
            sink(done, total, component)
            # Read as the queue's caller would, from the thread that is fetching.
            seen.append(world.queue.listing()[-1]["progress"])

        kwargs["on_progress"] = tick
        return real(components, root, **kwargs)

    monkeypatch.setattr(manager_module, "fetch", watching)
    record = loaded(world, "Two")
    assert record["status"] == "completed", record["error"]

    states = [one for one in seen if one["stage"] == "downloading"]
    assert states, seen
    assert all(0 <= one["step"] <= one["of"] for one in states)
    assert any(one["step"] > 0 for one in states)
    assert {one["of"] for one in states} == {SIZES[DIT] + SIZES[VAE]}
    assert [one["step"] for one in states] == sorted(one["step"] for one in states), \
        "one clock, and it does not run backwards"


def test_health_says_what_a_swap_is_doing(world, monkeypatch):
    """``phase`` wins over ``ready``: a caller watching a swap sees the download.

    The fetch is held open rather than raced: sampling ``/health`` while the worker is
    parked in it is a deterministic read of the phase, where a loop racing a stub
    download finishes on whatever the scheduler gave up first.
    """
    hold, go = threading.Event(), threading.Event()
    real = hub_fetch

    def gated(components, root, **kwargs):
        hold.set()
        assert go.wait(10), "the swap was never let go"
        return real(components, root, **kwargs)

    monkeypatch.setattr(manager_module, "fetch", gated)
    job = world.client.post("/models/load", json={"name": "Two"}).json()["id"]
    assert hold.wait(10), "the swap never reached its download"
    assert health(world)["model_state"] == "downloading"
    go.set()
    assert settled(world.queue, job)["status"] == "completed"
    assert health(world)["model_state"] == "ready"


def test_a_model_job_has_no_content_to_fetch(world):
    job = loaded(world, "One")["id"]
    answer = world.client.get(f"/jobs/{job}/content")
    assert answer.status_code == 409
    assert "no content" in answer.json()["error"]
    assert "mime_type" not in world.queue.status(job)
    assert job in {one["id"] for one in world.client.get("/jobs").json()["jobs"]}


def test_a_recipe_the_engine_refuses_leaves_the_resident_model_alone(world):
    """The refusals of a load run before the resident model is put down, so a bad swap is
    a failed job and not an empty server."""
    recipe_file(world.recipes, "user.Bad",
                checkpoints={"main": f"org/bad:{DIT}", "vae": f"org/bad:{VAE}",
                             "text_projection": f"org/bad:{PROJ}"},
                labels=["custom", "image"])
    for path in (DIT, VAE, PROJ):
        hub_file(world.store, "org/bad", path)

    assert loaded(world, "One")["status"] == "completed"
    record = loaded(world, "Bad")
    assert record["status"] == "failed"
    assert "no use for" in record["error"]
    answer = health(world)
    assert answer["engine"] == "one" and answer["recipe"] == "user.One"
    assert answer["model_state"] == "ready"


def test_a_name_cannot_reach_the_filesystem(world):
    """A name is looked up in the recipe index and nowhere else (decision 2)."""
    for name in ("/etc/passwd", "../../secret", "org/repo:dit/main.safetensors", ""):
        answer = world.client.post("/models/load", json={"name": name})
        assert answer.status_code == 400, name
        assert "no recipe" in answer.json()["error"], name
        assert str(world.recipes) not in answer.json()["error"]


def test_a_swap_waits_for_the_work_in_flight(world):
    entered, release = threading.Event(), threading.Event()
    ran = []

    def blocking(payload, token, progress, path):
        ran.append("work")
        entered.set()
        release.wait(10)

    world.queue.submit(JobPlan(kind="clip", model="stub", payload=None, public={},
                               render=blocking))
    assert entered.wait(2)
    accepted = world.client.post("/models/load", json={"name": "One"})
    assert accepted.status_code == 202
    assert ran == ["work"] and world.built == [], "nothing loads beside a running request"
    release.set()
    assert settled(world.queue, accepted.json()["id"])["status"] == "completed"
    assert health(world)["engine"] == "one"


# ---------------------------------------------------------------------- unload


def test_unload_empties_the_server(world):
    assert loaded(world, "One")["status"] == "completed"
    accepted = world.client.post("/models/unload")
    assert accepted.status_code == 202
    record = settled(world.queue, accepted.json()["id"])
    assert record["kind"] == "model"
    assert record["resolved"] == {"action": "unload", "name": "user.One"}

    answer = health(world)
    assert answer["models"] == [] and answer["medium"] is None
    assert answer["engine"] is None and answer["recipe"] is None
    assert answer["defaults"] == {} and answer["model_state"] == "empty"
    assert world.client.get("/models").json()["loaded"] is None
    assert world.client.post("/text2image", json={"prompt": "fox"}).status_code == 503


def test_unloading_nothing_is_refused_as_having_nothing_loaded(world):
    answer = world.client.post("/models/unload")
    assert answer.status_code == 503
    assert "no model loaded" in answer.json()["error"]

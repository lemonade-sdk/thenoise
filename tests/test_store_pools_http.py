"""The pools over HTTP: what a listing says can be fetched, and the queued fetch itself.

The registry is the test hub and no adapter is built, so this is the wire: which request is
accepted, and which refusal is an answer rather than a job record.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from conftest import FakeHub, pool_manifest
from thenoise.api import create_app
from thenoise.jobs import JobQueue
from thenoise.runtime import Runtime, Settings
from thenoise.store import hub as hub_module
from thenoise.store.manager import clock

NETS = [
    {"id": "2x", "default": True, "note": "The x2 for general images.",
     "checkpoints": [{"repo": "org/nets", "files": ["esrgan/2x.safetensors"],
                      "size": 0.06}]},
    {"id": "4x", "note": "The x4, for a face worth the wait.",
     "checkpoints": [{"repo": "org/nets", "files": ["esrgan/4x.safetensors"],
                      "size": 0.06}]},
]

SIZES = {"config.json": 800, "model.safetensors": 2, "esrgan/2x.safetensors": 600,
         "esrgan/4x.safetensors": 700}


@pytest.fixture
def world(tmp_path, monkeypatch, shipped_pools):
    """Two manifests, two empty pool directories, a queue, and nothing loaded."""
    pool_manifest(shipped_pools)
    pool_manifest(shipped_pools, name="upscalers", note="Pixel upscaler nets.", entries=NETS)
    store, controlmaps, upscalers = (tmp_path / n for n in
                                     ("store", "controlmaps", "upscalers"))
    for one in (controlmaps, upscalers):
        one.mkdir()
    hub = FakeHub(SIZES, missing=sorted(SIZES))
    monkeypatch.setattr(hub_module, "hf_hub_download", hub)
    runtime = Runtime(Settings(device="cpu", offload_device="cpu", store_dir=str(store),
                               controlmap_dir=str(controlmaps),
                               upscaler_dir=str(upscalers)))
    queue = JobQueue(tmp_path / "jobs")
    client = TestClient(create_app(runtime, jobs=queue))
    try:
        yield SimpleNamespace(client=client, queue=queue, hub=hub, store=store,
                              controlmaps=controlmaps, upscalers=upscalers)
    finally:
        queue.close()


def settled(queue: JobQueue, job: str, timeout: float = 10) -> dict:
    """Poll one job to a terminal state."""
    import time
    limit = time.monotonic() + timeout
    while time.monotonic() < limit:
        record = queue.status(job)
        if record and record["status"] in ("completed", "failed", "canceled"):
            return record
        time.sleep(0.005)
    raise AssertionError(f"job {job} never settled: {queue.status(job)}")


def fill(world, route: str, **body) -> dict:
    """Fill a pool and wait for the job."""
    answer = world.client.post(route, json=body)
    assert answer.status_code == 202, answer.text
    return settled(world.queue, answer.json()["id"])


def transfers(hub) -> list[str]:
    """Files a transfer was asked for, pricing left out."""
    return [one[1] for one in hub.calls if not one[2].get("dry_run")]


# ---------------------------------------------------------------------- the listing

def test_a_pool_listing_offers_the_manifest_without_limiting_the_pool(world):
    """What may be applied includes whatever a user dropped in; what may be fetched is the
    manifest's and nothing else."""
    (world.upscalers / "esrgan").mkdir()
    (world.upscalers / "esrgan" / "4x.safetensors").write_bytes(b"x" * 700)
    (world.upscalers / "civitai-net.safetensors").write_bytes(b"x" * 1234)

    body = world.client.get("/upscalers").json()
    assert body["upscalers"] == ["civitai-net", "esrgan/4x"]
    assert [(one["id"], one["name"], one["default"], one["present"])
            for one in body["fetchable"]] == [
        ("2x", "esrgan/2x", True, False), ("4x", "esrgan/4x", False, True)]
    assert body["fetchable"][0]["note"] == "The x2 for general images."
    assert body["writable"] is True
    assert "civitai-net" not in [one["id"] for one in body["fetchable"]]


def test_a_controlmap_gap_is_said_beside_the_entries_that_close_it(world):
    """An entry of two checkpoints has no one name to offer, so it says `""`."""
    body = world.client.get("/controlmaps").json()
    assert set(body["missing"]) == {"depth", "pose"}
    assert [(one["id"], one["name"], one["present"]) for one in body["fetchable"]] == [
        ("small", "depth_small", False), ("pose", "", False),
        ("pose-r50", "", False)]


def test_a_listing_still_answers_where_no_manifest_ships(world, monkeypatch):
    """A wheel install ships no manifest: the listing still has the user's nets."""
    monkeypatch.setattr("thenoise.store.pools.pools_dir", lambda *a, **kw: None)
    quiet = TestClient(create_app(Runtime(Settings(device="cpu", store_dir=str(world.store),
                                                   upscaler_dir=str(world.upscalers)))))
    assert quiet.get("/upscalers").json()["fetchable"] == []


# ------------------------------------------------------------------------- the fetch

def test_a_fill_answers_202_and_writes_the_default_entries(world):
    """Nothing asked for is the manifest's defaults."""
    job = fill(world, "/controlmaps/download")

    assert job["status"] == "completed", job
    assert job["kind"] == "pool" and job["model"] == "controlmaps"
    assert job["resolved"] == {"action": "download", "pool": "controlmaps",
                               "variant": "default", "entries": ["small"],
                               "size_gb": 0.09}
    assert sorted(transfers(world.hub)) == ["config.json", "model.safetensors"]
    assert (world.controlmaps / "depth_small" / "model.safetensors").is_file()


def test_a_pool_that_is_already_full_moves_no_bytes(world):
    """Presence is read when the job runs, not when it was accepted."""
    first = fill(world, "/upscalers/download", variant="all")
    asked = len(world.hub.calls)
    assert first["status"] == "completed", first

    again = fill(world, "/upscalers/download", variant="all")

    assert again["status"] == "completed", again
    assert transfers(world.hub) == transfers(world.hub)[:2], "only the two nets were fetched"
    assert len(world.hub.calls) == asked, "a full pool asks the registry nothing"


def test_a_variant_names_one_entry_of_the_pool(world):
    assert fill(world, "/upscalers/download", variant="4x")["status"] == "completed"
    assert transfers(world.hub) == ["esrgan/4x.safetensors"]


def test_all_names_every_entry_of_the_pool(world):
    assert fill(world, "/upscalers/download", variant="ALL")["status"] == "completed"
    assert transfers(world.hub) == ["esrgan/2x.safetensors", "esrgan/4x.safetensors"]


def test_an_unknown_variant_is_the_requests_fault_and_names_the_ones_that_are(world):
    refused = world.client.post("/upscalers/download", json={"variant": "8x"})

    assert refused.status_code == 400
    assert "2x, 4x" in refused.json()["error"]
    assert world.client.get("/jobs").json()["jobs"] == []


def test_a_directory_that_cannot_be_written_is_refused_before_the_queue_sees_it(world):
    """A read-only pool is a supported way to run: it serves and lists, and refuses only
    the write. The refusal is the answer to the request, not a job that failed."""
    world.upscalers.chmod(0o500)
    try:
        refused = world.client.post("/upscalers/download", json={"variant": "all"})
        # Said before the click as well, so a pane can grey the button out instead of
        # letting someone press it to find out.
        listed = world.client.get("/upscalers").json()
    finally:
        world.upscalers.chmod(0o700)

    assert refused.status_code == 409
    assert "cannot be written" in refused.json()["error"]
    assert world.client.get("/jobs").json()["jobs"] == []
    assert not transfers(world.hub)
    assert listed["writable"] is False


def test_filling_a_pool_needs_no_model_and_leaves_the_resident_one_alone(world):
    assert fill(world, "/upscalers/download")["status"] == "completed"

    health = world.client.get("/health").json()
    assert health["model_state"] == "empty", "a pool fetch is not a model doing anything"
    assert health["recipe"] is None


def test_a_fetched_checkpoint_is_offered_without_a_restart(world):
    """A fill is worth nothing if the running server cannot see it. The test hub writes
    bytes where a ``config.json`` would hold JSON, so the kind is claimed only once that
    file says what it is — the half-written-directory case, which leaves the rest listed.
    """
    assert "depth" not in world.client.get("/controlmaps").json()["controlmaps"]
    assert fill(world, "/controlmaps/download")["status"] == "completed"

    body = world.client.get("/controlmaps").json()
    assert [(one["id"], one["present"]) for one in body["fetchable"]][0] == ("small", True)
    assert "depth" not in body["controlmaps"], "a config.json nobody can read names no kind"

    config = world.controlmaps / "depth_small" / "config.json"
    config.write_text('{"model_type": "depth_anything"}')

    body = world.client.get("/controlmaps").json()
    assert body["controlmaps"]["depth"] == ["depth_small"]
    assert "depth" not in body["missing"]


def test_the_wire_offers_no_way_to_fetch_one_lora_from_a_repository(world):
    """A LoRA is named by repository, and this server cannot tell who is asking."""
    for route in ("/loras/download", "/lora/download"):
        assert world.client.post(route, json={}).status_code == 404


def test_no_queue_means_no_fill_routes(tmp_path):
    """No queue, no 202, so no routes."""
    runtime = Runtime(Settings(store_dir=str(tmp_path)))
    assert TestClient(create_app(runtime)).post("/upscalers/download",
                                                json={}).status_code == 404


# --------------------------------------------------------------------------- the clock

def test_one_clock_counts_the_files_a_download_has_left(world):
    """A control map is several files under one entry: the clock advances, it does not
    restart."""
    seen = []
    tick = clock(lambda stage, step, of: seen.append((stage, step, of)), 100)

    tick(50, 50, hub_module.Component("small", "config.json", "org/depth-small"))
    tick(25, 50, hub_module.Component("small", "model.safetensors", "org/depth-small"))

    assert [one[1] for one in seen] == [50, 75], "one entry, two files, one clock"
    assert all(one[2] == 100 for one in seen), "the denominator is what the plan said"
    assert all(one[0] == "downloading" for one in seen)


def test_a_pool_directory_named_by_a_flag_is_the_one_that_gets_filled(tmp_path,
                                                                      monkeypatch,
                                                                      shipped_pools):
    """`--upscaler-dir` decides where the engine looks, so it decides where the bytes go."""
    pool_manifest(shipped_pools, name="upscalers", note="Nets.", entries=NETS)
    mounted = tmp_path / "volume"
    monkeypatch.setattr(hub_module, "hf_hub_download", FakeHub(SIZES, missing=sorted(SIZES)))
    runtime = Runtime(Settings(device="cpu", store_dir=str(tmp_path / "store"),
                               upscaler_dir=str(mounted)))
    queue = JobQueue(tmp_path / "jobs")
    client = TestClient(create_app(runtime, jobs=queue))
    try:
        assert settled(queue, client.post("/upscalers/download",
                                          json={}).json()["id"])["status"] == "completed"
    finally:
        queue.close()

    assert Path(mounted, "esrgan", "2x.safetensors").is_file()

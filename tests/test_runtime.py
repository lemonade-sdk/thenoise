"""Runtime tests using fake catalog entries (no adapters, no real weights)."""
from __future__ import annotations

import threading

import pytest
import torch
from safetensors.torch import save_file

import thenoise.models as model_catalog
from thenoise.utils.optimizations import DEFAULT_OPTIMIZATIONS
from conftest import StubVideo, resolves_to
from thenoise.errors import ModelReloadNeeded
from thenoise.inference import inference_lock
from thenoise.runtime import ModelPaths, NotLoadedError, Runtime, Settings


@pytest.fixture
def catalog(monkeypatch, fake_model_cls):
    """Replace the model catalog with a single fake entry and record construction."""

    def install(**attrs):
        constructed: list = []
        cls = fake_model_cls(constructed=constructed, **attrs)
        monkeypatch.setattr(model_catalog, "MODEL_CATALOG", [cls])
        monkeypatch.setattr(model_catalog, "resolve", resolves_to(cls))
        return constructed

    return install


def test_empty_runtime(catalog):
    catalog()
    runtime = Runtime(Settings())
    assert runtime.available() == []
    assert runtime.model_capabilities() == {}
    with pytest.raises(NotLoadedError):
        _ = runtime.model
    with pytest.raises(NotLoadedError):
        _ = runtime.model_name
    assert runtime.pipeline is None


def test_a_model_refuses_a_component_it_was_not_given(catalog):
    """The missing checkpoint is named by its flag before anything is built."""
    catalog(name="embedder")
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    with pytest.raises(ValueError, match="embedder needs --vae and --text-encoder"):
        runtime.load(ModelPaths("dit"))


def test_a_model_that_needs_no_further_component_loads_on_the_dit(catalog):
    catalog(name="embedder", REQUIRED_COMPONENTS=())
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit"))
    assert runtime.model_name == "embedder"


def test_video_weights_are_ready_when_runtime_load_returns(catalog, monkeypatch):
    import thenoise.models as model_catalog

    events = []

    class FakeVideo(StubVideo):
        name = "video-test"

        @staticmethod
        def detect(_checkpoint):
            return True

        def __init__(self, *, config):
            super().__init__(config=config)
            events.append("loaded")

    catalog()
    monkeypatch.setattr(model_catalog, "resolve", resolves_to(FakeVideo))
    rt = Runtime(Settings(device="cpu", offload_device="cpu"))
    rt.load(ModelPaths("dit", "vae", "te"))
    assert events == ["loaded"]
    assert rt.model_name == "video-test"
    rt.reload()
    assert events == ["loaded", "loaded"]

    class FailingVideo(FakeVideo):
        def __init__(self, *, config):
            raise RuntimeError("corrupt video checkpoint")

    monkeypatch.setattr(model_catalog, "resolve", resolves_to(FailingVideo))
    with pytest.raises(RuntimeError, match="corrupt video checkpoint"):
        rt.load(ModelPaths("dit", "vae", "te"))
    assert rt.available() == []  # never publish an incompletely loaded adapter


def test_a_component_file_the_model_has_no_role_for_is_refused(catalog):
    catalog()
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    with pytest.raises(ValueError, match="no use for --audio-vae"):
        runtime.load(ModelPaths("dit", "vae", "te", extra_paths={"audio_vae": "audio"}))
    assert runtime.available() == []


def test_component_files_reach_the_adapter_by_role(catalog, tmp_path):
    constructed = catalog(COMPONENT_ROLES=("audio_vae", "upscaler"))
    audio, upscaler = tmp_path / "audio.safetensors", tmp_path / "upscaler.safetensors"
    for file in (audio, upscaler):
        save_file({"weight": torch.ones(1)}, str(file))
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", "vae", "te",
                            extra_paths={"audio_vae": str(audio), "upscaler": str(upscaler)}))
    assert constructed[0]["config"].extra_paths == {
        "audio_vae": str(audio), "upscaler": str(upscaler)}


def test_a_required_component_is_looked_for_wherever_its_role_lives(catalog, tmp_path):
    """A required role held in ``extra_paths`` was reported missing however many times it
    was given, so a model whose codec ships apart from its file could never load."""
    codec = tmp_path / "shape_vae.safetensors"
    save_file({"weight": torch.ones(1)}, str(codec))
    catalog(REQUIRED_COMPONENTS=("dit", "shape_vae"), COMPONENT_ROLES=("shape_vae",))
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", extra_paths={"shape_vae": str(codec)}))

    with pytest.raises(ValueError, match="fake needs --shape-vae"):
        runtime.load(ModelPaths("dit"))


def test_load_resolves_the_model_from_the_dit_and_passes_the_paths_through(catalog):
    constructed = catalog()
    runtime = Runtime(Settings(device="cpu", offload_device="cpu", lora_dir="/loras"))
    runtime.load(ModelPaths("dit", "vae", "te"))

    assert runtime.available() == ["fake"]
    assert runtime.model_name == "fake"
    config = constructed[0]["config"]
    assert (config.dit_path, config.vae_path, config.text_encoder_path) == ("dit", "vae", "te")
    assert (config.device, config.offload_device, config.lora_dir) == ("cpu", "cpu", "/loras")
    assert runtime.pipeline is not None


def test_model_capabilities_are_reported_verbatim(catalog):
    """``/health`` gets the adapter's own capability dict, copied not aliased, plus the
    reference methods it can honour and the pass it can run.
    """
    catalog(CAPABILITIES={"image": {"t2i": True, "i2i": True}},
          REF_METHODS=("index", "vision"))
    runtime = Runtime(Settings())
    runtime.load(ModelPaths("dit", "vae", "te"))
    assert runtime.model_capabilities() == {"image": {"t2i": True, "i2i": True},
                                            "upscale": False,
                                            "ref_methods": ["index", "vision"],
                                            "optimizations_supported":
                                                list(DEFAULT_OPTIMIZATIONS),
                                            "optimizations_default":
                                                list(DEFAULT_OPTIMIZATIONS)}
    runtime.model_capabilities()["upscale"] = True
    assert runtime.model_capabilities()["upscale"] is False


def test_a_video_model_reports_inside_its_own_group(monkeypatch, catalog):
    """A medium's features are nested under the medium, which is what keeps a growing
    video vocabulary off the top level."""
    class FakeVideo(StubVideo):
        name = "video-test"
        CAPABILITIES = {**StubVideo.CAPABILITIES,
                        "video": {"t2v": True, "i2v": False}}

        @staticmethod
        def detect(_checkpoint):
            return True

    catalog()
    monkeypatch.setattr(model_catalog, "resolve", resolves_to(FakeVideo))
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", "vae", "te"))
    caps = runtime.model_capabilities()
    assert caps["video"] == {"t2v": True, "i2v": False}
    assert caps["image"] is None
    assert "t2v" not in caps


def _counting_model(events: list):
    """A catalog entry that records its own construction and collection."""

    class Fake:
        name = "fake"
        MEDIUM = "image"
        REQUIRED_COMPONENTS = ("vae", "text_encoder")
        COMPONENT_ROLES: tuple = ()
        CAPABILITIES: dict = {}
        detect = staticmethod(lambda path: False)
        validate_paths = classmethod(lambda cls, dit_paths: None)
        unload = lambda self: None  # noqa: E731 - a stand-in catalog entry

        def __init__(self, **kwargs):
            events.append("built")

        def __del__(self):
            events.append("released")

    return Fake


def _install(monkeypatch, cls) -> Runtime:
    monkeypatch.setattr(model_catalog, "MODEL_CATALOG", [cls])
    monkeypatch.setattr(model_catalog, "resolve", resolves_to(cls))
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", "vae", "te"))
    return runtime


def test_a_swap_releases_the_replaced_model_before_building_the_next(monkeypatch):
    """The pipeline holds the model, so a swap dropping only the runtime's reference has
    both models resident at once.
    """
    events: list[str] = []
    runtime = _install(monkeypatch, _counting_model(events))
    runtime.load(ModelPaths("dit", "vae", "te"))

    assert events == ["built", "released", "built"]


def test_a_rebuild_after_a_refusal_frees_the_model_it_replaces(monkeypatch):
    """The refused request's own frames hold the model the rebuild must replace."""
    events: list[str] = []
    runtime = _install(monkeypatch, _counting_model(events))

    def action(pipeline):
        if len(events) == 1:
            raise ModelReloadNeeded("the DiT holds a half-applied LoRA")
        return "an image"

    assert runtime.run(action) == "an image"
    assert events == ["built", "released", "built"]


def test_a_request_touches_no_model_outside_the_inference_lock(catalog):
    """``finalize`` runs after the pipeline released the lock and still holds the model:
    a rebuild beside it stacks two models.
    """
    catalog()
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", "vae", "te"))
    attempts: list[int] = []

    worker = threading.Thread(
        target=lambda: runtime.run(lambda _pipeline: attempts.append(1)), daemon=True)
    with inference_lock:
        worker.start()
        worker.join(timeout=0.3)
        assert worker.is_alive(), "the request waits for the device's owner"
        assert attempts == []
    worker.join(timeout=5)
    assert attempts == [1]


def test_a_generation_runs_under_the_lock_the_request_holds(catalog):
    """A non-blocking acquire from the owner answers for reentrancy; a plain lock fails
    here rather than hanging the suite.
    """
    catalog()
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", "vae", "te"))

    def action(_pipeline):
        assert inference_lock.acquire(timeout=0), "the request must hold the lock"
        inference_lock.release()
        return "an image"

    assert runtime.run(action) == "an image"


def test_requests_refused_by_one_instance_rebuild_it_once(catalog):
    """Requests refused in succession rebuild once between them."""
    constructed = catalog()
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", "vae", "te"))
    refused = runtime.model
    outcomes: list = []

    def action(_pipeline):
        if runtime.model is refused:
            raise ModelReloadNeeded("the DiT holds a half-applied LoRA")
        return "an image"

    workers = [threading.Thread(
        target=lambda: outcomes.append(_run(runtime, action)), daemon=True)
        for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=10)

    assert outcomes == ["an image", "an image"], outcomes
    assert len(constructed) == 2, "one rebuild between them"


def test_running_without_a_model_says_so(catalog):
    catalog()
    with pytest.raises(NotLoadedError):
        Runtime(Settings()).run(lambda pipeline: pipeline)


def test_loading_swaps_the_single_resident_model(catalog):
    constructed = catalog()
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", "vae", "te"))
    # Loading a second model unloads the first -- still exactly one resident.
    runtime.load(ModelPaths("dit2", "vae2", "te2"))

    assert runtime.available() == ["fake"]
    assert len(constructed) == 2
    assert constructed[1]["config"].dit_path == "dit2"


def test_a_store_names_the_pools_nobody_pointed_at(tmp_path):
    """An empty pool directory is answered by the store, and the answer must reach the
    managers that read the pool. Those are built once, before any model exists."""
    store = tmp_path / "models"
    settings = Settings(store_dir=str(store))
    assert settings.controlmap_dir == str(store / "thenoise" / "controlmaps")
    assert settings.upscaler_dir == str(store / "thenoise" / "upscalers")
    assert settings.lora_dir == str(store / "thenoise" / "loras")

    runtime = Runtime(Settings(device="cpu", offload_device="cpu", store_dir=str(store)))
    assert runtime.controlmaps.controlmap_dir == settings.controlmap_dir
    assert runtime.pixel_upscalers.upscaler_dir == settings.upscaler_dir


def test_a_pool_somebody_named_is_left_alone(tmp_path):
    """A directory given explicitly is left alone, even one inside the store."""
    settings = Settings(store_dir=str(tmp_path), controlmap_dir=str(tmp_path / "maps"),
                        upscaler_dir="")
    assert settings.controlmap_dir == str(tmp_path / "maps")
    assert settings.upscaler_dir == str(tmp_path / "thenoise" / "upscalers")


def test_upscaler_dir_is_server_config(catalog, tmp_path):
    """``upscaler_dir`` comes from ``Settings`` (server config), not ``ModelPaths``."""
    catalog()
    runtime = Runtime(Settings(upscaler_dir=str(tmp_path)))
    assert runtime.pixel_upscalers.upscaler_dir == str(tmp_path)

    runtime.load(ModelPaths("dit", "vae", "te"))
    # The pipeline shares the runtime's single upscaler pool (no second copy).
    assert runtime.pipeline._pixel_upscalers is runtime.pixel_upscalers


# ------------------------------------------------------------ rebuilding a model
def test_reload_rebuilds_from_the_same_paths(catalog):
    """The repair for a state no request can undo from inside: the checkpoints, again."""
    constructed = catalog()
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", "vae", "te"))

    runtime.reload()
    assert len(constructed) == 2
    assert runtime.model_name == "fake"
    assert runtime.pipeline is not None


def test_reload_without_a_model_says_so(catalog):
    catalog()
    with pytest.raises(NotLoadedError):
        Runtime(Settings()).reload()


def test_run_retries_once_against_the_rebuilt_model(catalog):
    """A model that reports itself unfit is rebuilt, and the retry reaches the new one."""
    constructed = catalog()
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", "vae", "te"))
    handed: list = []

    def action(pipeline):
        handed.append(pipeline)
        if len(handed) == 1:
            raise ModelReloadNeeded("the DiT holds a half-applied LoRA")
        return "an image"

    assert runtime.run(action) == "an image"
    assert len(constructed) == 2
    assert handed[0] is not handed[1], "the retry cannot run on the instance it left"""


def test_run_rebuilds_once_and_no_more(catalog):
    """One rebuild is the budget; a model unfit twice is somebody else's problem."""
    constructed = catalog()
    runtime = Runtime(Settings(device="cpu", offload_device="cpu"))
    runtime.load(ModelPaths("dit", "vae", "te"))

    def action(_pipeline):
        raise ModelReloadNeeded("still unfit")

    with pytest.raises(ModelReloadNeeded):
        runtime.run(action)
    assert len(constructed) == 2


def _run(runtime, action):
    """``action`` through the runtime, or the error it raised, for a worker thread."""
    try:
        return runtime.run(action)
    except Exception as error:           # noqa: BLE001 - reported through the outcome
        return error

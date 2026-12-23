"""Entrypoint wiring tests: arg -> ``Settings``/``ModelPaths``/``Runtime``/controller.
``test_cli.py`` covers parsing; here a faked ``Runtime`` shows what each handler calls.
"""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest
from thenoise.utils.optimizations import DEFAULT_OPTIMIZATIONS
from PIL import Image

from thenoise.__main__ import _QuietReads, _serve, main
from thenoise.cli import build_parser
from thenoise.generate import run_edit, run_generate
from thenoise.controlmap.manager import ControlMapManager
from thenoise.controlmap_cli import run_controlmap
from thenoise.jobs import Uncancellable
from thenoise.runtime import ModelPaths, Settings
from thenoise.store.manager import Store
from thenoise.upscale_cli import run_upscale
from thenoise.utils.paths import ensure_png_extension
from thenoise.mesh.controller import MeshPipelineController
from thenoise.mesh_cli import _summary, run_mesh
from thenoise.video_cli import run_video
from test_mesh_controller import FakeShapeModel


class _FakeImage:
    def __init__(self, factor=None):
        self._pnginfo = {"parameters": "fake"}
        self._upscale_factor = factor
        self.saved_path = None
        self.saved_pnginfo = None

    def save(self, path, pnginfo=None):
        self.saved_path = path
        self.saved_pnginfo = pnginfo


class _FakePipeline:
    def __init__(self):
        self.generate_request = None
        self.edit_request = None
        self.images = []

    def generate(self, request):
        self.generate_request = request
        img = _FakeImage()
        self.images.append(img)
        return img

    def edit(self, request):
        self.edit_request = request
        img = _FakeImage()
        self.images.append(img)
        return img


class _FakeUpscaler:
    def __init__(self):
        self.calls = []

    def upscale(self, image, factor, name):
        self.calls.append((image, factor, name))
        return _FakeImage(factor=factor)


class _FakeControlMap:
    def __init__(self):
        self.calls = []
        self.images = []

    def run(self, image, kind, options, name=""):
        self.calls.append((image, kind, options, name))
        image = _FakeImage()
        self.images.append(image)
        return image


class _FakeVideo:
    """A video controller with fixed model defaults, keeping the render it was handed."""

    DEFAULTS = {"negative_prompt": "", "width": 480, "height": 272, "frames": 33,
                "fps": 16, "steps": 40, "sigmas": None, "guidance_scale": 4.0,
                "flow_shift": 12.0, "sampler": "euler", "output_format": "mp4",
                "optimizations": DEFAULT_OPTIMIZATIONS}

    def __init__(self):
        self.spec = None
        self.rendered = None

    def resolve(self, spec):
        self.spec = spec
        return spec.resolve(self.DEFAULTS)

    def render(self, spec, token, progress, output):
        progress("sampling", 0, 2)
        progress("sampling", 2, 2)
        progress("decoding", 2, 2)
        progress("encoding", 2, 2)
        output.write_bytes(b"mp4")
        self.rendered = {"spec": spec, "token": token, "output": output}


class _FakeShape:
    """The real mesh pipeline over a weight-free shape model, keeping the render it was handed.

    Resolution stays the real one: which numbers a request left to the model is part of
    what these tests are about.
    """

    def __init__(self):
        self.pipeline = MeshPipelineController(FakeShapeModel())
        self.rendered = None

    def resolve(self, spec):
        return self.pipeline.resolve(spec)

    def render(self, spec, token, progress, output):
        progress("sampling", spec.steps, spec.steps)
        output.write_bytes(b"glTF")
        self.rendered = {"spec": spec, "token": token, "output": output}


class _FakeRuntime:
    #: What a loaded model answers for ``Runtime.medium``; the clip tests flip it.
    medium_on_load: str | None = None

    def __init__(self, settings):
        self.settings = settings
        self.device = settings.device
        self.loaded = None
        self.medium = None
        # The real store, built the way the server builds it: which recipe a name answers
        # to, and which of its files are here, stay the code under test.
        self.store = Store(settings.recipe_dir, settings.store_dir)
        self.pipeline = _FakePipeline()
        self.upscaler = _FakeUpscaler()
        # Weight-free and I/O-free, so options/availability stay the real ones.
        self.controlmaps = ControlMapManager(device="cpu")
        self.controlmap = _FakeControlMap()
        self.model_name = "stub"

    def load(self, paths, recipe=None):
        self.loaded = paths
        self.recipe = recipe
        if self.medium_on_load:
            self.medium = self.medium_on_load
            self.pipeline = (_FakeVideo() if self.medium_on_load == "video"
                             else _FakeShape())

    def run(self, action):
        """As the real one, minus the rebuild the tests here are not about."""
        return action(self.pipeline)

    def available(self):
        return True


@pytest.fixture
def fake_runtime(monkeypatch):
    """Install a fake ``Runtime``; the deferred ``from .runtime import ...`` in the
    dispatch functions picks it up, so no real model/pixel-manager is built."""
    runtimes = []

    def make(settings):
        rt = _FakeRuntime(settings)
        runtimes.append(rt)
        return rt

    monkeypatch.setattr("thenoise.runtime.Runtime", make)
    return runtimes


def _parse(argv):
    return build_parser().parse_args(argv)


# ---------------------------------------------------------------- serve


def test_polling_the_queue_and_the_model_is_what_gets_dropped():
    def access_line(method, path, status):
        record = logging.LogRecord(
            "uvicorn.access", logging.INFO, __file__, 1,
            '%s - "%s %s HTTP/%s" %d',
            ("127.0.0.1:52000", method, path, "1.1", status), None)
        return not _QuietReads().filter(record)

    assert access_line("GET", "/jobs/3f9a", 200)
    assert access_line("GET", "/jobs", 200)
    assert access_line("GET", "/jobs/3f9a/content", 200)
    assert not access_line("GET", "/jobs/3f9a", 404)
    assert not access_line("POST", "/jobs/video", 202)
    assert access_line("GET", "/health", 200)
    assert not access_line("GET", "/health", 500)
    assert not access_line("POST", "/models/load", 202)


def test_serve_builds_settings_and_loads_model(monkeypatch, fake_runtime):
    monkeypatch.setattr(
        "thenoise.api.create_app",
        lambda runtime, *, jobs=None: object(),
    )
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: None)
    args = _parse(
        [
            "serve",
            "--dit", "d.safetensors",
            "--dit-low", "low.safetensors",
            "--vae", "v.safetensors",
            "--text-encoder", "t.safetensors",
            "--lora-dir", "loras",
            "--host", "0.0.0.0",
            "--port", "9000",
            "--device", "cuda",
            "--offload-device", "cpu",
            "--upscaler-dir", "ups",
        ]
    )
    _serve(args)
    rt = fake_runtime[0]
    assert rt.settings == Settings(
        device="cuda",
        offload_device="cpu",
        host="0.0.0.0",
        port=9000,
        upscaler_dir="ups",
        lora_dir="loras",   # the server's, so a later load has it too
    )
    assert rt.loaded == ModelPaths(
        dit_path="d.safetensors",
        vae_path="v.safetensors",
        text_encoder_path="t.safetensors",
        dit_low_path="low.safetensors",
    )


def test_serve_without_model_does_not_load(monkeypatch, fake_runtime):
    monkeypatch.setattr(
        "thenoise.api.create_app",
        lambda runtime, *, jobs=None: object(),
    )
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: None)
    _serve(_parse(["serve"]))
    rt = fake_runtime[0]
    assert rt.loaded is None
    assert rt.settings == Settings(device="cuda", upscaler_dir="")


def test_serve_loads_on_dit_alone(monkeypatch, fake_runtime):
    monkeypatch.setattr(
        "thenoise.api.create_app",
        lambda runtime, *, jobs=None: object(),
    )
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: None)
    _serve(_parse(["serve", "--dit", "d.safetensors"]))
    assert fake_runtime[0].loaded == ModelPaths(dit_path="d.safetensors")


def test_serve_refuses_component_flags_without_a_dit(fake_runtime):
    with pytest.raises(SystemExit):
        _serve(_parse(["serve", "--vae", "v.safetensors"]))


# ---------------------------------------------------------------- generate


def test_generate_wires_settings_paths_and_request(monkeypatch, fake_runtime):
    monkeypatch.setattr("thenoise.generate.random.randint", lambda a, b: 12345)
    args = _parse(
        [
            "generate",
            "--dit", "d",
            "--vae", "v",
            "--text-encoder", "t",
            "--prompt", "hello",
            "--negative-prompt", "bad",
            "--width", "512",
            "--height", "768",
            "--steps", "30",
            "--sigmas", "1.0,0.8,0.5",
            "--guidance-scale", "7.5",
            "--seed", "99",
            "--out", "result",
            "--lora", "style:0.8",
            "--pixel-upscaler", "models/realesrgan.safetensors",
            "--upscale",
            "--refine-denoise", "0.1",
            "--flow-shift", "2.5",
            "--sampler", "er_sde",
            "--qwen-vae-enhance",
            "--film-grain", "0.5",
            "--sharpening", "0.25",
            "--device", "cuda",
        ]
    )
    run_generate(args)
    rt = fake_runtime[0]
    # One-shot --pixel-upscaler is split into upscaler_dir + name.
    assert rt.settings.device == "cuda"
    assert rt.settings.upscaler_dir == "models"
    assert rt.loaded == ModelPaths(dit_path="d", vae_path="v", text_encoder_path="t")
    req = rt.pipeline.generate_request
    assert req.prompt == "hello"
    assert req.negative_prompt == "bad"
    assert req.width == 512
    assert req.height == 768
    assert req.steps == 30
    assert req.sigmas == [1.0, 0.8, 0.5]
    assert req.flow_shift == 2.5
    assert req.guidance_scale == 7.5
    assert req.seed == 99
    assert req.upscale is True
    assert req.refine_denoise == 0.1
    assert req.sampler == "er_sde"
    assert req.qwen_vae_enhance is True
    assert req.film_grain == 0.5
    assert req.sharpening == 0.25
    assert req.lora_specs == ["style:0.8"]
    assert req.pixel_upscaler == "realesrgan"
    # The bare output name gets the PNG extension so PIL can infer a format.
    img = rt.pipeline.images[0]
    assert img.saved_path == ensure_png_extension("result")
    assert img.saved_pnginfo == {"parameters": "fake"}


def test_generate_resolves_seed_when_not_given(monkeypatch, fake_runtime):
    monkeypatch.setattr("thenoise.generate.random.randint", lambda a, b: 12345)
    run_generate(
        _parse(["generate", "--dit", "d", "--vae", "v", "--text-encoder", "t", "--prompt", "x"])
    )
    assert fake_runtime[0].pipeline.generate_request.seed == 12345


@pytest.mark.parametrize("name,value", [("height", -1), ("width", 0)])
def test_generate_rejects_a_non_positive_dimension(capsys, name, value):
    """A dimension is a size, not a flag: 0 is rejected, omission means "auto".
    The pipeline resolves an omitted field from the model, so 0 would mean 0 pixels.
    """
    argv = ["generate", "--dit", "d", "--vae", "v", "--text-encoder", "t", "--prompt", "x"]
    argv += [f"--{name}", str(value)]
    with pytest.raises(SystemExit):
        run_generate(_parse(argv))
    assert f"error: {name} must be at least 1" in capsys.readouterr().err


def test_generate_refuses_an_unknown_sampler_before_anything_loads(capsys, fake_runtime):
    """A solver name needs no model to check, so it is refused before one is built."""
    argv = ["generate", "--dit", "d", "--vae", "v", "--text-encoder", "t", "--prompt", "x"]
    with pytest.raises(SystemExit):
        run_generate(_parse([*argv, "--sampler", "dpmpp"]))
    err = capsys.readouterr().err
    assert "error: unknown sampler: 'dpmpp' (choose" in err
    assert fake_runtime == []  # no Runtime was even built

    run_generate(_parse([*argv, "--sampler", "er_sde"]))
    assert len(fake_runtime) == 1


# ---------------------------------------------------------------- edit


def test_edit_wires_images_into_the_request(fake_runtime, tmp_path):
    img_path = tmp_path / "in.png"
    Image.new("RGB", (64, 64)).save(img_path)
    run_edit(
        _parse(
            [
                "edit",
                "--dit", "d",
                "--vae", "v",
                "--text-encoder", "t",
                "--prompt", "make it sunny",
                "--image", str(img_path),
                "--flow-shift", "2.5",
                "--seed", "7",
            ]
        )
    )
    rt = fake_runtime[0]
    req = rt.pipeline.edit_request
    assert req.prompt == "make it sunny"
    assert req.flow_shift == 2.5
    assert isinstance(req.image, list)
    assert len(req.image) == 1
    assert req.image[0].size == (64, 64)
    assert rt.loaded == ModelPaths(dit_path="d", vae_path="v", text_encoder_path="t")


def test_generate_and_edit_carry_permitted_optimizations(fake_runtime, tmp_path):
    img_path = tmp_path / "in.png"
    Image.new("RGB", (64, 64)).save(img_path)
    run_generate(_parse(["generate", "--dit", "d", "--vae", "v", "--text-encoder", "t",
                         "--prompt", "x", "--optimizations", "none"]))
    assert fake_runtime[0].pipeline.generate_request.optimizations == ()
    run_edit(_parse(["edit", "--dit", "d", "--vae", "v", "--text-encoder", "t",
                     "--prompt", "x", "--image", str(img_path),
                     "--optimizations", "int8_attention"]))
    assert fake_runtime[1].pipeline.edit_request.optimizations == ("int8_attention",)


# ------------------------------------------------------------------- video


VIDEO_PATHS = ["--dit", "high", "--vae", "v", "--text-encoder", "t"]


@pytest.fixture
def video_runtime(fake_runtime, monkeypatch):
    """A fake runtime whose loaded model makes clips."""
    monkeypatch.setattr(_FakeRuntime, "medium_on_load", "video")
    return fake_runtime


def test_video_refuses_an_unknown_sampler_before_anything_loads(video_runtime, tmp_path):
    with pytest.raises(SystemExit, match="unknown sampler: 'dpmpp'"):
        run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "fox",
                          "--sampler", "dpmpp", "--out", str(tmp_path / "fox")]))
    assert video_runtime == []  # no Runtime was even built


def test_video_wires_paths_frames_and_lora_roles(video_runtime, tmp_path):
    first, last = tmp_path / "first.png", tmp_path / "last.png"
    first.write_bytes(b"first bytes")
    last.write_bytes(b"last bytes")
    run_video(_parse([
        "video", *VIDEO_PATHS, "--dit-low", "low", "--lora-dir", "loras",
        "--device", "hip",
        "--prompt", "a fox turns into a cat", "--negative-prompt", "blur",
        "--width", "704", "--height", "480", "--frames", "9", "--fps", "24",
        "--steps", "8", "--guidance-scale", "3.5", "--flow-shift", "5",
        "--refine-sigmas", "0.4,0.1",
        "--sampler", "unipc", "--seed", "7",
        "--image", str(first), "--end-image", str(last),
        "--lora", "high_lora:0.8", "--lora-low", "low_lora",
        "--out", str(tmp_path / "fox"),
    ]))
    rt = video_runtime[0]
    assert rt.settings.device == "hip"
    assert rt.settings.lora_dir == "loras"
    assert rt.loaded == ModelPaths(dit_path="high", vae_path="v",
                                   text_encoder_path="t", dit_low_path="low")

    spec = rt.pipeline.spec
    assert (spec.image, spec.end_image) == (b"first bytes", b"last bytes")
    assert spec.lora_specs == {"dit": ["high_lora:0.8"], "dit_low": ["low_lora"]}
    assert (spec.frames, spec.fps, spec.steps, spec.sampler, spec.seed) == (
        9, 24, 8, "unipc", 7)
    assert (spec.width, spec.height, spec.flow_shift) == (704, 480, 5.0)
    assert spec.refine_sigmas == [0.4, 0.1]

    rendered = rt.pipeline.rendered
    assert rendered["spec"].mode == "flf2v"
    assert rendered["spec"].frame_count == 9
    assert isinstance(rendered["token"], Uncancellable)
    # A bare `--out` takes the container the run settled on.
    assert rendered["output"] == tmp_path / "fox.mp4"
    assert rendered["output"].read_bytes() == b"mp4"


def test_a_plain_video_cli_render_continues_nothing(video_runtime, tmp_path):
    # an unset continuation infers "first" inside its own object, so the CLI
    # must not hand it an empty one: a plain render stays plain and writes no
    # hand-off
    run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "fox",
                      "--out", str(tmp_path / "fox")]))
    assert video_runtime[0].pipeline.spec.chain_role == "single"
    assert not list(tmp_path.glob("*.chain.safetensors"))


def test_video_cli_chain_flags_reach_the_continuation(video_runtime, tmp_path):
    hand_off = tmp_path / "a.chain.safetensors"
    hand_off.write_bytes(b"hand-off bytes")
    run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "fox",
                      "--continue-from", str(hand_off), "--out",
                      str(tmp_path / "b")]))
    spec = video_runtime[0].pipeline.spec
    assert (spec.chain_role, spec.carrying) == ("mid", True)
    run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "fox", "--chain",
                      "first", "--out", str(tmp_path / "c")]))
    assert video_runtime[1].pipeline.spec.chain_role == "first"


def test_video_takes_its_container_from_the_name_it_was_given(video_runtime, tmp_path):
    run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "x",
                      "--out", str(tmp_path / "fox.webm")]))
    pipeline = video_runtime[0].pipeline
    assert pipeline.spec.output_format == "webm"
    assert pipeline.rendered["output"].suffix == ".webm"


def test_video_refuses_a_name_promising_another_container(video_runtime, tmp_path):
    with pytest.raises(SystemExit, match=r"ends in \.mp4 but this clip is webm"):
        run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "x",
                          "--output-format", "webm",
                          "--out", str(tmp_path / "fox.mp4")]))


def test_a_ladder_reaches_a_clip_as_a_ladder(video_runtime, tmp_path):
    run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "a fox",
                      "--sigmas", "1.0,0.6,0.2",
                      "--out", str(tmp_path / "fox.mp4")]))
    spec = video_runtime[0].pipeline.rendered["spec"]
    assert (spec.sigmas, spec.steps) == ((1.0, 0.6, 0.2, 0.0), 3)


MESH_PATHS = ["--dit", "shape.safetensors"]


@pytest.fixture
def mesh_runtime(fake_runtime, monkeypatch):
    """A fake runtime whose loaded model makes shapes."""
    monkeypatch.setattr(_FakeRuntime, "medium_on_load", "mesh")
    return fake_runtime


def test_mesh_refuses_an_unknown_sampler_before_anything_loads(mesh_runtime, tmp_path):
    with pytest.raises(SystemExit, match="unknown sampler: 'dpmpp'"):
        run_mesh(_parse(["mesh", *MESH_PATHS, "--image", "chair.png",
                         "--sampler", "dpmpp", "--out", str(tmp_path / "chair")]))
    assert mesh_runtime == []


def test_mesh_names_the_flag_of_a_picture_it_cannot_read(mesh_runtime):
    with pytest.raises(SystemExit, match=r"--image.*nowhere\.png"):
        run_mesh(_parse(["mesh", *MESH_PATHS, "--image", "nowhere.png"]))


def test_mesh_wires_the_picture_the_tokens_and_the_volume(mesh_runtime, tmp_path):
    picture = tmp_path / "chair.png"
    picture.write_bytes(b"png bytes")
    run_mesh(_parse([
        "mesh", *MESH_PATHS, "--image", str(picture), "--lora-dir", "loras",
        "--device", "hip",
        "--latents", "1024", "--steps", "6", "--guidance-scale", "2.5",
        "--sigmas", "1.0,0.8,0.6,0.4,0.2",
        "--sampler", "euler", "--seed", "7", "--octree-resolution", "96",
        "--bounds", "1.2", "--mc-level", "0.01", "--lora", "style:0.7",
        "--out", str(tmp_path / "chair"),
    ]))
    rt = mesh_runtime[0]
    assert rt.settings.device == "hip"
    assert rt.settings.lora_dir == "loras"
    assert rt.loaded == ModelPaths(dit_path="shape.safetensors", vae_path="",
                                   text_encoder_path="", dit_low_path="")
    rendered = rt.pipeline.rendered
    spec = rendered["spec"]
    assert spec.images == (b"png bytes",)
    assert (spec.fields["latents"], spec.steps, spec.fields["octree_resolution"]) == (1024, 5, 96)
    assert spec.sigmas == (1.0, 0.8, 0.6, 0.4, 0.2, 0.0), "the grid settles the length"
    assert (spec.fields["bounds"], spec.fields["mc_level"], spec.seed) == (1.2, 0.01, 7)
    assert spec.lora_specs == {"dit": ["style:0.7"]}
    assert rendered["output"].suffix == ".glb"
    assert rendered["output"].read_bytes() == b"glTF"


def test_the_finish_knobs_reach_the_request_flat(mesh_runtime, tmp_path):
    picture = tmp_path / "chair.png"
    picture.write_bytes(b"png bytes")
    run_mesh(_parse([
        "mesh", *MESH_PATHS, "--image", str(picture), "--floaters", "0.01",
        "--triangles", "0.25", "--out", str(tmp_path / "chair"),
    ]))
    finish = mesh_runtime[0].pipeline.rendered["spec"].finish
    assert (finish.floaters, finish.triangles) == (0.01, 0.25)


def test_a_finish_number_out_of_its_range_is_named_and_refused(mesh_runtime, tmp_path,
                                                               capsys):
    picture = tmp_path / "chair.png"
    picture.write_bytes(b"png bytes")
    with pytest.raises(SystemExit):
        run_mesh(_parse(["mesh", *MESH_PATHS, "--image", str(picture),
                         "--triangles", "3", "--out", str(tmp_path / "chair")]))
    assert "triangles must be in [0.001, 1.0], got 3.0" in capsys.readouterr().err
    assert mesh_runtime == []


def test_repeated_images_are_the_views_of_one_shape(mesh_runtime, tmp_path):
    front, left = tmp_path / "front.png", tmp_path / "left.png"
    front.write_bytes(b"front")
    left.write_bytes(b"left")
    run_mesh(_parse(["mesh", *MESH_PATHS, "--image", str(front), "--image", str(left),
                     "--out", str(tmp_path / "chair")]))
    assert mesh_runtime[0].pipeline.rendered["spec"].images == (b"front", b"left")


def test_mesh_takes_its_container_from_the_output_name(mesh_runtime, tmp_path):
    picture = tmp_path / "chair.png"
    picture.write_bytes(b"png")
    run_mesh(_parse(["mesh", *MESH_PATHS, "--image", str(picture),
                     "--out", str(tmp_path / "chair.obj")]))
    assert mesh_runtime[0].pipeline.rendered["output"].suffix == ".obj"


def test_mesh_refuses_a_model_that_makes_clips(video_runtime, tmp_path):
    picture = tmp_path / "chair.png"
    picture.write_bytes(b"png")
    with pytest.raises(SystemExit, match="does not serve mesh"):
        run_mesh(_parse(["mesh", *MESH_PATHS, "--image", str(picture),
                         "--out", str(tmp_path / "chair")]))


def test_mesh_refuses_an_output_naming_another_container(mesh_runtime, tmp_path):
    picture = tmp_path / "chair.png"
    picture.write_bytes(b"png")
    with pytest.raises(SystemExit, match="ends in .glb but this shape is obj"):
        run_mesh(_parse(["mesh", *MESH_PATHS, "--image", str(picture),
                         "--output-format", "obj", "--out", str(tmp_path / "chair.glb")]))


def test_video_refuses_a_model_that_renders_stills(fake_runtime):
    with pytest.raises(SystemExit, match="does not serve video"):
        run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "x"]))


def test_video_refuses_a_last_frame_with_no_first_one(video_runtime):
    """Checked off the flags, so finding it out costs no model load."""
    with pytest.raises(SystemExit, match=r"--end-image needs --image"):
        run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "x",
                          "--end-image", "last.png"]))
    assert video_runtime == []


def test_video_reports_what_the_loaded_variant_refuses(video_runtime, monkeypatch):
    """A request the variant cannot serve is one line, not a trace."""

    def refuse(self, spec):
        raise ValueError("this variant has no channel for a last one")

    monkeypatch.setattr(_FakeVideo, "resolve", refuse)
    with pytest.raises(SystemExit, match="no channel for a last one"):
        run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "x"]))


def test_video_names_the_flag_of_a_frame_it_cannot_read(video_runtime):
    with pytest.raises(SystemExit, match=r"--image.*nowhere\.png"):
        run_video(_parse(["video", *VIDEO_PATHS, "--prompt", "x",
                          "--image", "nowhere.png"]))


# ---------------------------------------------------------------- upscale


def test_upscale_is_model_free_and_splits_the_path(fake_runtime, tmp_path):
    img_path = tmp_path / "in.png"
    Image.new("RGB", (64, 64)).save(img_path)
    run_upscale(
        _parse(
            [
                "upscale",
                "--pixel-upscaler", "models/realesrgan.safetensors",
                "--input", str(img_path),
                "--upscale-factor", "2",
                "--out", "up.png",
            ]
        )
    )
    rt = fake_runtime[0]
    assert rt.settings.device == "cuda"
    assert rt.settings.upscaler_dir == "models"
    assert rt.loaded is None  # model-free: no load() call
    image, factor, name = rt.upscaler.calls[0]
    assert factor == 2
    assert name == "realesrgan"


# ---------------------------------------------------------------- controlmap


def test_controlmap_is_model_free_and_maps_the_flags(fake_runtime, tmp_path):
    img_path = tmp_path / "in.png"
    Image.new("RGB", (64, 64)).save(img_path)
    run_controlmap(
        _parse(
            [
                "controlmap",
                "--input", str(img_path),
                "--type", "canny",
                "--canny-low", "30",
                "--canny-high", "60",
                "--canny-thickness", "2",
                "--out", "map",
                "--device", "cpu",
            ]
        )
    )
    rt = fake_runtime[0]
    assert rt.settings.device == "cpu"
    assert rt.loaded is None  # model-free: no load() call

    image, kind, options, name = rt.controlmap.calls[0]
    assert (image.size, kind, name) == ((64, 64), "canny", "")
    # The kind's own flags lose their namespace on the way in.
    assert (options.low, options.high, options.thickness) == (30.0, 60.0, 2)
    assert rt.controlmap.images[0].saved_path == ensure_png_extension("map")


def test_each_type_gets_its_own_file(fake_runtime, tmp_path):
    """With more than one map requested every output is named after its type."""
    img_path = tmp_path / "in.png"
    Image.new("RGB", (64, 64)).save(img_path)
    run_controlmap(
        _parse(["controlmap", "--input", str(img_path), "--type", "canny",
                "--type", "depth", "--out", "map"])
    )
    assert [i.saved_path for i in fake_runtime[0].controlmap.images] == [
        "map_canny.png",
        "map_depth.png",
    ]


def test_controlmap_list_reports_the_available_types(fake_runtime, caplog):
    with caplog.at_level(logging.INFO):
        run_controlmap(_parse(["controlmap", "--list"]))
    assert fake_runtime[0].loaded is None
    assert "canny: canny" in caplog.text


def test_controlmap_list_says_what_is_missing(fake_runtime, caplog):
    """A kind the engine has but whose weights have not been downloaded is worth naming:
    an empty list alone leaves the user guessing whether the feature exists at all."""
    with caplog.at_level(logging.INFO):
        run_controlmap(_parse(["controlmap", "--list"]))
    assert "pose: unavailable, has no checkpoint" in caplog.text
    assert "thenoise models download controlmaps --variant pose" in caplog.text


def test_controlmap_without_input_or_type_explains_itself(fake_runtime):
    with pytest.raises(SystemExit, match="--input and --type are required"):
        run_controlmap(_parse(["controlmap"]))


def test_controlmap_reports_an_unknown_type_as_an_exit(fake_runtime, tmp_path):
    img_path = tmp_path / "in.png"
    Image.new("RGB", (64, 64)).save(img_path)
    with pytest.raises(SystemExit, match="no control map for 'normals'"):
        run_controlmap(_parse(["controlmap", "--input", str(img_path), "--type", "normals"]))


# ---------------------------------------------------------------- dispatch


def test_main_dispatches_to_the_correct_handler(monkeypatch):
    calls = []
    monkeypatch.setattr("thenoise.generate.run_generate", lambda args: calls.append("generate"))
    monkeypatch.setattr("thenoise.generate.run_edit", lambda args: calls.append("edit"))
    monkeypatch.setattr("thenoise.video_cli.run_video", lambda args: calls.append("video"))
    monkeypatch.setattr("thenoise.upscale_cli.run_upscale", lambda args: calls.append("upscale"))
    monkeypatch.setattr(
        "thenoise.controlmap_cli.run_controlmap", lambda args: calls.append("controlmap")
    )
    monkeypatch.setattr("thenoise.__main__._serve", lambda args: calls.append("serve"))

    main(["generate", "--dit", "d", "--vae", "v", "--text-encoder", "t", "--prompt", "x"])
    main(["edit", "--dit", "d", "--vae", "v", "--text-encoder", "t", "--prompt", "x", "--image", "i.png"])
    main(["video", "--dit", "d", "--vae", "v", "--text-encoder", "t", "--prompt", "x"])
    main(["upscale", "--pixel-upscaler", "u.safetensors", "--input", "i.png"])
    main(["controlmap", "--input", "i.png", "--type", "canny"])
    main(["serve"])
    assert calls == ["generate", "edit", "video", "upscale", "controlmap", "serve"]


# ---------------------------------------------------------------- recipes as the model


@pytest.fixture
def no_server(monkeypatch):
    """``_serve`` otherwise runs uvicorn for ever; these want the wiring, not a socket."""
    monkeypatch.setattr("thenoise.api.create_app",
                        lambda runtime, *, jobs=None: object())
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: None)


def _recipe_here(tmp_path, name: str = "user.Test"):
    """A recipe whose files are plain files here, so no store is involved."""
    files = {role: tmp_path / f"{role}.safetensors"
             for role in ("main", "vae", "text_encoder")}
    for one in files.values():
        one.write_bytes(b"x")
    (tmp_path / "Test.json").write_text(json.dumps(
        {"model_name": name, "recipe": "thenoise",
         "checkpoints": {role: str(one) for role, one in files.items()}}))
    return files


def test_serve_loads_the_model_a_recipe_names(no_server, fake_runtime, tmp_path):
    files = _recipe_here(tmp_path)
    _serve(_parse(["serve", "--recipe", "user.Test", "--recipe-dir", str(tmp_path)]))
    loaded = fake_runtime[0].loaded
    assert loaded == ModelPaths(dit_path=str(files["main"]), vae_path=str(files["vae"]),
                                text_encoder_path=str(files["text_encoder"]))
    assert fake_runtime[0].recipe.short == "Test"      # the load keeps the name it came from


def test_serve_refuses_a_recipe_it_cannot_find_before_loading(fake_runtime):
    with pytest.raises(SystemExit) as refused:
        _serve(_parse(["serve", "--recipe", "user.Nope"]))
    assert "user.Nope" in str(refused.value)
    assert [one.loaded for one in fake_runtime] == [None]


def test_serve_refuses_a_recipe_whose_files_are_absent_and_says_where(
        fake_runtime, tmp_path):
    (tmp_path / "Test.json").write_text(json.dumps(
        {"model_name": "user.Test", "recipe": "thenoise",
         "checkpoints": {"main": "org/repo:dit/main.safetensors"}}))
    with pytest.raises(SystemExit) as refused:
        _serve(_parse(["serve", "--recipe", "user.Test", "--recipe-dir", str(tmp_path),
                       "--store-dir", str(tmp_path / "empty")]))
    message = str(refused.value)
    assert "org/repo:dit/main.safetensors" in message and "--dit" in message
    assert [one.loaded for one in fake_runtime] == [None]


def test_a_one_shot_command_refuses_having_neither_checkpoint_nor_recipe(fake_runtime,
                                                                          tmp_path):
    image = tmp_path / "i.png"
    Image.new("RGB", (8, 8)).save(image)
    for run, argv in ((run_generate, ["generate", "--prompt", "x", "--out", "o"]),
                      (run_edit, ["edit", "--prompt", "x", "--image", str(image),
                                  "--out", "o"]),
                      (run_video, ["video", "--prompt", "x", "--out", "o.mp4"]),
                      (run_mesh, ["mesh", "--image", str(image), "--out", "o.glb"])):
        with pytest.raises(SystemExit) as refused:
            run(_parse(argv))
        assert argv[0] in str(refused.value) and "--dit" in str(refused.value), argv
    assert fake_runtime == []


def test_a_recipe_reaches_a_one_shot_command_the_same_way(fake_runtime, tmp_path):
    files = _recipe_here(tmp_path)
    run_generate(_parse(["generate", "--prompt", "x", "--out", str(tmp_path / "o"),
                         "--recipe", "user.Test", "--recipe-dir", str(tmp_path)]))
    assert fake_runtime[0].loaded.dit_path == str(files["main"])


# ------------------------------------------------- the pools follow the store

def test_serve_without_a_single_directory_flag_still_knows_where_the_pools_are(
        monkeypatch, fake_runtime, tmp_path):
    """No directory flag is passed: the store answers for all three pools."""
    monkeypatch.setattr("thenoise.api.create_app", lambda runtime, *, jobs=None: object())
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: None)
    _serve(_parse(["serve", "--dit", "d", "--store-dir", str(tmp_path)]))
    settings = fake_runtime[0].settings
    assert settings.controlmap_dir == str(tmp_path / "thenoise" / "controlmaps")
    assert settings.upscaler_dir == str(tmp_path / "thenoise" / "upscalers")
    assert settings.lora_dir == str(tmp_path / "thenoise" / "loras")


def test_a_directory_somebody_named_is_not_replaced_by_the_stores(monkeypatch,
                                                                  fake_runtime, tmp_path):
    monkeypatch.setattr("thenoise.api.create_app", lambda runtime, *, jobs=None: object())
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: None)
    _serve(_parse(["serve", "--dit", "d", "--store-dir", str(tmp_path),
                   "--lora-dir", "/data/loras"]))
    settings = fake_runtime[0].settings
    assert settings.lora_dir == "/data/loras"
    assert settings.controlmap_dir == str(tmp_path / "thenoise" / "controlmaps")


@pytest.mark.parametrize("run,argv,medium,field,pool", [
    (run_generate, ["generate", "--prompt", "x"], None, "controlmap_dir", "controlmaps"),
    (run_video, ["video", "--prompt", "x"], "video", "lora_dir", "loras"),
])
def test_a_one_shot_command_reads_its_pools_from_the_store_too(
        fake_runtime, tmp_path, monkeypatch, run, argv, medium, field, pool):
    """Each one-shot command builds its own ``Settings``, so each must be told the store.
    Otherwise ``--store-dir`` moves the recipe's checkpoints and leaves the pools
    somewhere else."""
    monkeypatch.setattr(_FakeRuntime, "medium_on_load", medium)
    run(_parse([*argv, "--dit", "d", "--store-dir", str(tmp_path),
                "--out", str(tmp_path / "out")]))
    assert getattr(fake_runtime[0].settings, field) == str(tmp_path / "thenoise" / pool)


def test_the_run_line_reads_as_prose_and_holds_no_empty_segment():
    """The one line a CLI shape run prints is built from whatever this model varies: a model
    that varies nothing but the scale would otherwise print a hole where the fields go, and
    `%g` alone renders a surface offset as 0.00195312."""
    def line(**fields):
        return _summary(SimpleNamespace(steps=3, sampler="euler", seed=7, fields=fields))

    assert line(scale=1.0) == "3 euler steps, seed 7"
    assert line(scale=1.0, latents=4096, octree_resolution=192,
                mc_level=1 / 512) == ("3 euler steps, latents 4096, octree_resolution 192, "
                                      "mc_level 1/512, seed 7")

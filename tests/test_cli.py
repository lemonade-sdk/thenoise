"""CLI parsing tests (no torch / ROCm required, no real weights).

Only argparse itself is exercised here: the arg -> ``Settings``/``ModelPaths``/
``Runtime`` wiring is covered in ``test_entrypoints.py``, and the LoRA spec/path
helpers live in ``test_lora.py``.
"""
from __future__ import annotations

import pytest

from thenoise.cli import build_parser
from thenoise.controlmap.options import OPTIONS_BY_KIND

# The checkpoints every generation subcommand needs (``upscale`` is model-free).
PATHS = ["--dit", "d.safetensors", "--vae", "v.safetensors", "--text-encoder", "t.safetensors"]


@pytest.fixture
def parse():
    return lambda argv: build_parser().parse_args(argv)


# ------------------------------------------------------------------ serve


def test_cli_serve_parses_model_paths_and_defaults(parse):
    args = parse([
        "serve", *PATHS,
        "--lora-dir", "/path/to/loras",
        "--upscaler-dir", "/path/to/upscalers",
        "--controlmap-dir", "/path/to/controlmaps",
        "--host", "0.0.0.0", "--port", "9000", "--device", "hip",
    ])
    assert args.command == "serve"
    assert args.dit == "d.safetensors"
    assert args.lora_dir == "/path/to/loras"
    assert args.upscaler_dir == "/path/to/upscalers"
    assert args.controlmap_dir == "/path/to/controlmaps"
    assert (args.host, args.port, args.device) == ("0.0.0.0", 9000, "hip")

    # A bare ``serve`` still parses: the server runs model-free (upscale only).
    bare = parse(["serve"])
    assert (bare.host, bare.port, bare.device) == ("127.0.0.1", 8000, "cuda")
    assert bare.dit == "" and bare.vae == "" and bare.text_encoder == ""
    assert bare.dit_low == ""
    assert bare.upscaler_dir == "" and bare.offload_device == "cpu"
    assert bare.controlmap_dir == ""
    # A one-shot server has no pixel-upscaler flag (it takes a directory instead).
    assert not hasattr(bare, "pixel_upscaler")


def test_ltx_auxiliary_checkpoint_flags_are_explicit(parse):
    paths = ["--audio-vae", "audio.safetensors", "--spatial-upscaler", "up.safetensors",
             "--text-projection", "projection.safetensors"]
    for command, extra in (("serve", []), ("video", ["--prompt", "a fox"])):
        args = parse([command, *PATHS, *paths, *extra])
        assert args.audio_vae == "audio.safetensors"
        assert args.spatial_upscaler == "up.safetensors"
        assert args.text_projection == "projection.safetensors"


def test_a_shape_load_can_name_the_codecs_it_ships_apart_from_the_transformer(parse):
    """Component flags are attached to subcommands one at a time, so a role the server can
    take and the one-shot command cannot is invisible everywhere but here."""
    components = ["--clip-vision", "dino.safetensors", "--shape-vae", "shape_vae.safetensors",
                  "--texture-vae", "texture_vae.safetensors"]
    for command, extra in (("serve", []),
                          ("mesh", ["--image", "in.png"])):
        args = parse([command, "--dit", "shape.safetensors", *components, *extra])
        assert (args.clip_vision, args.shape_vae, args.texture_vae) == (
            "dino.safetensors", "shape_vae.safetensors", "texture_vae.safetensors"), command


def test_cli_rejects_removed_flags(parse):
    """``--model`` and ``--dtype`` are gone: everything is auto-detected / bf16."""
    with pytest.raises(SystemExit):
        parse(["serve", "--model", "krea2"])


def test_one_ladder_flag_for_every_diffused_command(parse):
    """``--sigmas`` is the same comma-separated list wherever a ladder is walked."""
    for command, base in (("generate", PATHS + ["--prompt", "a fox"]),
                          ("edit", PATHS + ["--prompt", "a fox", "--image", "in.png"]),
                          ("video", PATHS + ["--prompt", "a fox"]),
                          ("mesh", ["--dit", "shape.safetensors",
                                    "--image", "in.png"])):
        assert parse([command, *base, "--sigmas", "1.0,0.8,0.5"]).sigmas == [
            1.0, 0.8, 0.5], command
    with pytest.raises(SystemExit):
        parse(["generate", *PATHS, "--prompt", "x", "--sigmas", "1.0,mid"])


# --------------------------------------------------------------- generate/edit


def test_cli_generate_parses(parse):
    args = parse([
        "generate", *PATHS,
        "--prompt", "a fox", "--steps", "30", "--seed", "7", "--out", "x.png",
        "--lora", "style.safetensors:0.8",
        "--lora", "pose.safetensors:1.0",
        "--pixel-upscaler", "/models/RealESRGAN_x4.safetensors",
        "--refine-steps", "2", "--refine-denoise", "0.1",
        "--refine-sigmas", "0.4,0.1",
    ])
    assert args.command == "generate"
    assert args.prompt == "a fox"
    assert (args.steps, args.seed, args.device) == (30, 7, "cuda")
    assert args.out == "x.png"
    assert args.lora == ["style.safetensors:0.8", "pose.safetensors:1.0"]
    assert args.pixel_upscaler == "/models/RealESRGAN_x4.safetensors"
    assert args.upscale is None  # nobody spoke: the model's declaration answers
    assert (args.refine_steps, args.refine_denoise) == (2, 0.1)
    assert args.refine_sigmas == [0.4, 0.1]
    # ``generate`` takes a one-shot path, not a server directory.
    assert not hasattr(args, "upscaler_dir")


def test_cli_generate_rejects_removed_types_and_flags(parse):
    """The removed flags are gone, not merely renamed."""
    base = ["generate", *PATHS, "--prompt", "x"]
    with pytest.raises(SystemExit):
        parse(base + ["--upscale-factor", "2"])
    with pytest.raises(SystemExit):
        parse(base + ["--esrgan", "/models/x.safetensors"])


@pytest.mark.parametrize("command", [
    ("generate", ["--prompt", "a fox"]),
    ("edit", ["--prompt", "sunlit", "--image", "a.png"]),
    ("video", ["--prompt", "a fox"]),
    ("mesh", ["--image", "chair.png"]),
])
def test_optimizations_is_a_flag_of_every_diffused_medium(parse, command):
    name, extra = command
    paths = ["--dit", "d.safetensors"] if name == "mesh" else PATHS
    assert parse([name, *paths, *extra,
                  "--optimizations", "int8_attention,sparse_attention",
                  ]).optimizations == ("int8_attention", "sparse_attention")
    assert parse([name, *paths, *extra,
                  "--optimizations", "none"]).optimizations == ()


def test_optimizations_refuses_a_name_the_engine_does_not_answer(parse):
    with pytest.raises(SystemExit):
        parse(["generate", *PATHS, "--prompt", "x", "--optimizations", "magic"])


def test_cli_edit_parses_images_size_and_kv_cache(parse):
    args = parse([
        "edit", *PATHS,
        "--prompt", "make it sunny",
        "--image", "a.png", "--image", "b.png",
        "--width", "1024", "--height", "512",
        "--out", "e.png", "--seed", "9",
        "--kv-cache", "--ref-method", "index_timestep_zero",
    ])
    assert args.command == "edit"
    assert args.image == ["a.png", "b.png"]
    assert (args.width, args.height) == (1024, 512)
    assert args.prompt == "make it sunny"
    assert (args.out, args.seed) == ("e.png", 9)
    assert args.kv_cache is True
    assert args.ref_method == "index_timestep_zero"


def test_the_read_only_reference_method_parses(parse):
    """``vision`` is a method like any other, so argparse must not be the thing that
    refuses it: which model accepts one is not knowable before a model is loaded."""
    assert parse(["edit", *PATHS, "--prompt", "x", "--image", "in.png",
                  "--ref-method", "vision"]).ref_method == "vision"


def test_cli_edit_defaults(parse):
    """No size on the CLI -> the pipeline derives it from the image. ``kv_cache`` is
    a tri-state: both ``--kv-cache`` and ``--no-kv-cache`` override a ``None`` default.
    """
    args = parse(["edit", *PATHS, "--prompt", "x", "--image", "in.png"])
    assert args.out == "out_edit.png"
    assert args.width is None and args.height is None
    assert args.kv_cache is None and args.ref_method is None

    assert parse(["edit", *PATHS, "--prompt", "x", "--image", "i.png",
                  "--no-kv-cache"]).kv_cache is False


def test_cli_edit_requires_an_image(parse):
    with pytest.raises(SystemExit):
        parse(["edit", *PATHS, "--prompt", "x"])


# --------------------------------------------------------------------- video


def test_cli_video_parses(parse):
    args = parse([
        "video", *PATHS, "--dit-low", "low.safetensors",
        "--prompt", "a fox turns into a cat", "--negative-prompt", "blur",
        "--width", "704", "--height", "480", "--frames", "33", "--fps", "24",
        "--steps", "8", "--guidance-scale", "3.5", "--flow-shift", "5",
        "--sampler", "unipc", "--seed", "7", "--output-format", "webm",
        "--image", "first.png", "--end-image", "last.png",
        "--lora", "style:0.8", "--lora-low", "pose",
        "--out", "/tmp/fox.webm", "--device", "hip",
    ])
    assert args.command == "video"
    assert (args.dit, args.dit_low, args.device) == (
        "d.safetensors", "low.safetensors", "hip")
    assert (args.width, args.height, args.frames, args.fps, args.steps) == (
        704, 480, 33, 24, 8)
    assert (args.guidance_scale, args.flow_shift, args.seed) == (3.5, 5.0, 7)
    assert (args.sampler, args.output_format, args.out) == (
        "unipc", "webm", "/tmp/fox.webm")
    assert (args.image, args.end_image) == ("first.png", "last.png")
    assert (args.lora, args.lora_low) == (["style:0.8"], ["pose"])
    assert args.negative_prompt == "blur"


def test_cli_video_leaves_every_knob_to_the_model(parse):
    """An unset flag stays unset rather than arriving as a default of ours."""
    args = parse(["video", *PATHS, "--prompt", "a fox"])
    for name in ("negative_prompt", "width", "height", "frames", "duration", "fps",
                 "steps", "guidance_scale", "flow_shift", "sampler", "seed",
                 "output_format", "image", "end_image"):
        assert getattr(args, name) is None, name
    assert (args.out, args.dit_low, args.lora, args.lora_low) == ("out.mp4", "", [], [])


def test_cli_video_requires_a_prompt_and_takes_no_pixel_pass(parse):
    with pytest.raises(SystemExit):
        parse(["video", *PATHS])
    # A clip runs the latent pass and sizes its cleaning, like a still. What it has no
    # pixel tail for is D4: the mux streams frames, and a pixel pass wants the clip.
    asked = parse(["video", *PATHS, "--prompt", "x", "--upscale", "--refine-steps", "2",
                   "--refine-sigmas", "0.4,0.1"])
    assert (asked.upscale, asked.refine_steps, asked.refine_sigmas) == (
        True, 2, [0.4, 0.1])
    assert parse(["video", *PATHS, "--prompt", "x", "--no-upscale"]).upscale is False
    with pytest.raises(SystemExit):
        parse(["video", *PATHS, "--prompt", "x", "--pixel-upscaler", "u.safetensors"])


# -------------------------------------------------------------------- upscale


def test_cli_upscale_parses_and_is_model_free(parse):
    args = parse([
        "upscale",
        "--pixel-upscaler", "/models/RealESRGAN_x4.safetensors",
        "--input", "in.png", "--upscale-factor", "4", "--out", "out.png",
        "--device", "hip",
    ])
    assert args.command == "upscale"
    assert args.pixel_upscaler == "/models/RealESRGAN_x4.safetensors"
    assert (args.input, args.upscale_factor, args.out, args.device) == (
        "in.png", 4, "out.png", "hip",
    )

    defaults = parse(["upscale", "--pixel-upscaler", "/models/x.safetensors", "--input", "in.png"])
    assert defaults.upscale_factor == 0.0  # 0.0 sentinel -> detected model scale
    # model-free: no checkpoint or prompt flags on the upscale subcommand
    assert not hasattr(defaults, "dit") and not hasattr(defaults, "prompt")


def test_cli_requires_the_subcommand_arguments(parse):
    with pytest.raises(SystemExit):
        parse([])                      # no subcommand at all
    with pytest.raises(SystemExit):
        parse(["upscale"])             # --pixel-upscaler/--input are required


# ---------------------------------------------------------------- controlmap


def test_cli_controlmap_parses_its_flags(parse):
    args = parse([
        "controlmap",
        "--input", "in.png", "--type", "canny", "--type", "depth",
        "--model", "depth-anything-v2-base",
        "--canny-low", "30", "--canny-high", "60", "--canny-thickness", "2",
        "--depth-invert", "--depth-colormap", "turbo",
        "--lineart-threshold", "0.7", "--lineart-thickness", "3",
        "--softedge-threshold", "0.1", "--softedge-blur", "2.0",
        "--pose-detector", "rtdetr_r50vd", "--pose-threshold", "0.7",
        "--pose-kp-threshold", "0.4", "--pose-line-width", "6",
        "--pose-radius", "3", "--pose-background", "green",
        "--controlmap-dir", "models/controlmaps",
        "--out", "map.png", "--device", "hip",
    ])
    assert args.command == "controlmap"
    assert (args.input, args.types) == ("in.png", ["canny", "depth"])
    assert args.model == "depth-anything-v2-base"
    assert (args.canny_low, args.canny_high, args.canny_thickness) == (30.0, 60.0, 2)
    assert (args.depth_invert, args.depth_colormap) == (True, "turbo")
    assert (args.lineart_threshold, args.lineart_thickness) == (0.7, 3)
    assert (args.softedge_threshold, args.softedge_blur) == (0.1, 2.0)
    assert (args.pose_detector, args.pose_threshold, args.pose_kp_threshold) == (
        "rtdetr_r50vd", 0.7, 0.4,
    )
    assert (args.pose_line_width, args.pose_radius, args.pose_background) == (
        6, 3, "green",
    )
    assert args.controlmap_dir == "models/controlmaps"
    assert (args.out, args.device, args.list) == ("map.png", "hip", False)


def test_cli_controlmap_defaults(parse):
    """A bare ``controlmap`` parses: ``--list`` needs no input and no type."""
    args = parse(["controlmap"])
    assert (args.input, args.types, args.model) == (None, None, "")
    assert args.out == "out_control.png" and args.list is False
    # No flag passed, no option in the namespace: the dataclass owns the default.
    assert not [name for name in vars(args) if name.split("_")[0] in OPTIONS_BY_KIND]


def test_cli_controlmap_knows_only_the_canvases_we_can_paint(parse):
    with pytest.raises(SystemExit):
        parse(["controlmap", "--input", "i.png", "--type", "pose",
               "--pose-background", "plaid"])


@pytest.mark.parametrize("flag", ["--width", "--height", "--fit"])
def test_a_control_map_has_no_sizing_flags(parse, flag):
    """The map comes out its input's size, so asking for one is not offered."""
    with pytest.raises(SystemExit):
        parse(["controlmap", "--input", "i.png", "--type", "canny", flag, "512"])


# ----------------------------------------------------------------------- paths


@pytest.mark.parametrize(
    "out,expected",
    [
        ("out", "out.png"),          # PIL cannot infer a format from a bare name
        ("dir/out", "dir/out.png"),
        ("out.png", "out.png"),
        ("out.jpg", "out.jpg"),      # an explicit format is respected
        ("out.tar.gz", "out.tar.gz"),
    ],
)
def test_out_defaults_to_png_when_no_extension(out, expected):
    from thenoise.utils.paths import ensure_png_extension

    assert ensure_png_extension(out) == expected


def test_one_shift_flag_for_every_diffused_command(parse):
    """``--flow-shift`` asks the same question of a still, a clip and a shape."""
    for command, base in (("generate", PATHS + ["--prompt", "a fox"]),
                          ("edit", PATHS + ["--prompt", "a fox", "--image", "in.png"]),
                          ("video", PATHS + ["--prompt", "a fox"]),
                          ("mesh", ["--dit", "shape.safetensors", "--image", "in.png"])):
        assert parse([command, *base, "--flow-shift", "2.5"]).flow_shift == 2.5, command

    assert parse(["generate", *PATHS, "--prompt", "x"]).flow_shift is None


def test_a_shift_and_a_ladder_arrive_as_two_answers_to_one_question(parse):
    """The refusal is the resolve's, not the parser's, wherever both are offered."""
    args = parse(["generate", *PATHS, "--prompt", "x", "--sigmas", "1.0,0.5",
                   "--flow-shift", "2.5"])
    assert (args.sigmas, args.flow_shift) == ([1.0, 0.5], 2.5)


# --------------------------------------------------------------------------- recipes


def test_a_recipe_names_the_model_so_the_path_flags_become_optional(parse):
    args = parse(["serve", "--recipe", "user.Anima-Base"])
    assert args.recipe == "user.Anima-Base"
    assert args.dit == ""


#: What each command insists on besides the store flags, so the parse gets that far.
NEEDED = {"serve": [], "generate": ["--prompt", "x"],
          "edit": ["--prompt", "x", "--image", "i.png"], "video": ["--prompt", "x"],
          "mesh": ["--image", "i.png"]}


def test_every_command_that_loads_a_model_can_be_told_where_things_are(parse):
    for command, needed in NEEDED.items():
        args = parse([command, *needed, "--recipe", "x", "--recipe-dir", "a",
                      "--recipe-dir", "b", "--store-dir", "s"])
        assert (args.recipe, args.recipe_dir, args.store_dir) == ("x", ["a", "b"], "s"), command


def test_upscale_still_names_its_own_checkpoint(parse):
    """A pixel upscaler comes from a pool, which has no recipe shape yet."""
    args = parse(["upscale", "--pixel-upscaler", "RealESRGAN", "--input", "i.png"])
    assert not hasattr(args, "recipe")


def test_the_store_is_not_the_removed_model_flag(parse):
    """`--store-dir`, not `--model-dir`: `--model` is an unambiguous prefix of it, and
    argparse would take the abbreviation and quietly parse."""
    with pytest.raises(SystemExit):
        parse(["serve", "--model", "krea2"])
    assert parse(["serve", "--store-dir", "/models"]).store_dir == "/models"


def test_models_lists_or_shows_one(parse):
    assert parse(["models", "list"]).action == "list"
    shown = parse(["models", "show", "user.Anima-Base"])
    assert (shown.action, shown.name) == ("show", "user.Anima-Base")
    assert parse(["models", "list", "--json"]).json is True


def test_models_demands_an_action(parse):
    with pytest.raises(SystemExit):
        parse(["models"])

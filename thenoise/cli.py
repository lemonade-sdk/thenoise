"""CLI subcommands: serve, generate, edit, video, mesh, models, upscale, controlmap —
every command that loads a model says either by path or by recipe. No config file:
everything is a flag.
"""
from __future__ import annotations

import argparse

from thenoise.controlmap.options import OPTIONS_BY_KIND, add_option_args
from thenoise.mesh.finish.options import MeshFinishOptions
from thenoise.mesh.options import ShapeOptions
from thenoise.postprocess.options import PostprocessOptions
from thenoise.utils.optimizations import OPTIMIZATIONS_HELP, parse_optimizations
from thenoise.utils.options import add_flags
from thenoise.utils.png import IMAGE_ENCODERS
from thenoise.video.spec import OUTPUT_FORMATS


def _add_model_paths(p: argparse.ArgumentParser, required: bool = True) -> None:
    p.add_argument("--dit", required=required, default="", metavar="PATH",
                   help="DiT checkpoint (.safetensors)")
    p.add_argument("--vae", required=required, default="", metavar="PATH",
                   help="VAE checkpoint (.safetensors)")
    p.add_argument("--text-encoder", required=required, default="", metavar="PATH",
                   help="text encoder checkpoint (.safetensors)")
    p.add_argument("--lora-dir", default="", metavar="PATH",
                   help="directory containing LoRA .safetensors files "
                        "(subdirectories allowed; default: thenoise/loras under "
                        "--store-dir or $HF_HUB_CACHE)")


def _add_store_dir(p: argparse.ArgumentParser) -> None:
    """The store. Control maps, pixel upscalers and LoRAs live under it too, so a command
    that loads no model needs this flag as well."""
    p.add_argument("--store-dir", default="", metavar="DIR",
                   help="the checkpoint store: a Hugging Face hub cache, the layout "
                        "Lemonade shares, where a recipe's files are looked for "
                        "(default: $HF_HUB_CACHE, else $HF_HOME/hub).")


def _add_store_args(p: argparse.ArgumentParser) -> None:
    """Where recipes are looked for, and where the files they name are."""
    p.add_argument("--recipe-dir", action="append", default=[], metavar="DIR",
                   help="directory to search for recipes, repeatable; searched in the "
                        "order given, before the recipes shipped with TheNoise")
    _add_store_dir(p)


def _add_recipe_args(p: argparse.ArgumentParser) -> None:
    """Named checkpoints: one recipe, and where to look for it."""
    p.add_argument("--recipe", default="", metavar="NAME",
                   help="load the model a recipe names, by the name `models list` shows "
                        "it under (a leading user., builtin. or extra. may be left off) "
                        "or by the recipe file's own name; the path flags override the "
                        "role each names, so one file of a recipe can be replaced")
    _add_store_args(p)


def _add_mesh_paths(p: argparse.ArgumentParser) -> None:
    """The one-file shape release; :func:`_add_mesh_components` names the parts of the others."""
    p.add_argument("--dit", default="", metavar="PATH",
                   help="shape model checkpoint (.safetensors)")
    p.add_argument("--lora-dir", default="", metavar="PATH",
                   help="directory containing LoRA .safetensors files "
                        "(subdirectories allowed; default: thenoise/loras under "
                        "--store-dir or $HF_HUB_CACHE)")


def _add_mesh_components(p: argparse.ArgumentParser) -> None:
    """Optional to the parser; required by whichever adapter declares the role."""
    p.add_argument("--clip-vision", default="", metavar="PATH",
                   help="picture encoder checkpoint, for a shape release that ships it "
                        "apart from the transformer")
    p.add_argument("--shape-vae", default="", metavar="PATH",
                   help="shape codec checkpoint: the occupancy and voxel-field decoders")
    p.add_argument("--texture-vae", default="", metavar="PATH",
                   help="texture codec checkpoint, for a shape release that colours its "
                        "output")


def require_model(args, command: str) -> None:
    """Refuse a command given neither a checkpoint nor a recipe's name.

    Either says them, so argparse cannot hold the rule: ``--dit`` is optional precisely
    because ``--recipe`` may be what names it.
    """
    if not (args.dit or getattr(args, "recipe", "")):
        raise SystemExit(f"{command}: needs --dit, or --recipe with a name")


def _add_dit_low(p: argparse.ArgumentParser) -> None:
    """The second expert of a two-expert model, where ``--dit`` is the first."""
    p.add_argument("--dit-low", default="", metavar="PATH",
                   help="low-noise DiT checkpoint of a two-expert model "
                        "(--dit selects the high-noise expert)")


def _add_av_components(p: argparse.ArgumentParser) -> None:
    """The sound-making checkpoints, all optional; the adapter says what it needs."""
    p.add_argument("--audio-vae", default="", metavar="PATH",
                   help="audio VAE and vocoder checkpoint")
    p.add_argument("--spatial-upscaler", default="", metavar="PATH",
                   help="spatial latent upscaler checkpoint")
    p.add_argument("--text-projection", default="", metavar="PATH",
                   help="text projection checkpoint, for a release that packs it apart "
                        "from the transformer rather than with it")


def _add_upscaler_args(p: argparse.ArgumentParser) -> None:
    """Pixel-upscaler flags for a subcommand: ``serve`` takes ``--upscaler-dir``, the
    upscaler itself being selected per request through the ``pixel_upscaler`` API field."""
    p.add_argument("--upscaler-dir", default="", metavar="PATH",
                   help="directory containing pixel upscaler .safetensors files "
                        "(e.g. Real-ESRGAN); selected per-request via the "
                        "'pixel_upscaler' API field (default: thenoise/upscalers "
                        "under --store-dir or $HF_HUB_CACHE)")


def _add_controlmap_args(p: argparse.ArgumentParser) -> None:
    """Control-map flags for a subcommand: ``--controlmap-dir`` is server/one-shot
    configuration, the control map being selected per request through ``--model``."""
    p.add_argument("--controlmap-dir", default="", metavar="PATH",
                   help="directory containing control-map checkpoints "
                        "(e.g. Depth-Anything-V2); each subdirectory's config.json "
                        "declares the kind it implements (default: "
                        "thenoise/controlmaps under --store-dir or $HF_HUB_CACHE)")


def _add_controlmap_option_args(p: argparse.ArgumentParser) -> None:
    """One ``--<kind>-<option>`` flag per option, defaulted from the dataclass."""
    for kind, options in OPTIONS_BY_KIND.items():
        add_option_args(p, kind, options)


def _add_postprocess_args(p: argparse.ArgumentParser) -> None:
    """One flag per post-decode knob, defaulted and bounded from the declaration."""
    add_flags(p, PostprocessOptions, bounds=True)


def _sigma_ladder(value: str) -> list[float]:
    """``S1,S2,...`` as a ladder. Whether the numbers make one is the spec's business."""
    try:
        return [float(one) for one in value.split(",") if one.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"wants comma-separated sigmas (e.g. 1.0,0.8,0.5), got {value!r}") from None


def _add_solver_args(p: argparse.ArgumentParser) -> None:
    """What every diffused medium is asked for in the same words, all of them optional."""
    p.add_argument("--steps", type=int)
    p.add_argument("--sigmas", type=_sigma_ladder, metavar="S1,S2,...",
                   help="the ladder to walk instead of the model's schedule, decreasing "
                        "towards 0.0 (implied): one step per interval, so --steps is "
                        "beside it")
    p.add_argument("--flow-shift", type=float,
                   help="the model's ladder walked at this shift instead of its own; a "
                        "model whose ladder is a published grid has no shift in it, and "
                        "answers by walking its family's shiftable one")
    p.add_argument("--guidance-scale", type=float)
    p.add_argument("--sampler", metavar="NAME",
                   help="denoising solver (default: the model's)")
    p.add_argument("--seed", type=int)
    p.add_argument("--optimizations", metavar="LIST", default=None,
                   type=parse_optimizations, help=OPTIMIZATIONS_HELP)


def _add_device_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--device", default="cuda",
                   help="inference device; ROCm aliases cuda -> hip (default: cuda)")


def _add_multigpu_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--devices", default="", metavar="LIST",
                   help="stack several GPUs for one model, e.g. cuda:0,cuda:1 (first is the "
                        "primary; overrides --device), or auto: every GPU, and only for a "
                        "model one cannot hold. The DiT is split over all of them; the "
                        "text encoder goes on the primary when it fits beside its share, else "
                        "on the device that keeps the most room, else on cpu, unless --place "
                        "says otherwise")
    p.add_argument("--place", default="", metavar="MAP",
                   help="with --devices: where each component goes (split, one of "
                        "the devices, or cpu for all but a DiT), e.g. "
                        "dit=split,text_encoder=cuda:1,vae=cuda:0")


def _add_generation_args(p: argparse.ArgumentParser, out_default: str = "out.png") -> None:
    """Add the generation options shared by ``generate`` and ``edit``."""
    p.add_argument("--pixel-upscaler", default="", metavar="PATH",
                   help="full path to the pixel upscaler model (.safetensors) "
                        "to use for this one-shot generation (e.g. a Real-ESRGAN "
                        "model)")
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    _add_solver_args(p)
    p.add_argument("--out", default=out_default)
    p.add_argument("--output-format", choices=list(IMAGE_ENCODERS),
                   help="image container; --out's extension answers when this is left "
                        "out (png is lossless, webp and avif are lossy)")
    p.add_argument("--lora", action="append", default=[],
                   metavar="FILE[:WEIGHT]",
                   help="LoRA to apply (format: 'style:0.8' or 'sub/style', "
                        ".safetensors auto-appended, repeatable)")
    _add_latent_pass_args(p)
    p.add_argument("--ref-method",
                   choices=["index", "index_timestep_zero", "vision"],
                   default=None,
                   help="how a reference is used (default: auto, i.e. detected from "
                        "the checkpoint marker, else 'index'); "
                        "'index_timestep_zero' conditions reference tokens at "
                        "timestep zero, which is what makes the KV cache valid, and "
                        "'vision' has the text encoder read the picture rather than "
                        "the VAE. Which of them a model takes is the model's own")
    _add_postprocess_args(p)
    _add_device_arg(p)
    _add_multigpu_args(p)


def _add_latent_pass_args(p: argparse.ArgumentParser) -> None:
    """The latent pass and its cleaning, on every medium that can run one."""
    p.add_argument("--upscale", dest="upscale", action="store_true",
                   help="run the model's latent upscale pass: its own transform "
                        "of the latent, then a low-strength refine, before decoding")
    p.add_argument("--no-upscale", dest="upscale", action="store_false",
                   help="deliver what the DiT sampled, on a model that runs a "
                        "latent upscale pass by default")
    p.set_defaults(upscale=None)
    p.add_argument("--refine-steps", type=int, default=None, metavar="N",
                   help="solver steps the refine runs (default: the model's own "
                        "recipe; 0 hands the transform's output on undenoised). "
                        "Asks for the latent pass")
    p.add_argument("--refine-denoise", type=float, default=None, metavar="SIGMA",
                   help="how far the refine re-noises the grown latent, 0.0-1.0 "
                        "(default: the model's own recipe). Asks for the latent pass")
    p.add_argument("--refine-sigmas", type=_sigma_ladder, metavar="S1,S2,...",
                   help="the cleaning's ladder written out, decreasing towards 0.0 "
                        "(implied): where it starts and how long, so it is refused beside "
                        "the two above. Asks for the latent pass")


def _add_video_args(p: argparse.ArgumentParser) -> None:
    """The clip knobs. Nothing defaults but the output path and the device: what a
    release ships is the model's to answer for."""
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative-prompt")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--frames", type=int,
                   help="frames to render, rounded onto the model's temporal grid")
    p.add_argument("--duration", type=float, metavar="SECONDS",
                   help="clip length, an alternative to --frames")
    p.add_argument("--fps", type=int)
    _add_solver_args(p)
    _add_latent_pass_args(p)
    p.add_argument("--output-format", choices=list(OUTPUT_FORMATS),
                   help="container; --out's extension is taken when this is left out "
                        "(mkv is FFV1 lossless, the master copy for editing)")
    p.add_argument("--image", metavar="PATH",
                   help="image the clip starts on")
    p.add_argument("--end-image", metavar="PATH",
                   help="image the clip ends on, for a model that can be told "
                        "where a clip ends; needs --image")
    p.add_argument("--reference", action="append", default=[], metavar="PATH[@FRAME]",
                   help="something for the clip to look like rather than the frame it "
                        "starts or ends on; repeat once per reference. Append "
                        "@FRAME to anchor it at a frame of the clip, counted from the "
                        "end when negative; without one it is a reference the clip "
                        "resembles. Only a model whose video capabilities answer ref2v "
                        "takes them.")
    p.add_argument("--continue-from", metavar="PATH",
                   help="hand-off file written beside a rendered clip: this clip "
                        "continues that one, its head locked to the parent's tail as "
                        "latents, so motion carries across the join. Takes no --image, "
                        "--end-image or --reference; refused by models with no carry "
                        "route")
    p.add_argument("--carry-frames", type=int, metavar="FRAMES",
                   help="pixel frames of the parent to carry as the head of a "
                        "--continue-from clip, snapped up to whole latent frames; the "
                        "head decodes and is cut from the delivered file. Unset takes "
                        "the model's default")
    p.add_argument("--carry-sound", type=int, metavar="FRAMES",
                   help="pixel frames of the parent's sound to carry as motion"
                        " context for the audio, snapped up to whole audio latents"
                        " and ending at the join; needs --continue-from and a model"
                        " that pairs sound with picture. Unset takes the model's"
                        " default")
    p.add_argument("--chain", choices=("single", "first", "mid", "last"),
                   help="the clip's role in a chain: 'first' starts one and leaves a"
                        " hand-off beside the clip, 'mid' continues one"
                        " (--continue-from) and leaves one, 'last' ends one, and"
                        " 'single' (unset) stands alone. A model with no carry route"
                        " writes no hand-off either way")
    p.add_argument("--lora", action="append", default=[], metavar="FILE[:WEIGHT]",
                   help="LoRA for the primary transformer (repeatable)")
    p.add_argument("--lora-low", dest="lora_low", action="append", default=[],
                   metavar="FILE[:WEIGHT]",
                   help="LoRA for the low-noise expert of a --dit-low model; a LoRA "
                        "for the whole clip goes to both")
    p.add_argument("--out", default="out.mp4",
                   help="output clip path (default: out.mp4)")
    _add_device_arg(p)
    _add_multigpu_args(p)


def _add_mesh_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--image", required=True, action="append", metavar="PATH",
                   help="the picture whose shape to reconstruct; repeat once per view of "
                        "one object, in front, left, back, right order (the only "
                        "conditioning this medium reads)")
    _add_solver_args(p)
    add_flags(p, ShapeOptions, bounds=True)
    add_flags(p, MeshFinishOptions, bounds=True)
    p.add_argument("--output-format", choices=["glb", "obj", "stl"],
                   help="container; --out's extension is taken when this is left out")
    p.add_argument("--lora", action="append", default=[], metavar="FILE[:WEIGHT]",
                   help="LoRA for the shape transformer (repeatable)")
    p.add_argument("--out", default="out.glb",
                   help="output mesh path (default: out.glb)")
    _add_device_arg(p)
    _add_multigpu_args(p)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="thenoise")
    sub = parser.add_subparsers(dest="command", required=True)

    # serve: model paths are optional — without them the server runs model-free
    # and only the pixel-upscale tab is usable.
    serve = sub.add_parser("serve", help="run the FastAPI HTTP server")
    _add_model_paths(serve, required=False)
    _add_recipe_args(serve)
    _add_dit_low(serve)
    _add_av_components(serve)
    _add_mesh_components(serve)
    _add_upscaler_args(serve)
    _add_controlmap_args(serve)
    serve.add_argument("--cache-dir", default="~/.cache/thenoise", metavar="DIR",
                       help="directory for generated files; a queued job's image or "
                            "clip lands in <cache-dir>/jobs")
    serve.add_argument("--host", default="127.0.0.1",
                       help="bind host (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000,
                       help="bind port (default: 8000)")
    _add_device_arg(serve)
    _add_multigpu_args(serve)
    serve.add_argument(
        "--offload-device", default="cpu",
        help="device for idle weights (default: %(default)s; pass the compute device to"
             " keep every weight set resident)")

    # generate
    gen = sub.add_parser("generate", help="run one generation and save a PNG")
    _add_model_paths(gen, required=False)
    _add_recipe_args(gen)
    _add_generation_args(gen)

    # edit
    edit = sub.add_parser("edit", help="edit an image from an instruction "
                                        "(image + prompt -> edited image)")
    _add_model_paths(edit, required=False)
    _add_recipe_args(edit)
    _add_generation_args(edit, out_default="out_edit.png")
    edit.add_argument("--image", action="append", required=True, metavar="PATH",
                      help="input image(s) to edit; repeatable for multiple "
                           "reference images (first sets the output size)")

    # video
    video = sub.add_parser("video", help="run one generation and save a clip")
    _add_model_paths(video, required=False)
    _add_recipe_args(video)
    _add_dit_low(video)
    _add_av_components(video)
    _add_video_args(video)

    # mesh
    mesh = sub.add_parser("mesh", help="run one shape generation and save a mesh")
    _add_mesh_paths(mesh)
    _add_mesh_components(mesh)
    _add_recipe_args(mesh)
    _add_mesh_args(mesh)

    # upscale
    up = sub.add_parser("upscale", help="pixel-upscale an image (no model needed)")
    up.add_argument("--pixel-upscaler", required=True, metavar="PATH",
                    help="full path to the pixel upscaler model (.safetensors), "
                         "e.g. a Real-ESRGAN model")
    up.add_argument("--input", required=True, metavar="PATH",
                    help="input image to upscale")
    up.add_argument("--upscale-factor", type=float, default=0.0,
                    help="upscale factor (default: 0.0 = use the model's detected "
                         "scale); must be in [1, the model's detected scale]")
    up.add_argument("--out", default="out_upscaled.png",
                    help="output image path (default: out_upscaled.png)")
    _add_device_arg(up)

    # controlmap: extract a control map; needs no diffusion model either
    pre = sub.add_parser("controlmap",
                         help="extract a control map (canny / depth / pose) from an "
                              "image (no model needed)")
    pre.add_argument("--input", metavar="PATH", help="image to extract from")
    pre.add_argument("--type", dest="types", action="append", metavar="KIND",
                     help="control map to extract, repeatable "
                          "(see --list for what is available)")
    pre.add_argument("--model", default="",
                     help="implementation to use for the chosen type "
                          "(default: the type's own)")
    _add_controlmap_args(pre)
    _add_store_dir(pre)   # its control-map pool is under the store
    pre.add_argument("--list", action="store_true",
                     help="list the available control-map types and exit")
    _add_controlmap_option_args(pre)
    pre.add_argument("--out", default="out_control.png",
                     help="output image path; the map is the size of the input, and "
                          "extra --type values add a _<type> suffix "
                          "(default: out_control.png)")
    _add_device_arg(pre)

    # models: the recipes and the pools, and which of their files are here
    models = sub.add_parser("models",
                            help="list the recipes, say which of their checkpoints are "
                                 "in the store, fetch one, or put its files back "
                                 "(needs no model)")
    models.add_argument("action",
                        choices=["list", "show", "download", "rm", "pools"],
                        help="list every recipe, show one of them or one pool, fetch the "
                             "files one of them names, delete those files and keep the "
                             "recipe, or list the pools of shared checkpoints")
    models.add_argument("name", nargs="?", default="",
                       help="for show, download and rm: a recipe by the name the listing "
                            "shows it under (or its file's own name), a pool: controlmaps, "
                            "upscalers, loras, or `lora` to reach one LoRA by repository")
    models.add_argument("extra", nargs="?", default="", metavar="SPEC",
                       help="with download or rm `lora`: the LoRA. For download "
                            "<org>/<repo>, <org>/<repo>:<path> or a huggingface.co URL of "
                            "one file; for rm the name it is listed under")
    models.add_argument("--as", dest="as_name", default="", metavar="NAME",
                        help="with download lora: land the file under this name rather than "
                            "the one the repository gives it (.safetensors is added)")
    models.add_argument("--into", default="", metavar="DIR",
                        help="with download lora: a subdirectory of the pool, to keep "
                            "several LoRAs of one model apart")
    _add_store_args(models)
    models.add_argument("--dry-run", action="store_true",
                        help="with download: what would be fetched, its size and the room "
                            "available; with rm: which files would go. Writes nothing")
    models.add_argument("--keep", action="append", default=[], metavar="ROLE",
                        help="with rm, repeatable: leave this checkpoint alone, named as "
                             "the recipe writes it (vae, text_encoder, dit_low) or as the "
                             "flag that reaches it (dit). A role the recipe has not got "
                             "is refused")
    models.add_argument("--variant", default="", metavar="ID",
                        help="with a pool, for download and rm: which entry of it, as "
                             "`models pools` shows the ids, or `all` for the whole pool. "
                             "Every default entry otherwise — the small depth model and "
                             "both of pose's checkpoints, and the x2 upscaler")
    models.add_argument("--json", action="store_true",
                        help="answer as JSON: the same listing, for a script to read")

    return parser

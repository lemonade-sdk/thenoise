"""Entrypoint: parse CLI, load one model — by path or by recipe — then serve or run."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from .cli import build_parser

POLLED = ('"GET /jobs', '"GET /health')


class _QuietReads(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        line = record.getMessage()
        return not (any(asked in line for asked in POLLED) and '" 200' in line)


def _serve(args) -> None:
    from .runtime import Settings, Runtime

    settings = Settings(
        device=args.device, host=args.host, port=args.port,
        upscaler_dir=args.upscaler_dir, offload_device=args.offload_device,
        controlmap_dir=args.controlmap_dir, lora_dir=args.lora_dir,
        devices=args.devices, placement=args.place,
        recipe_dir=tuple(args.recipe_dir), store_dir=args.store_dir,
    )
    runtime = Runtime(settings)

    # Named before any weight is read, so a recipe that does not exist or whose files are
    # absent is refused with nothing loaded. It is the runtime's own store that answers, so
    # what `GET /models` reports as resident is the recipe this load used.
    try:
        paths, recipe = runtime.store.model_of(args)
    except ValueError as problem:
        raise SystemExit(f"serve: {problem}") from None

    # A DiT identifies a model, named by a path or reached through a recipe; auxiliary
    # checkpoints need one of the two behind them.
    if paths.dit_path:
        runtime.load(paths, recipe)
    elif (paths.vae_path or paths.text_encoder_path or paths.dit_low_path
          or paths.extra_paths):
        raise SystemExit("serve: auxiliary model checkpoints require --dit or --recipe")

    # The queue exists whether or not there is a model to serve: a submit that finds
    # nothing loaded is refused, and an unused queue never creates its directory.
    from .jobs import JobQueue
    jobs = JobQueue(Path(args.cache_dir).expanduser() / "jobs")

    from .api import create_app
    import uvicorn

    app = create_app(runtime, jobs=jobs)
    # One line about the server, and where the unnamed pools were read from: which model
    # is resident is the runtime's log to give, because it changes while this runs.
    # Flushed, because redirected stdout is block-buffered and a banner that arrives
    # after the boot it explains explains nothing.
    print(f"thenoise serving on {settings.host}:{settings.port} ({runtime.device})\n"
          f"  control maps {settings.controlmap_dir}\n"
          f"  pixel upscalers {settings.upscaler_dir}\n"
          f"  LoRAs {settings.lora_dir}", flush=True)
    logging.getLogger("uvicorn.access").addFilter(_QuietReads())
    uvicorn.run(app, host=settings.host, port=settings.port)


def _eager_without_triton(device: str, devices: str = "") -> None:
    """Use the eager path (as ``TORCHDYNAMO_DISABLE=1``) when a selected GPU cannot compile.

    The blocks run in bf16, so a GPU that cannot compile bf16 counts as one. ``devices`` is
    the ``--devices`` text: one such card in the stack is enough, its blocks would fail.
    Read where ``torch.compile`` is applied, so it must be set before models are imported.
    """
    if "TORCHDYNAMO_DISABLE" in os.environ:
        return
    from .multigpu import parse_devices
    from .utils.device import bf16_compile_supported
    if not all(bf16_compile_supported(one) for one in parse_devices(devices).devices or [device]):
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        logging.getLogger(__name__).info("GPU too old for torch.compile: running eager")


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.command in {"serve", "generate", "edit", "video", "mesh"}:
        _eager_without_triton(args.device or "cuda", getattr(args, "devices", None) or "")
    if args.command == "serve":
        _serve(args)
    elif args.command == "generate":
        from .generate import run_generate
        run_generate(args)
    elif args.command == "edit":
        from .generate import run_edit
        run_edit(args)
    elif args.command == "video":
        from .video_cli import run_video
        run_video(args)
    elif args.command == "mesh":
        from .mesh_cli import run_mesh
        run_mesh(args)
    elif args.command == "models":
        from .store.models_cli import run_models
        run_models(args)
    elif args.command == "upscale":
        from .upscale_cli import run_upscale
        run_upscale(args)
    elif args.command == "controlmap":
        from .controlmap_cli import run_controlmap
        run_controlmap(args)
    else:  # pragma: no cover - argparse requires a subcommand
        raise SystemExit(
            "choose a subcommand: serve | generate | edit | video | mesh | models"
            " | upscale | controlmap"
        )


if __name__ == "__main__":
    main()

"""Entrypoint: parse CLI, load a single model, then serve via uvicorn."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from .cli import build_parser, component_paths


class _QuietReads(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        line = record.getMessage()
        return not ('"GET /jobs' in line and '" 200' in line)


def _serve(args) -> None:
    from .runtime import Settings, ModelPaths, Runtime
    settings = Settings(
        device=args.device, host=args.host, port=args.port,
        upscaler_dir=args.upscaler_dir, offload_device=args.offload_device,
        controlmap_dir=args.controlmap_dir,
        devices=args.devices, placement=args.place,
    )

    runtime = Runtime(settings)

    # --dit alone identifies a model. Auxiliary checkpoints require --dit.
    if args.dit:
        runtime.load(
            ModelPaths(
                dit_path=args.dit,
                vae_path=args.vae,
                text_encoder_path=args.text_encoder,
                lora_dir=args.lora_dir,
                dit_low_path=args.dit_low,
                extra_paths=component_paths(args),
            ),
        )
    elif args.vae or args.text_encoder or args.dit_low or component_paths(args):
        raise SystemExit("serve: auxiliary model checkpoints require --dit")

    # The queue exists whether or not there is a model to serve: a submit that finds
    # nothing loaded is refused, and an unused queue never creates its directory.
    from .jobs import JobQueue
    jobs = JobQueue(Path(args.cache_dir).expanduser() / "jobs")

    from .api import create_app
    import uvicorn

    app = create_app(runtime, jobs=jobs)
    medium = runtime.medium
    if medium == "image":
        print(f"thenoise serving model '{runtime.model_name}' on {runtime.device}")
    elif medium:
        print(f"thenoise serving {medium} model '{runtime.model_name}' "
              f"on {runtime.device}")
    else:
        print(f"thenoise serving WITHOUT a model on {runtime.device} "
              f"(only upscaling and control-map extraction are available)")
    logging.getLogger("uvicorn.access").addFilter(_QuietReads())
    uvicorn.run(app, host=settings.host, port=settings.port)


def _eager_without_triton(device: str) -> None:
    """Use the eager path (as ``TORCHDYNAMO_DISABLE=1``) when the selected GPU cannot compile.

    Read where ``torch.compile`` is applied, so it must be set before models are imported.
    """
    if "TORCHDYNAMO_DISABLE" in os.environ:
        return
    from .utils.device import compile_supported
    if not compile_supported(device):
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        logging.getLogger(__name__).info("GPU too old for torch.compile: running eager")


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.command in {"serve", "generate", "edit", "video", "mesh"}:
        _eager_without_triton(args.device or "cuda")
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
    elif args.command == "upscale":
        from .upscale_cli import run_upscale
        run_upscale(args)
    elif args.command == "controlmap":
        from .controlmap_cli import run_controlmap
        run_controlmap(args)
    else:  # pragma: no cover - argparse requires a subcommand
        raise SystemExit(
            "choose a subcommand: serve | generate | edit | video | mesh | upscale"
            " | controlmap"
        )


if __name__ == "__main__":
    main()

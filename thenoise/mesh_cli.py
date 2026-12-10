"""CLI mesh: one model, one shape."""
from __future__ import annotations

import logging

from .one_shot import check_solver, container_of, render_one
from .utils.media import read_media
from .utils.options import flat_values

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _summary(resolved) -> str:
    asked = ", ".join(f"{name} {value:g}" for name, value in resolved.fields.items()
                      if name != "scale")
    return f"{resolved.steps} {resolved.sampler} steps, {asked}, seed {resolved.seed}"


def run_mesh(args) -> None:
    """Load one model, resolve one request against it, render one shape."""
    from pydantic import ValidationError

    from .mesh.finish import flat_options
    from .mesh.options import ShapeOptions
    from .mesh.spec import OUTPUT_FORMATS, MeshSpec

    check_solver(args.sampler, "mesh")
    try:
        spec = MeshSpec(
            image=[read_media(path, "mesh") for path in args.image],
            steps=args.steps, sigmas=args.sigmas, flow_shift=args.flow_shift,
            guidance_scale=args.guidance_scale, sampler=args.sampler,
            attention=args.attention, seed=args.seed,
            output_format=container_of(args.out, args.output_format, OUTPUT_FORMATS),
            lora_specs=args.lora or None,
            **flat_values(ShapeOptions, args, noun="shape"), **flat_options(args),
        )
    except ValidationError as e:
        raise SystemExit("mesh: " + "; ".join(err["msg"] for err in e.errors())) from e

    render_one(spec, args, medium="mesh", command="mesh", noun="shape",
               summary=_summary)

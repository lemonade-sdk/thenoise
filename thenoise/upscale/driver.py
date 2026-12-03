"""One latent pass, driven the same way whichever medium asked for it.

A pass is a transform and the cleaning its recipe asks for, inside one residency boundary.
What differs between a still and a clip lives in ``enter_refine``/``exit_refine``.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Optional, Tuple

import torch

from thenoise.jobs import UNCANCELLABLE, Cancellation
from thenoise.samplers import create_sampler

from .plan import Pass
from .recipe import Refine


def run_pass(model, latents: torch.Tensor, cond: Any, params: Any, passed: Pass, *,
             stages, pixels: int, token: Cancellation = UNCANCELLABLE,
             step_hook: Optional[Callable] = None) -> Tuple[torch.Tensor, Any]:
    """The transform ``passed`` names, then the cleaning its recipe asks for.

    Returns the grown latent and the params of the canvas it was made on, which is what a
    caller decodes, muxes and re-derives geometry from.

    ``stages`` is the caller's because the pass is one of its stages, holding the DiT, the
    codec and whatever roles the transform registered: an out-of-memory retry must not
    squeeze something the pass is about to ask for. ``step_hook`` is the caller's per-step
    hook, so a clip's cleaning counts on its run's clock rather than a second one.
    """

    def body():
        grown = model.get_upscaler()(latents)

        # The plan sized the canvas, the staging and the record off the declared gain, so a
        # transform answering with anything else has to stop the job here.
        cells = latents.shape[-2:]
        if tuple(grown.shape[-2:]) != (passed.scale * cells[0], passed.scale * cells[1]):
            raise RuntimeError(
                f"{passed.name} declared a {passed.scale}x latent pass but turned "
                f"{cells[0]}x{cells[1]} latent cells into "
                f"{grown.shape[-2]}x{grown.shape[-1]}"
            )

        canvas = replace(params, height=passed.scale * params.height,
                         width=passed.scale * params.width)
        refine = passed.refine
        if refine is None or refine.count <= 0:
            # D2: the transform's own output straight to the codec, for a plain zoom.
            return grown, canvas
        token.check()
        return _refine(model, grown, cond, canvas, refine, step_hook), canvas

    return stages.run(body, resident=("dit", "vae", *passed.roles), pixels=pixels)


def _refine(model, z: torch.Tensor, cond: Any, params: Any, refine: Refine,
            step_hook: Optional[Callable]) -> torch.Tensor:
    """Re-noise a clean latent to the recipe's level and walk it back down to zero."""
    generator = torch.Generator(device=model.device).manual_seed(
        params.seed + refine.seed_offset)
    noise = torch.randn_like(z, generator=generator)
    sigma = refine.sigma
    noised = sigma * noise + (1.0 - sigma) * z

    # No ``ref`` is forwarded, so the cleaning runs unconditioned on an edit reference.
    refine_params = replace(params, steps=refine.count)
    x = model.enter_refine(noised, cond, refine_params)
    solver = create_sampler(refine.sampler or params.sampler, model)
    x = solver.sample(
        x, refine.schedule(model.device, model.dtype), cond,
        params.guidance_scale, params.seed,
        desc="refining", step_callback=step_hook)
    return model.exit_refine(x, refine_params)


__all__ = ["run_pass"]

"""One latent pass, driven the same way whichever medium asked for it.

A pass is a transform and the cleaning its recipe asks for, inside one residency boundary.
What differs between a still and a clip lives in ``enter_refine``/``exit_refine``.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Optional, Sequence, Tuple

import torch

from thenoise.jobs import UNCANCELLABLE, Cancellation
from thenoise.samplers import create_sampler

from .plan import Pass
from .recipe import Refine


def run_pass(model, latents: torch.Tensor, cond: Any, params: Any, passed: Pass, *,
             stages, pixels: int, token: Cancellation = UNCANCELLABLE,
             step_hook: Optional[Callable] = None,
             frames: Sequence[torch.Tensor] = ()) -> Tuple[torch.Tensor, Any]:
    """The transform ``passed`` names, then the cleaning its recipe asks for.

    Returns the grown latent and the params of the canvas it was made on, which is what a
    caller decodes, muxes and re-derives geometry from.

    ``stages`` is the caller's because the pass is one of its stages, holding the DiT, the
    codec and whatever roles the transform registered: an out-of-memory retry must not
    squeeze something the pass is about to ask for. ``step_hook`` is the caller's per-step
    hook, so a clip's cleaning counts on its run's clock rather than a second one.
    ``frames`` is what the request pinned into the latent. The re-noise writes over it, so
    a model that conditions by overwriting cells of the latent grid has to re-express them
    at the canvas it is about to walk; one that conditions by handing the trunk extra rows
    leaves them, which is every still. They travel as an argument rather than in run state
    because a cleaning may be handed a draft this run never sampled.
    """

    def body():
        grown = model.get_upscaler()(latents)
        canvas = replace(params, height=passed.scale * params.height,
                         width=passed.scale * params.width)
        refine = passed.refine
        if refine is None or refine.count <= 0:
            # D2: the transform's own output straight to the codec, for a plain zoom.
            return grown, canvas
        token.check()
        return (_refine(model, grown, cond, canvas, refine, step_hook, frames),
                canvas)

    return stages.run(body, resident=("dit", "vae", *passed.roles), pixels=pixels)


def _refine(model, z: torch.Tensor, cond: Any, params: Any, refine: Refine,
            step_hook: Optional[Callable], frames: Sequence[torch.Tensor]) -> torch.Tensor:
    """Re-noise a clean latent to the recipe's level and walk it back down to zero.

    How much of the latent wants re-noising, and which of its rows, is the model's:
    ``params`` is the canvas the transform grew it to, which the run's own state does not
    know yet — it crosses over in ``enter_refine``, after the noise is on.
    """
    generator = torch.Generator(device=model.device).manual_seed(
        params.seed + refine.seed_offset)
    noised = model.renoise(z, refine.sigma, generator, params)

    # No ``ref`` is forwarded, so the cleaning runs unconditioned on an edit reference.
    refine_params = replace(params, steps=refine.count)
    x = model.enter_refine(noised, cond, refine_params, frames)
    solver = create_sampler(refine.sampler or params.sampler, model)
    x = solver.sample(
        x, refine.schedule(model.device, model.dtype), cond,
        params.guidance_scale, params.seed,
        desc="refining", step_callback=step_hook)
    return model.exit_refine(x, refine_params)


__all__ = ["run_pass"]

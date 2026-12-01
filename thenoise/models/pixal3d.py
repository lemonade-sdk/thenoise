"""Pixal3D: one picture to one textured shape, in a cascade of passes."""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch

from thenoise.dit.pixal3d import (
    STAGE_GUIDANCE,
    Guidance,
    Pixal3DStage,
    Seen,
    camera,
    load_pixal3d_conditioner,
    load_pixal3d_stage,
)
from thenoise.dit.pixal3d.cascade import (
    CASCADE_STEPS,
    PASS_LADDER,
    REFINED_GRID,
    SHAPE_GRID,
    STRUCTURE_GRID,
    VOXELS_PER_LATENT,
    Pass,
    lattice_pass,
    positions,
    refine_pass,
    scaled_steps,
    shape_pass,
    structure_pass,
)
from thenoise.dit.pixal3d.decode import decode_shape, decode_texture, paint
from thenoise.dit.pixal3d.keys import PIXAL_SIGNATURE
from thenoise.dit.pixal3d.slat import Slat
from thenoise.mesh.extract import Mesh
from thenoise.mesh.knobs import DEFAULT_MESH_SCALE, Knob, SHARED
from thenoise.jobs import stepping
from thenoise.models.base import Conditioning, DiffusionModel, VISION_REF_METHOD
from thenoise.models.config import EncodePromptArgs, MeshSamplingParams
from thenoise.samplers import Step, create_sampler, sigma_steps
from thenoise.utils.device import elapsed
from thenoise.utils.loader import parameter_dtype
from thenoise.utils.image_tensor import pil_to_pixels
from thenoise.utils.math import time_shift
from thenoise.vae.trellis2 import (
    load_trellis2_shape_vae,
    load_trellis2_structure_vae,
    load_trellis2_texture_vae,
    structure_occupancy,
)

logger = logging.getLogger(__name__)

TIMESTEP_SCALE = 1000.0

REFERENCE_SIDE = 1024
CROP_PAD = 1.1
BACKGROUND = (0, 0, 0)

STRUCTURE_SHIFT = 5.0
MODEL_SHIFT = 3.0

PASSES = ("structure", "shape512", "shape", "texture")

CAPTURE = os.environ.get("PIXAL3D_CAPTURE", "")


def keep(name: str, saved) -> None:
    if not CAPTURE:
        return
    where = Path(CAPTURE)
    where.mkdir(parents=True, exist_ok=True)
    if torch.is_tensor(saved):
        torch.save(saved.detach().cpu(), where / f"{name}.pt")
    else:
        torch.save({key: (value.detach().cpu() if torch.is_tensor(value) else value)
                    for key, value in saved.items()}, where / f"{name}.pt")
    logger.info("pixal3d: kept the %s answer at %s", name, where)


@dataclass(frozen=True)
class View:
    """What the conditioner leaves behind: the tower's answer and the picture it read."""

    seen: Seen
    image: torch.Tensor


@dataclass
class Craft:
    """The latents a finished cascade leaves for the decoders."""

    shape: Slat
    texture: Optional[Slat] = None


@dataclass
class _Running:
    """The pass under way, and what its tokens condition on."""

    pass_: Pass
    context: torch.Tensor
    projection: torch.Tensor
    guidance: Guidance
    concat: Optional[torch.Tensor] = None

    def blank(self) -> "_Running":
        """The unconditional read: the reference zeroes the prefix only, never the projection."""
        return _Running(pass_=self.pass_, context=torch.zeros_like(self.context),
                        projection=self.projection,
                        guidance=self.guidance, concat=self.concat)


def watching(stage: str, ladder: List[Step], next_):
    """One line per step while a capture runs; a converged pass ends under the noise it started."""
    if not CAPTURE:
        return next_

    def watched(x: torch.Tensor, index: int, total: int) -> torch.Tensor:
        step = ladder[index - 1]
        t = float(step.t.reshape(-1)[0])
        logger.info("pixal3d %s step %d/%d  sigma %.4f as timestep %.1f  x.std %.4f",
                    stage, index, total, t, t * TIMESTEP_SCALE, float(x.float().std()))
        return next_(x, index, total)

    return watched


class Pixal3DModel(DiffusionModel):
    name = "pixal3d"

    MEDIUM = "mesh"
    REQUIRED_COMPONENTS = ("vae",)
    COMPONENT_ROLES = ("texture_vae", "image_encoder")
    REF_METHODS = (VISION_REF_METHOD,)
    CAPABILITIES = {**DiffusionModel.CAPABILITIES, "mesh": {"i2d": True, "t2d": False}}
    SIGNATURE = PIXAL_SIGNATURE

    DEFAULT_PREFS = {
        **DiffusionModel.DEFAULT_PREFS,
        "steps": CASCADE_STEPS,
        "guidance_scale": 7.5,
        "sampler": "euler",
        "negative_prompt": "",
        "output_format": "glb",
        "scale": DEFAULT_MESH_SCALE,
        # The reference decimates too: 22 M triangles is a file nobody opens, not detail.
        "triangles": 200_000,
        "detail": REFINED_GRID * VOXELS_PER_LATENT,
    }

    MESH_KNOBS = {
        **SHARED,
        "detail": Knob("Surface detail", 0, REFINED_GRID * VOXELS_PER_LATENT,
                       "each rung is eight times the read of the one below, and 0 runs no "
                       "refine pass at all", whole=True,
                       step=VOXELS_PER_LATENT, block="surface", stage="sampling",
                       rungs=(("off", 0), (None, 1 / 3), (None, 2 / 3), (None, 1))),
    }

    def mesh_work(self, knobs: Mapping[str, Any]) -> int:
        """The structure volume: the widest read the cascade makes, and never a request knob."""
        return STRUCTURE_GRID ** 3

    def lora_components(self) -> dict[str, torch.nn.Module]:
        """None: the cascade is three transformers, so a LoRA would have to name which."""
        return {}

    def __init__(self, *, config):
        super().__init__(config=config)
        header = config.header()
        target = self._load_target(config.dit_path)
        self.stages: Dict[str, Pixal3DStage] = {}
        for stage in PASSES:
            logger.info("Loading the Pixal3D %s stage", stage)
            self.stages[stage] = load_pixal3d_stage(header, stage, target, config.dtype)
        logger.info("Loading Pixal3D's structure and shape decoders from %s", config.vae_path)
        self.structure = load_trellis2_structure_vae(config.vae_path, target, config.dtype)
        self.shape_vae = load_trellis2_shape_vae(config.vae_path, target, config.dtype)
        self.texture_vae = load_trellis2_texture_vae(self._component(config, "texture_vae"),
                                                     target, config.dtype)
        self.conditioner = load_pixal3d_conditioner(self._component(config, "image_encoder"),
                                                    target, config.dtype)
        # One pass at a time, so everything a sampling stage touches is one memory component.
        self.memory.register("dit", torch.nn.ModuleList(
            [*self.stages.values(), self.structure]))
        self.memory.register("codec", torch.nn.ModuleList([self.shape_vae, self.texture_vae]))
        self.memory.register("conditioner", self.conditioner)
        self.running: Optional[_Running] = None
        logger.info("Pixal3D ready on %s (%s)", config.device, config.dtype)

    @staticmethod
    def _component(config, role: str) -> str:
        if role not in config.extra_paths:
            raise ValueError(f"a Pixal3D release ships {role} as its own file: pass it as "
                             f"--{role.replace('_', '-')} PATH")
        return config.extra_paths[role]

    def prepare_reference(self, image):
        """The object out of its background, square, with the margin the workflow keeps."""
        return framed(image, REFERENCE_SIDE, CROP_PAD, BACKGROUND)

    def encode_prompt(self, args: EncodePromptArgs) -> Conditioning:
        """The picture through the tower once; each pass reads its own half of the answer."""
        images = self.conditioned_images(args)
        if not images:
            raise ValueError(f"{self.name} conditions on a picture: an image is required")
        picture = pixels_of(images[0], self.device, self.dtype)
        with torch.no_grad():
            seen = self.conditioner.see(picture)
        return Conditioning(cond=View(seen=seen, image=picture), null=None)

    def init_latents(self, params: MeshSamplingParams) -> torch.Tensor:
        device = torch.device(self.device)
        generator = torch.Generator(device=device).manual_seed(params.seed)
        return torch.randn((1, self.stages["structure"].params.out_channels,
                            *(STRUCTURE_GRID,) * 3),
                           generator=generator, device=device, dtype=self.dtype)

    def schedule(self, params: MeshSamplingParams) -> List[Step]:
        """The structure pass's shifted ladder, the one pass a run outside the cascade is."""
        return self._schedule(params.steps, STRUCTURE_SHIFT)

    def denoise_cascade(self, latents, cond: Conditioning, params, spec, token,
                        progress) -> Craft:
        """Every pass in turn, each on its own lattice and under its own guidance."""
        view: View = cond.cond
        detail = spec.knobs["detail"]
        run = tuple(one for one in PASSES if one != "shape" or detail)
        steps = scaled_steps(params.steps, run)
        keep("condition_image", view.image)
        volume, shape, texture = latents, None, None
        for name in run:
            token.check()
            one = self._started(name, volume if name in ("structure", "shape512") else shape,
                                steps[name], detail)
            solved = self._run_pass(one, view, shape if name == "texture" else None,
                                    params.seed, token, progress)
            if one.dense:
                volume = solved
                keep("structure_latent", {"samples": volume, "type": "trellis2"})
                if CAPTURE:
                    keep("structure_voxel",
                         structure_occupancy(volume, self.structure, SHAPE_GRID))
            elif name == "texture":
                texture = one.with_latents(solved).slat_now()
                keep("texture_slat", texture.record())
            else:
                shape = one.with_latents(solved).slat_now()
                keep(f"shape_slat_{one.resolution * VOXELS_PER_LATENT}", shape.record())
        return Craft(shape=shape, texture=texture)

    def _started(self, name: str, carried, steps: int, detail: int) -> Pass:
        """Where a pass starts: a volume, the occupied cells, or the shape's own lattice."""
        if name == "structure":
            return structure_pass(carried, steps)
        if name == "shape512":
            return shape_pass(carried, self.structure,
                              self.stages[name].params.out_channels, steps,
                              dtype=self.dtype)
        if name == "shape":
            # The cascade counts latent rows; a request names the lattice a file is cut on.
            return refine_pass(carried, self.shape_vae, steps,
                               grid=detail // VOXELS_PER_LATENT, dtype=self.dtype)
        if name == "texture":
            return lattice_pass(name, carried.coords,
                                self.stages[name].params.out_channels, steps,
                                carried.resolution, self.dtype)
        raise ValueError(f"no pass named {name!r}; the cascade runs {', '.join(PASSES)}")

    def _run_pass(self, one: Pass, view: View, shape: Optional[Slat], seed: int, token,
                  progress) -> torch.Tensor:
        world, batch = positions(one, self.mesh_scale())
        context, projection = self.conditioner.condition(view.seen, one.stage, world, camera(),
                                                         view.image, batch=batch)
        want = self.stages[one.stage].params
        if context.shape[-1] != want.cond_channels or projection.shape[-1] != want.proj_channels:
            raise ValueError(f"the {one.stage} stage wants {want.cond_channels} conditioning "
                             f"channels and {want.proj_channels} projected ones, the conditioner "
                             f"brought {context.shape[-1]} and {projection.shape[-1]}")
        guidance = STAGE_GUIDANCE[one.stage]
        keep(f"{one.stage}_conditioning", {"context": context, "projection": projection})
        if CAPTURE:
            dead = projection.float().abs().amax(dim=-1) == 0
            logger.info("pixal3d %s conditioning: %d rows, context std %.4f, projection std "
                        "%.4f, dead rows %.3f",
                        one.stage, len(projection), float(context.float().std()),
                        float(projection.float().std()), float(dead.float().mean()))
        self.running = _Running(pass_=one, context=context, projection=projection,
                                guidance=guidance,
                                concat=None if shape is None else one.unfold(shape.feats))
        sampler = create_sampler(self.pref("sampler"), self)
        ladder = self._schedule(one.steps, self.shift(one), PASS_LADDER[one.stage])
        since = time.perf_counter()
        solved = sampler.sample(one.latents, ladder,
                                Conditioning(cond=view, null=None), guidance.cfg, seed,
                                desc=one.stage,
                                step_callback=watching(one.stage,
                                                       ladder,
                                                       stepping(token, progress, one.stage, 0,
                                                                one.steps)))
        logger.info("pixal3d %s: %s, %d steps, %.1f s", one.stage, tuple(one.latents.shape),
                    one.steps, elapsed(since))
        return solved

    def mesh_scale(self) -> torch.Tensor:
        """How big the object is in the camera's frame; the workflow always says one."""
        return torch.ones(1, device=torch.device(self.device), dtype=torch.float32)

    def denoise_step(self, latents, t, cond: Conditioning, guidance_scale: float,
                     i: int) -> torch.Tensor:
        """The pass under way: its velocity, then the guidance that pass runs under."""
        running = self.running
        if running is None:
            raise ValueError("a Pixal3D stage answers only inside a pass; run denoise_cascade")
        scale = running.guidance.scale(t, self.shift(running.pass_))
        rows, coords = tokens_of(running.pass_, latents)
        guided = self._velocity(running, rows, coords, t, running)
        if scale == 1.0:
            return running.pass_.fold(latents, guided)
        # The negative is a second read, not a wider batch: a lattice holds one batch entry.
        return running.pass_.fold(
            latents,
            running.guidance.combine(rows, guided,
                                     self._velocity(running, rows, coords, t,
                                                    running.blank()), t, scale))

    def _velocity(self, running: _Running, rows: torch.Tensor, coords: torch.Tensor,
                  t, reads: _Running) -> torch.Tensor:
        """A stage answers at its weights' dtype; the solver keeps its own, so both edges cast."""
        stage = self.stages[running.pass_.stage]
        want = parameter_dtype(stage)
        moment = torch.full((rows.shape[0],), float(t) * TIMESTEP_SCALE,
                            device=rows.device, dtype=want)
        concat = reads.concat
        solved = stage(rows.to(want), coords, moment, reads.context.to(want),
                       reads.projection.to(want),
                       concat=None if concat is None else concat.to(want))
        return solved.to(rows.dtype)

    @staticmethod
    def shift(one: Pass) -> float:
        return STRUCTURE_SHIFT if one.stage == "structure" else MODEL_SHIFT

    def _schedule(self, steps: int, shift: float, ladder: str = "normal") -> List[Step]:
        return sigma_steps(LADDERS[ladder](steps, shift), torch.device(self.device),
                           torch.float32)

    # ------------------------------------------------------------ the surface and its colour
    def decode_mesh(self, latents: Craft, knobs: Mapping[str, Any]) -> Mesh:
        cut = decode_shape(latents.shape, self.shape_vae)
        if latents.texture is None:
            return cut.meshes[0]
        return paint(cut, decode_texture(latents.texture, self.texture_vae, cut.subs))[0]


def normal_ladder(steps: int, shift: float) -> List[float]:
    """The reference's ``normal`` ladder: evenly spaced timesteps, answered as sigmas, then zero."""
    floor = time_shift(1.0 / TIMESTEP_SCALE, shift) * TIMESTEP_SCALE
    moments = torch.linspace(TIMESTEP_SCALE, floor, steps, dtype=torch.float32)
    return [time_shift(float(t) / TIMESTEP_SCALE, shift) for t in moments] + [0.0]


def simple_ladder(steps: int, shift: float) -> List[float]:
    """The reference's ``simple`` ladder: the shifted curve read back from its far end."""
    edge = int(TIMESTEP_SCALE)
    sigmas = torch.tensor([time_shift(moment, shift)
                           for moment in torch.linspace(1.0 / edge, 1.0, edge)])
    stride = edge / steps
    return [float(sigmas[edge - 1 - int(x * stride)]) for x in range(steps)] + [0.0]


LADDERS = {"normal": normal_ladder, "simple": simple_ladder}


def framed(image, side: int = REFERENCE_SIDE, pad: float = CROP_PAD,
           background: Tuple[int, int, int] = BACKGROUND):
    """The object alone in a square frame, its own mask deciding the crop and `pad` the margin."""
    from PIL import Image

    picture = image.convert("RGBA")
    box = picture.split()[-1].getbbox() or picture.getbbox()
    edge = max(box[2] - box[0], box[3] - box[1]) * pad
    middle = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
    crop = tuple(int(v) for v in (middle[0] - edge / 2, middle[1] - edge / 2,
                                  middle[0] + edge / 2, middle[1] + edge / 2))
    fitted = picture.crop(crop).resize((side, side), Image.LANCZOS)
    flat = Image.new("RGB", (side, side), background)
    flat.paste(fitted, (0, 0), fitted.split()[-1])
    return flat


def pixels_of(image, device, dtype) -> torch.Tensor:
    """``[1, 3, H, W]`` in 0…1, which is what the tower is read at."""
    pixels = pil_to_pixels(image.convert("RGB"), channels=3)
    return (pixels * 0.5 + 0.5).unsqueeze(0).to(device=device, dtype=dtype)


def tokens_of(one: Pass, latents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The rows a stage reads and the positions they sit on, in the order its rope was fitted."""
    if one.dense:
        return one.unfold(latents), grid_positions(latents.shape[-1], latents.device)
    return one.unfold(latents), one.slat.coords[:, 1:]


def grid_positions(resolution: int, device) -> torch.Tensor:
    axis = torch.arange(resolution, device=device)
    return torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)


__all__ = ["BACKGROUND", "CROP_PAD", "PASSES", "REFERENCE_SIDE", "STRUCTURE_SHIFT",
           "TIMESTEP_SCALE", "Craft", "Pixal3DModel", "View", "framed", "grid_positions",
           "normal_ladder", "pixels_of", "simple_ladder", "tokens_of"]

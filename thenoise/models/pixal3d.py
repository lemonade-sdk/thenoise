"""Pixal3D: one picture to one textured shape, in a cascade of passes."""
from __future__ import annotations

import logging
from dataclasses import dataclass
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
from thenoise.dit.pixal3d.keys import PIXAL_SIGNATURE, stages_in
from thenoise.dit.pixal3d.slat import Slat
from thenoise.dit.pixal3d.sparse import lattice_plan, routing_blocked
from thenoise.mesh.extract import Mesh
from thenoise.mesh.knobs import Knob, SHARED
from thenoise.jobs import stepping
from thenoise.models.base import Conditioning, DiffusionModel, VISION_REF_METHOD
from thenoise.models.mesh_base import MeshModel
from thenoise.models.config import EncodePromptArgs, MeshSamplingParams
from thenoise.samplers import Step, create_sampler, sigma_steps
from thenoise.utils.loader import parameter_dtype
from thenoise.utils.image_tensor import pil_to_pixels
from thenoise.utils.math import time_shift
from thenoise.vae.trellis2 import (load_trellis2_shape_vae, load_trellis2_structure_vae,
                                   load_trellis2_texture_vae)

logger = logging.getLogger(__name__)

TIMESTEP_SCALE = 1000.0

REFERENCE_SIDE = 1024
CROP_PAD = 1.1
BACKGROUND = (0, 0, 0)

STRUCTURE_SHIFT = 5.0
MODEL_SHIFT = 3.0

PASSES = ("structure", "shape512", "shape", "texture")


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
        """The unconditional read: the reference zeroes the prefix and the projected picture,
        so guidance measures a run with no image in it at all."""
        return _Running(pass_=self.pass_, context=torch.zeros_like(self.context),
                        projection=torch.zeros_like(self.projection),
                        guidance=self.guidance, concat=self.concat)


class Pixal3DModel(MeshModel):
    name = "pixal3d"

    REQUIRED_COMPONENTS = ("vae",)
    COMPONENT_ROLES = ("texture_vae", "image_encoder")
    REF_METHODS = (VISION_REF_METHOD,)
    CAPABILITIES = {**MeshModel.CAPABILITIES, "mesh": {"i2d": True, "t2d": False}}
    SIGNATURE = PIXAL_SIGNATURE
    ATTENTION_METHODS = (*DiffusionModel.ATTENTION_METHODS, "optimized")

    DEFAULT_PREFS = {
        **MeshModel.DEFAULT_PREFS,
        "steps": CASCADE_STEPS,
        "guidance_scale": 7.5,
        "triangles": 0.25,
        "holes": 0.05,
        "detail": 0,
    }

    MESH_KNOBS = {
        **SHARED,
        "detail": Knob("Surface detail", 0, REFINED_GRID * VOXELS_PER_LATENT,
                       "each rung is eight times the read of the one below, and 0 runs no "
                       "refine pass at all", whole=True,
                       step=VOXELS_PER_LATENT, block="surface", stage="sampling",
                       relative=False,
                       rungs=(("off", 0), (None, 512), (None, 1024), (None, 1536))),
    }

    #: Where the detail dial's 0 lands. A lattice cut is already the structure it sampled,
    #: so reducing one at all is throwing the shape away; the figure is the reference's own,
    #: which decimates a 22 M triangle cascade to something a person can open.
    TRIANGLE_FLOOR = 200_000

    def triangle_budget(self, cut: int, fraction: float) -> int:
        """The dial read between the floor and the cut, geometrically.

        A cascade spans decades between its two ends, so a linear dial would spend its
        whole travel on the coarse one and never reach the fine.
        """
        if fraction >= 1.0:
            return 0
        floor = min(self.TRIANGLE_FLOOR, cut)
        return round(floor * (cut / floor) ** fraction)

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
        present = stages_in(header)
        missing = [one for one in PASSES if one not in present]
        if missing:
            raise ValueError(f"{config.dit_path} carries {', '.join(present) or 'no'} of the "
                             f"{', '.join(PASSES)} stages the cascade runs")
        texture = self._component(config, "texture_vae")
        encoder = self._component(config, "image_encoder")
        logger.info("Loading Pixal3D cascade from %s", header.path)
        self.stages: Dict[str, Pixal3DStage] = {}
        for stage in PASSES:
            self.stages[stage] = load_pixal3d_stage(header, stage, target, config.dtype)
        logger.info("Loading its structure VAE and shape codec from %s", config.vae_path)
        self.structure = load_trellis2_structure_vae(config.vae_path, target, config.dtype)
        self.shape_vae = load_trellis2_shape_vae(config.vae_path, target, config.dtype)
        logger.info("Loading its texture codec from %s", texture)
        self.texture_vae = load_trellis2_texture_vae(texture, target, config.dtype)
        logger.info("Loading its picture encoder (DINOv3) from %s", encoder)
        self.conditioner = load_pixal3d_conditioner(encoder, target, config.dtype)
        # One pass at a time, so everything a sampling stage touches is one memory component.
        self.memory.register("dit", torch.nn.ModuleList(
            [*self.stages.values(), self.structure]))
        self.memory.register("codec", torch.nn.ModuleList([self.shape_vae, self.texture_vae]))
        self.memory.register("conditioner", self.conditioner)
        self.running: Optional[_Running] = None
        logger.info("Pixal3D cascade ready on %s (%s)", config.device, config.dtype)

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
        volume, shape, texture = latents, None, None
        for name in run:
            token.check()
            one = self._started(name, volume if name in ("structure", "shape512") else shape,
                                steps[name], detail)
            solved = self._run_pass(one, view, shape if name == "texture" else None,
                                    params.seed, token, progress)
            if one.dense:
                volume = solved
            elif name == "texture":
                texture = one.with_latents(solved).slat_now()
            else:
                shape = one.with_latents(solved).slat_now()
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
        world, batch = positions(one)
        context, projection = self.conditioner.condition(view.seen, one.stage, world, camera(),
                                                         view.image, batch=batch)
        want = self.stages[one.stage].params
        if context.shape[-1] != want.cond_channels or projection.shape[-1] != want.proj_channels:
            raise ValueError(f"the {one.stage} stage wants {want.cond_channels} conditioning "
                             f"channels and {want.proj_channels} projected ones, the conditioner "
                             f"brought {context.shape[-1]} and {projection.shape[-1]}")
        guidance = STAGE_GUIDANCE[one.stage]
        self.running = _Running(pass_=one, context=context, projection=projection,
                                guidance=guidance,
                                concat=None if shape is None else one.unfold(shape.feats))
        sampler = create_sampler(self.pref("sampler"), self)
        ladder = self._schedule(one.steps, self.shift(one), PASS_LADDER[one.stage])
        solved = sampler.sample(one.latents, ladder,
                                Conditioning(cond=view, null=None), guidance.cfg, seed,
                                desc=one.stage,
                                step_callback=stepping(token, progress, one.stage, 0,
                                                       one.steps))
        return solved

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

    def attention_routing_blocked(self):
        return routing_blocked(self.device, self.dtype,
                               self.stages["structure"].params.head_dim)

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
                       concat=None if concat is None else concat.to(want),
                       plan=lattice_plan(tokens=rows.shape[1], sigma=float(t),
                                         method=self.pref("attention"), device=rows.device,
                                         dtype=want, width=stage.params.head_dim))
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

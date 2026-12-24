"""Single-model runtime: loads exactly one DiffusionModel at a time, detected from the
DiT checkpoint, swapping (unload + GC) on reload. The VAE and encoder match the model.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

from thenoise.errors import ModelReloadNeeded
from thenoise import multigpu
from thenoise.inference import inference, inference_lock
from thenoise.mesh.options import field_schema
from thenoise.store.recipes import Recipe, wire_options
from thenoise.utils.optimizations import KVCACHE
from thenoise.utils.device import release_device_memory

logger = logging.getLogger(__name__)

#: ``/health.model_state``: what a caller sees while a swap works, and either side of it.
STATE_EMPTY = "empty"
STATE_DOWNLOADING = "downloading"
STATE_LOADING = "loading"
STATE_READY = "ready"


@dataclass
class Settings:
    """Runtime knobs, all passed on the CLI (bf16 is fixed for this engine)."""
    device: str = "cuda"      # ROCm torch aliases cuda -> hip
    offload_device: str = "cpu"   # the compute device itself keeps every weight set
    host: str = "127.0.0.1"
    port: int = 8000
    upscaler_dir: str = ""     # directory of pixel-domain upscaler models
    controlmap_dir: str = ""  # directory of control-map checkpoints
    lora_dir: str = ""        # directory of LoRA checkpoints
    devices: str = ""         # "cuda:0,cuda:1": stack GPUs for one model (multigpu.py)
    placement: str = ""       # "dit=split,text_encoder=cuda:1" (default: multigpu.default_placement)
    recipe_dir: tuple[str, ...] = ()  # --recipe-dir, in the order given
    store_dir: str = ""       # --store-dir, the hub cache a recipe's files come from

    def __post_init__(self) -> None:
        from .store.hub import pool_dir   # pulls in huggingface_hub: not at module scope

        for name, pool in (("controlmap_dir", "controlmaps"),
                           ("upscaler_dir", "upscalers"),
                           ("lora_dir", "loras")):
            if not getattr(self, name):
                setattr(self, name, str(pool_dir(pool, self.store_dir)))


@dataclass
class ModelPaths:
    """The checkpoints one load reads, each named by path."""
    dit_path: str
    vae_path: str = ""
    text_encoder_path: str = ""
    dit_low_path: str = ""
    #: Component checkpoints by role: ``"audio_vae"``, ``"upscaler"``,
    #: ``"text_projection"``. Which roles a model reads is the adapter's; a role left
    #: out is looked for in the files that were given.
    extra_paths: dict[str, str] = field(default_factory=dict)

    @property
    def dit_paths(self) -> dict[str, str]:
        """The DiT files by role; what a role means is the adapter's, not ours."""
        if self.dit_low_path:
            return {"": self.dit_path, "low": self.dit_low_path}
        return {"": self.dit_path}

    def path_of(self, role: str) -> str:
        """The file for ``role``: its ``<role>_path`` attribute, else ``extra_paths[role]``."""
        return getattr(self, f"{role}_path", "") or self.extra_paths.get(role, "")


class NotLoadedError(RuntimeError):
    """Raised when no model is loaded."""


@dataclass(frozen=True)
class Loaded:
    """What is resident, and what it was loaded from.

    One record so a swap cannot leave the replaced model's identity behind, the same
    reasoning as ``medium`` reading the model. ``recipe`` is ``None`` for a load whose
    files were named by path, which is a fact a client needs rather than an absence.
    """

    engine: str
    paths: ModelPaths
    recipe: Optional[Recipe] = None


class Runtime:
    def __init__(self, settings):
        from .controlmap.manager import ControlMapManager
        from .controlmap_controller import ControlMapController
        from .upscale.pixel import PixelUpscalerManager
        from .upscale_controller import PixelUpscaleController

        self._settings = settings
        # Refused here, before anything loads. With --devices the first is the compute device.
        self._stack_spec = multigpu.parse_stack(settings.devices, settings.placement)
        self._device = str(self._stack_spec.primary or settings.device)
        self._spreads: dict[str, multigpu.Spread] = {}
        self._loaded: Optional[Loaded] = None
        self._model: Any = None
        self._phase: Optional[str] = None
        self._store: Any = None
        # Shared pixel-domain upscaler pool (model-free, server-level).
        self._pixel_upscalers = PixelUpscalerManager(
            upscaler_dir=settings.upscaler_dir, device=self._device
        )
        self._upscaler = PixelUpscaleController(self._pixel_upscalers)
        # Control-map checkpoints: model-free too, and independent of the upscalers.
        self._controlmaps = ControlMapManager(
            device=self._device, controlmap_dir=settings.controlmap_dir,
            store_dir=settings.store_dir,
        )
        self._controlmap = ControlMapController(self._controlmaps)
        self._pipeline = None

    def load(self, paths: ModelPaths, recipe=None) -> None:
        """Make one model resident. ``recipe`` is the one ``paths`` came from, if any."""
        from .models import resolve
        from .models.config import ModelConfig
        from .mediums import controller_for
        # The catalog parse is the header the adapter and the loader go on to use, so a
        # checkpoint is opened once however many parts of a load want its geometry.
        header = resolve(paths.dit_path)
        cls = header.model_cls
        name = cls.name
        # Model declares its components.
        missing = [component.replace("_", "-") for component in cls.REQUIRED_COMPONENTS
                   if not paths.path_of(component)]
        if missing:
            raise ValueError(f"{name} needs --{' and --'.join(missing)}")

        config = ModelConfig(
            dit_paths=paths.dit_paths,
            headers={"": header},
            vae_path=paths.vae_path,
            text_encoder_path=paths.text_encoder_path,
            device=self._device,
            offload_device=self._settings.offload_device,
            lora_dir=self._settings.lora_dir or None,
            extra_paths=paths.extra_paths,
        )
        # A component file the adapter has no role for is refused, not left out quietly.
        unwanted = sorted(set(paths.extra_paths) - set(cls.COMPONENT_ROLES))
        if unwanted:
            raise ValueError(f"{name} has no use for --"
                             + ", --".join(role.replace("_", "-") for role in unwanted))
        cls.validate_paths(config.all_headers())
        dit_roles: list[str] = []
        # Without several --devices or a --place a load is exactly what it was.
        if len(self._stack_spec.devices) > 1 or self._stack_spec.placement:
            dit_roles = [f"dit_{role}" if role else "dit"
                         for role in cls.dit_roles(config.all_headers())]
            multigpu.check_dit_placement(self._stack_spec, dit_roles)
            roles = set(dit_roles) | {"vae", "text_encoder"} | set(cls.COMPONENT_ROLES)
            unknown = sorted(set(self._stack_spec.placement) - roles)
            if unknown:
                raise ValueError("--place: model has no component " + ", ".join(unknown))

        # Everything above is a refusal waiting to happen, and it runs before anything is
        # torn down: a recipe this engine cannot serve leaves the resident model alone.
        with inference_lock:
            self._unload()  # swap: only one model resident at a time
            logger.info("Loading model '%s'", name)
            with inference(), multigpu.on_primary(self._stack_spec):
                model = cls(config=config)
                self._stack(model, dit_roles)
            self._model = model
            self._loaded = Loaded(engine=name, paths=paths, recipe=recipe)
            # Every medium gets a controller, so `run` — the lock, the rebuild-and-retry of
            # a model that reports itself unfit — is one path whatever was loaded.
            self._pipeline = controller_for(model, self._pixel_upscalers)

    def _stack(self, model, dit_roles) -> None:
        """Spread ``model`` over ``--devices`` and move what ``--place`` names."""
        spec = self._stack_spec
        # Place what was told; measure only when there are several devices to measure.
        plan = dict(spec.placement)
        if len(spec.devices) > 1:
            names = model.memory.component_names()
            sizes = {n: model.memory.weight_bytes(n) for n in names}
            room = multigpu.device_room(model.memory, spec.devices)
            if (spec.auto and not plan
                    and multigpu.fits_one(dit_roles, spec.primary, sizes, room)):
                logger.info("%s fits on %s: not split", type(model).__name__, spec.primary)
                return
            plan = {**multigpu.default_placement(
                dit_roles, names, spec.devices, sizes=sizes, room=room,
                placed=spec.placement, caps=spec.caps), **plan}
        if not plan:
            return
        logger.info("stacking %s over %s: %s", type(model).__name__,
                    ", ".join(map(str, spec.devices)), plan)
        self._spreads = multigpu.apply(model, spec, plan)
        if any(plan.get(role) == "split" for role in dit_roles):
            # Cache buffers belong to the primary device, not each split block's
            # device: the instance simply stops shipping the optimization, which
            # answers auto runs, refusals and ``/health`` all at once.
            prefs = dict(model.DEFAULT_PREFS)
            prefs["optimizations"] = tuple(
                one for one in prefs.get("optimizations", ()) if one != KVCACHE)
            model.DEFAULT_PREFS = prefs

    def reload(self) -> None:
        """Rebuild the loaded model from its checkpoints, which clears an unfit state."""
        if self._loaded is None:
            raise NotLoadedError("no model loaded")
        self.load(self._loaded.paths, self._loaded.recipe)

    def unload(self) -> None:
        """Put down whatever is resident, so another model can take its place.

        Idempotent, and under the inference lock: queued behind a generation rather than
        pulling the memory out from under it.
        """
        with inference_lock:
            self._unload()

    @contextmanager
    def phase(self, name: str):
        """What a swap is doing while it does it, for ``/health.model_state``.

        A phase wins over ``ready``, so a caller watching a swap sees the download rather
        than the model that is about to be replaced.
        """
        self._phase, was = name, self._phase
        try:
            yield
        finally:
            self._phase = was

    def run(self, action):
        """``action(pipeline)``; again against a rebuilt model if it reports itself unfit.
        The action gets the controller, which a rebuild replaces.

        Under the inference lock throughout: a request keeps the model alive until it
        returns, so only a rebuild inside the lock gets its memory back.
        """
        with inference_lock, multigpu.on_primary(self._stack_spec):
            if self._pipeline is None:
                raise NotLoadedError("no model loaded")

            attempted = self._model
            try:
                return action(self.pipeline)
            except ModelReloadNeeded as needed:
                reason = str(needed)

            # Out of the handler, whose frames hold the old model. A changed instance
            # means somebody else already rebuilt it.
            stale = self._model is attempted
            attempted = None
            if stale:
                logger.warning("%s: rebuilding a model that reported itself unfit: %s",
                               self._loaded.engine, reason)
                self.reload()
            return action(self.pipeline)

    def _unload(self) -> None:
        if self._loaded is None:
            return
        logger.info("Unloading model '%s'", self._loaded.engine)
        self._pipeline = None
        self._model.unload()  # drops the references the instance itself holds
        self._model = None
        self._loaded = None
        for spread in self._spreads.values():
            spread.remove()
        self._spreads = {}
        release_device_memory(self._device)
        for dev in self._stack_spec.devices[1:]:
            release_device_memory(str(dev))

    @property
    def device(self) -> str:
        """The compute device: ``--devices``' first, else ``--device``."""
        return self._device

    @property
    def model(self) -> Any:
        if self._model is None:
            raise NotLoadedError("no model loaded")
        return self._model

    @property
    def pipeline(self):
        """The pipeline controller (None until a model is loaded)."""
        return self._pipeline

    @property
    def medium(self) -> Optional[str]:
        """Read off the model, so a swap cannot leave the replaced model's medium behind."""
        return None if self._model is None else self._model.MEDIUM

    @property
    def pixel_upscalers(self):
        """The shared pixel-domain upscaler pool (available without a model)."""
        return self._pixel_upscalers

    @property
    def upscaler(self):
        """Standalone pixel upscale controller (model-free, always available)."""
        return self._upscaler

    @property
    def controlmaps(self):
        """The control-map pool (available without a model)."""
        return self._controlmaps

    @property
    def controlmap(self):
        """Standalone control-map controller (model-free, always available)."""
        return self._controlmap

    @property
    def engine(self) -> Optional[str]:
        """The adapter the resident model is, or ``None``: what ``model_name`` asks without
        refusing when nothing is loaded."""
        return None if self._loaded is None else self._loaded.engine

    @property
    def model_name(self) -> str:
        if self._loaded is None:
            raise NotLoadedError("no model loaded")
        return self._loaded.engine

    def available(self) -> list[str]:
        return [self._loaded.engine] if self._loaded else []

    def installed_loras(self) -> list[str]:
        """The installed LoRA file stems (available without a model): the pool
        directory is config, not model state — what a resident model adds is
        the roles a LoRA can be given to."""
        from .utils.model_dir import list_safetensors

        return list_safetensors(self._settings.lora_dir)

    @property
    def state(self) -> str:
        """``ready``, ``empty``, or the phase of a swap in flight."""
        return self._phase or (STATE_READY if self._loaded else STATE_EMPTY)

    @property
    def recipe(self) -> Optional[Recipe]:
        """The recipe the resident model came from; ``None`` when flags named the files."""
        return None if self._loaded is None else self._loaded.recipe

    @property
    def store(self):
        """The recipes this server may load, and the store their checkpoints come from."""
        from .store.manager import Store

        if self._store is None:
            self._store = Store(self._settings.recipe_dir, self._settings.store_dir)
        return self._store

    def model_capabilities(self) -> dict:
        """What the loaded model can serve, as ``/health`` reports it (empty if none).

        The adapter's ``CAPABILITIES`` plus ``ref_methods``, which lives on the class
        as :attr:`DiffusionModel.REF_METHODS` because it describes a request field
        rather than a feature switch, and ``upscale``, which is asked of the adapter
        because a pass can depend on a component this runtime did or did not load.
        """
        if self._model is None:
            return {}
        capabilities = {**self._model.CAPABILITIES,
                        "upscale": self._model.upscale_capability(),
                        "ref_methods": list(self._model.REF_METHODS),
                        "optimizations_supported":
                            list(self._model.optimizations_supported()),
                        "optimizations_default":
                            list(self._model.default_prefs["optimizations"])}

        if self._model.MEDIUM == "mesh":
            capabilities["mesh_fields"] = field_schema(self._model.MESH_FIELDS,
                                                       self._model.default_prefs)
        return capabilities

    def model_pixel_channels(self) -> int:
        """The loaded model's pixel width (3 = RGB, 4 = RGBA); 3 with no model."""
        if self._model is None:
            return 3
        return getattr(self._model, "pixel_channels", 3)

    def model_defaults(self) -> dict:
        """The recipe's own option values, in the names a request sends them.

        Reported for a form to prefill and never read by the engine: an unset request
        field still resolves through ``pref()`` — request, checkpoint marker, model
        default. Empty for a load whose files were named by path, which has no recipe to
        have opinions about.
        """
        recipe = self.recipe
        return wire_options(recipe.options) if recipe else {}

    def postprocess_options(self) -> type:
        """The options class behind ``GET /postprocess``: a shape's finish filters, or the
        pixel filters every other medium decodes into."""
        if self._model is None:
            from .postprocess.options import PostprocessOptions
            return PostprocessOptions
        from .mediums import tail_options

        return tail_options(self.medium)

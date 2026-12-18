"""The engine contract every adapter shares: the preferences and capabilities a model is
asked for, where its weights live, and how one denoise pass runs. ``PixelModel``, in
``thenoise.models.pixel_base``, derives further for a latent that decodes to pixels.
"""
from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Iterable, List, Optional, Tuple

import torch

from thenoise.dit.kvcache import KVCache
from thenoise.memory import MemoryManager
from thenoise.models.lora_support import LoRASupport
from thenoise.utils.device_patches import apply_device_patches
from thenoise.utils.c2s import C2SSupport, C2SView
from thenoise.utils.attention import (
    int8_attention_for,
    resolve_attention_kernels,
)
from thenoise.utils.optimizations import (
    DEFAULT_OPTIMIZATIONS,
    INT8_ATTENTION,
    KVCACHE,
    SPARSE_ATTENTION,
    allowed,
    checked,
    set_run,
)
from thenoise.utils.dynamo import apply_recompile_limit
from thenoise.models.config import EncodePromptArgs, ModelConfig, SamplingParams
from thenoise.utils.image_tensor import ReferenceSizing, flatten_alpha
from thenoise.samplers import Step, schedule_sigmas, sigma_at

if TYPE_CHECKING:  # pragma: no cover - only for annotations
    from PIL import Image
from thenoise.utils.checkpoint import checkpoint_bytes, detect_checkpoint_prefs
from thenoise.utils.lora_roles import DEFAULT_LORA_ROLE
from thenoise.utils.safetensors import Header, Signature

logger = logging.getLogger(__name__)

#: Models that have already said out loud that a requested shift left their release ladder.
_off_release_warned: set[str] = set()


@dataclass
class Conditioning:
    """Bundle of (un)conditional embeddings produced by ``encode_prompt``.

    ``null``/``null_mask`` are ``None`` when guidance is off.
    """

    cond: torch.Tensor
    cond_mask: Optional[torch.Tensor] = None
    null: Optional[torch.Tensor] = None
    null_mask: Optional[torch.Tensor] = None


#: How a reference picture enters a run. The latent paths append VAE-encoded tokens
#: (``index_timestep_zero`` conditions them at timestep zero, which is what makes their
#: K/V step-invariant and cacheable); ``vision`` is the conditioner's own tower, so no
#: VAE stage, no reference latent, and nothing survives pixel for pixel.
LATENT_REF_METHODS = ("index", "index_timestep_zero")
VISION_REF_METHOD = "vision"


class DiffusionModel(LoRASupport, ABC):
    """Base class for model adapters. Subclasses must set ``name``."""

    name: str = ""

    #: What this adapter produces; ``thenoise.mediums`` maps it to a controller and routes.
    MEDIUM: ClassVar[str] = "image"

    #: Required components; ``()`` when embedded.
    REQUIRED_COMPONENTS: ClassVar[Tuple[str, ...]] = ("vae", "text_encoder")

    #: Components a release may ship as their own file, so a request can name one. A
    #: role outside this set is refused before anything loads.
    COMPONENT_ROLES: ClassVar[Tuple[str, ...]] = ()

    #: Model defaults behind ``pref``; an adapter merges the entries it differs on.
    DEFAULT_PREFS: ClassVar[Dict[str, Any]] = {
        "optimizations": DEFAULT_OPTIMIZATIONS,
        "steps": 28,
        # CFG scale; <= 1.0 disables the unconditional forward.
        "guidance_scale": 0.0,
        "sampler": "er_sde",
        "sigmas": None,
        # The shift the model's own ladder is walked at, and the declaration a request's
        # ``flow_shift`` overrules. ``None`` means no single shift describes the ladder:
        # a published grid, a uniform grid, or a derivation from the canvas.
        "flow_shift": None,
    }

    #: Features ``/health`` reports verbatim; a medium nests its own under its name.
    CAPABILITIES: ClassVar[Dict[str, Any]] = {}

    #: How this model can use a reference picture, best first; empty means none.
    REF_METHODS: ClassVar[Tuple[str, ...]] = ()

    #: Created by ``start_kv_caches``, dropped by ``end_kv_caches``.
    _kv_caches: Optional[Dict[str, KVCache]] = None

    #: Preferences implied by the loaded checkpoint's markers; set per instance.
    checkpoint_prefs: Dict[str, Any] = {}

    #: Which end of the sequence the KV cache freezes: ``"suffix"`` or ``"prefix"``.
    KV_CACHED_SLICE: ClassVar[str] = "suffix"

    #: The tensor names that make a checkpoint this adapter's DiT. The same declaration
    #: answers the catalog's ``detect`` and the loader's geometry read, so a file cannot
    #: be claimed by a loader that would then fail to build it. An adapter whose claim
    #: is not a plain name test — a depth window, a substring, a family its sibling also
    #: claims — overrides :meth:`detect` instead.
    SIGNATURE: ClassVar[Signature] = Signature("")

    @classmethod
    def detect(cls, header: Header) -> bool:
        """Whether this file is this model's DiT, as :attr:`SIGNATURE` states it."""
        return header.identifies(cls.SIGNATURE)

    @classmethod
    def dit_roles(cls, checkpoints: dict[str, Header]) -> dict[str, Header]:
        """The DiT files among the roles a request named.

        The runtime hands over every role it was given, and a role in
        :attr:`COMPONENT_ROLES` is a codec or a projection rather than a transformer, so
        saying anything about DiT files means looking past those.
        """
        return {role: header for role, header in checkpoints.items()
                if role not in cls.COMPONENT_ROLES}

    @classmethod
    def validate_paths(cls, checkpoints: dict[str, Header]) -> None:
        """Reject a set of DiT files this model cannot use, before anything loads.

        Every role the request named arrives as a parsed header, so an extra file is
        identified here rather than discovered halfway through its load. Adapters that
        need more than the primary checkpoint override this; the role names are theirs,
        so the runtime never has to know them.
        """
        if len(cls.dit_roles(checkpoints)) > 1:
            raise ValueError(f"{cls.name} takes one DiT checkpoint")

    @classmethod
    def require_same_model(cls, checkpoints: dict[str, Header]) -> None:
        """Refuse an extra DiT file this adapter would not have claimed on its own."""
        for role, header in cls.dit_roles(checkpoints).items():
            if role and not cls.detect(header):
                raise ValueError(
                    f"{header.path} does not match the {cls.SIGNATURE.name} signature: "
                    "every DiT file one model loads has to be that model's")

    def __init__(self, *, config: ModelConfig):
        self.device = config.device
        self.offload_device = config.offload_device
        self.dtype = config.dtype
        self.dit_paths = config.dit_paths
        self.dit_path = config.dit_path
        self.vae_path = config.vae_path
        self.text_encoder_path = config.text_encoder_path
        self.lora_dir = config.lora_dir

        #: The primary DiT's header, read once for the whole load: geometry, markers
        #: and the weight load all ask the same parsed copy.
        self.header = config.header()
        self.checkpoint_prefs = detect_checkpoint_prefs(self.header)

        # Subclasses register ``dit`` / ``vae`` / ``text_encoder`` for staging by name.
        self.memory = MemoryManager(self.device, self.offload_device)

        apply_recompile_limit()
        apply_device_patches(self.device)
        # A compiled block chooses its attention kernel but must not probe for one -- the
        # trace follows the device read and fails. This writes the answer once per device
        # while nothing is tracing; a block that finds nothing written takes the exact path.
        resolve_attention_kernels(self.device)

        # Cached LoRA factors, for clean switching between requests.
        self._init_lora_state()

    # ------------------------------------------------------------ preferences
    @property
    def default_prefs(self) -> Dict[str, Any]:
        """What an unset request field falls back to.

        The class defaults with the loaded checkpoint's markers on top. A model that
        ships several releases behind one adapter layers its per-release table between
        the two — markers still win, because a checkpoint's own hint outranks a default
        for the family it was released under.
        """
        return {**self.DEFAULT_PREFS, **self.checkpoint_prefs}

    def pref(self, name: str, request_value: Any = None) -> Any:
        """Resolve a generation preference: request > checkpoint marker > model default.

        ``request_value`` is what the API/CLI carried, or ``None`` when the user did
        not ask — that is how "auto" is represented on the wire.
        """
        defaults = self.default_prefs
        if name not in defaults:
            raise KeyError(f"unknown preference {name!r}; known: {sorted(defaults)}")
        if request_value is not None:
            value, source = request_value, "request"
        else:
            value = defaults[name]
            source = ("checkpoint" if name in self.checkpoint_prefs else "model default")
        logger.debug("%s = %s (%s)", name, value, source)
        return value

    # ------------------------------------------------------------ capabilities
    def capability(self, name: str) -> Any:
        """Value for capability ``name`` (see ``CAPABILITIES``).

        Raises ``KeyError`` on an unlisted name.
        """
        if name not in self.CAPABILITIES:
            raise KeyError(f"unknown capability {name!r}; known: {sorted(self.CAPABILITIES)}")
        return self.CAPABILITIES[name]

    def upscale_capability(self) -> Any:
        """The latent pass this model can run now, or ``False``.

        Computed rather than listed in :attr:`CAPABILITIES` because a pass can depend on a
        component read after the base constructor has run, and on the checkpoint being
        there at all.
        """
        return False

    # ------------------------------------------------------------ devices
    def _load_target(self, path: str) -> str:
        """The device to build the weights at ``path`` on, the manager's decision.

        The file's own bytes are the hint: a component that owns a file reads all of it.
        """
        return str(self.memory.device_for(checkpoint_bytes(str(path))))

    # ------------------------------------------------------------ teardown
    def unload(self) -> None:
        """Drop whatever this instance holds that would outlive it.

        The runtime calls it before releasing the device on a swap. Doing nothing is the
        answer for an adapter whose weights are only reachable through itself; a codec's
        feature cache or residency bookkeeping is not, and clears itself here.
        """

    # ------------------------------------------------------------------ hooks
    @abstractmethod
    def encode_prompt(self, args: EncodePromptArgs) -> "Conditioning":
        """Tokenize + encode prompt (and negative) into RAW conditioning.

        Text-encoder only. ``fuse_text`` turns the result into the model-internal
        conditioning, with the DiT resident.
        """

    def fuse_text(self, cond: "Conditioning") -> "Conditioning":
        """Raw conditioning -> model-internal conditioning, with the DiT resident."""
        return cond

    @abstractmethod
    def init_latents(self, params: SamplingParams) -> torch.Tensor:
        """Seed the canonical 4D latent ``[B, C, H//8, W//8]``."""

    def prepare_latent(
        self,
        latents: torch.Tensor,
        cond: Conditioning,
        params: SamplingParams,
        ref: Optional[torch.Tensor] = None,
        ref_method: str = "index",
    ) -> torch.Tensor:
        """Canonical -> model-internal latent. Runs ONCE before the loop.

        ``ref``/``ref_method`` are only passed in the edit path.
        """
        return latents

    # ------------------------------------------------------------ schedule
    def ladder_shift(self, params: SamplingParams) -> Optional[float]:
        """The shift the ladder being walked is at.

        Params built without a spec in front of them answer this model's own declaration.
        """
        return self.pref("flow_shift", params.flow_shift)

    def ladder_mu(self, params: SamplingParams) -> Optional[float]:
        """:meth:`ladder_shift` answered in μ, for the ladders built in that form.

        The wire's field is linear and the two forms are one curve, so the conversion
        happens here and nowhere else.
        """
        shift = self.ladder_shift(params)
        return None if shift is None else math.log(shift)

    def warn_off_release_ladder(self, shift: float, walked: str) -> None:
        """One sentence, once per model, that a requested shift left the release's ladder.

        For a model whose own ladder has no shift in it, where honouring the knob means
        walking something the checkpoint was not distilled for.
        """
        if self.name in _off_release_warned:
            return
        _off_release_warned.add(self.name)
        logger.warning("%s: flow_shift=%g walks %s, not the ladder this model was "
                       "released on", self.name, shift, walked)

    @abstractmethod
    def schedule(self, params: SamplingParams) -> list[Step]:
        """Build the model's denoising schedule (one ``Step`` per iteration)."""

    def c2s_support(self) -> Optional[C2SSupport]:
        """This model's coarse-schedule stance: a spectrum and floors fitted on
        its own latents, or ``None`` — which serves a C2S request dense, loudly.
        """
        return None

    def c2s_fit_frame(self, latents: torch.Tensor) -> torch.Tensor:
        """The field the C2S spectrum is measured in: the latent as the walk
        holds it, which is what the coarse transition resamples. The canonical
        latent by default; a model whose loop frame applies an affine to it
        returns the transformed tensor here — ``A`` read off the wrong frame
        misleads, ``beta`` does not.
        """
        return latents

    def c2s_view(self, params: SamplingParams) -> Optional[C2SView]:
        """The bridge for a walk tensor that hides its grid — a token-packed
        frame gives ``C2SView``; ``None`` means the latent carries its grid in
        its shape, which is the common case. Grid-derived state is rebuilt in
        :meth:`on_c2s_grid`, which fires whether or not there is a view.
        """
        return None

    def on_c2s_grid(self, grid: tuple[int, ...], x: torch.Tensor) -> None:
        """The coarse plan moved to ``grid``; ``x`` is the walk tensor resampled
        onto it. Called before the step that consumes them.

        A model whose ``prepare_latent`` stashed anything derived from the grid
        — rope tables, token ids, K/V buffers sized to the old sequence —
        rebuilds it here, from the state prepare cached and (for a trunk that
        projects the latent into its sequence) ``x``. The base does nothing:
        a model that recomputes per step, or never moves off the target grid,
        has nothing to invalidate.
        """
        return None

    def begin_sampling(self, schedule: list[Step]) -> None:
        """Called once per denoise pass with the schedule the solver is about to run.

        ``schedule()`` builds a model's *own* grid, but the pipeline may substitute an
        explicit sigma grid and the refine runs a short one of its own: this is where a
        kernel that needs the whole grid — a flow-map DiT embeds the timestep each step
        jumps to — learns the one it will actually be stepped through. The base records
        it as :attr:`_run_sigmas`; an override that replaces this must call
        ``super()``, or :meth:`percent_to_sigma` loses the ladder it reads.
        """
        self._run_sigmas = schedule_sigmas(schedule)

    #: The grid of the pass :meth:`begin_sampling` started; empty before the first one.
    _run_sigmas: Tuple[float, ...] = ()

    @abstractmethod
    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        """One DiT forward (+ CFG) returning the velocity in internal form."""

    def finalize_latent(
        self,
        latents: torch.Tensor,
        params: SamplingParams,
    ) -> torch.Tensor:
        """Model-internal -> canonical 4D latent. Runs ONCE after the loop."""
        return latents

    def percent_to_sigma(self, percent: float) -> float:
        """A fraction of the pass (``0`` = its first step, ``1`` = clean) as a sigma.

        Interpolated on :attr:`_run_sigmas` rather than mapped through an adapter's own
        shift, because the pass may not be walking that ladder: a request's grid, a
        distilled checkpoint's resample and a cleaning pass's short tail each move it.
        """
        grid = self._run_sigmas
        if not grid:
            raise ValueError(f"{self.name}: percent_to_sigma needs begin_sampling's schedule")
        if percent <= 0.0:
            return grid[0]
        if percent >= 1.0:
            return grid[-1]
        return sigma_at(grid, 1.0 - percent)

    # ------------------------------------------------------------ references
    #: Fitted before anything encodes it; the pipeline caches on this struct, so stay pure.
    REFERENCE_SIZING: ClassVar[ReferenceSizing] = ReferenceSizing()

    def prepare_reference(self, image: Image.Image) -> Image.Image:
        """Fit one reference picture, for a VAE latent or a conditioner's pixels."""
        return self.REFERENCE_SIZING.apply(image)

    def conditioned_images(self, args: EncodePromptArgs) -> List[Image.Image]:
        """``args.image``, single or several, as a conditioner that reads pictures
        wants them: RGB, and fitted the way this model fits any reference.

        The alpha is composited because a vision tower takes three channels; the fit is
        the one in :meth:`prepare_reference`, so a model shows its conditioner the same
        pixels it would hand its VAE.
        """
        if args.image is None:
            return []
        images = args.image if isinstance(args.image, list) else [args.image]
        return [flatten_alpha(self.prepare_reference(image)) for image in images]

    # ------------------------------------------------------- reference KV cache
    def start_kv_caches(
        self,
        cacheable: bool,
        has_uncond: bool,
    ) -> None:
        """Create this run's K/V caches, one per conditioning branch.

        Call in ``prepare_latent``. The branches can have different token counts, so
        they cannot share buffers; the uncond cache exists only under CFG. Whether the
        model ships a cache at all was answered when the request resolved; what is
        settled here is what *this run* offers — no step-invariant slice
        (``cacheable``) and the permission goes untaken, never refusing the run.
        """
        if not (KVCACHE in allowed() and cacheable
                and self.optimization_blocked(KVCACHE) is None):
            self._kv_caches = None
            return
        caches = {"cond": KVCache("cond", self.KV_CACHED_SLICE)}
        if has_uncond:
            caches["uncond"] = KVCache("uncond", self.KV_CACHED_SLICE)
        self._kv_caches = caches

    def kv_cache(self, branch: str) -> Optional[KVCache]:
        """The cache of one conditioning branch (``cond`` / ``uncond``), else ``None``."""
        return None if self._kv_caches is None else self._kv_caches.get(branch)

    def refill_kv_caches(self) -> None:
        """Forget this run's cached K/V so the next forward refills them.

        A coarse-to-fine jump rewrites the whole sequence: the buffers are
        sized for the old grid and their frozen slice would be read as stale
        tokens (or trip the capacity check when the grid grows). Refilling
        costs no extra forward — the step landing on the new grid recomputes
        every token's K/V anyway, and only the reuse waits for the stage's
        second step. The frozen slice's values are grid-independent, so this
        is bookkeeping, not information loss.
        """
        for cache in (self._kv_caches or {}).values():
            cache.clear()

    def end_kv_caches(self) -> None:
        """Drop the run's caches. Call in ``finalize_latent``, before the decode."""
        self._kv_caches = None

    # ------------------------------------------------------- LoRA-able components
    #: Names this model can answer beyond the ones it permits: a request may
    #: permit them, an unset run does not take them. The next rung belongs to
    #: hardware: a name the maintainer validates moves into ``DEFAULT_PREFS``.
    EXTRA_OPTIMIZATIONS: Tuple[str, ...] = ()

    def optimizations_offered(self) -> Tuple[str, ...]:
        """Every name this model can answer, permitted or not."""
        return tuple(self.default_prefs["optimizations"]) + self.EXTRA_OPTIMIZATIONS

    def optimizations_supported(self) -> Tuple[str, ...]:
        """The optimization names this model answers on its hardware: what it
        offers, minus what ``optimization_blocked`` refuses.
        """
        return tuple(one for one in self.optimizations_offered()
                     if self.optimization_blocked(one) is None)

    def optimization_blocked(self, name: str) -> Optional[str]:
        """Why ``name`` is not on offer here, as one sentence; ``None`` when it is."""
        if name not in self.optimizations_offered():
            answered = ", ".join(self.optimizations_supported()) or "nothing"
            return f"{self.name} does not ship {name!r}; it answers {answered}"
        if name == INT8_ATTENTION and int8_attention_for(self.device) is None:
            return (f"{self.name} cannot run {name!r} here: no quantized "
                    f"attention kernel on {self.device}")
        if name == SPARSE_ATTENTION:
            blocked = self.sparse_routing_blocked()
            if blocked is not None:
                return f"{self.name} cannot run {name!r} here: {blocked}"
        return None

    def sparse_routing_blocked(self) -> Optional[str]:
        """Why this box cannot run block-sparse routing, ``None`` when it can."""
        return f"{self.name} has no block-sparse attention"

    def resolve_optimizations(self, requested: Optional[Iterable[str]]) -> Tuple[str, ...]:
        """The optimizations this run takes, installed as the run's policy.

        ``None`` takes the model's defaults unchecked; an explicit list replaces them
        wholesale and must be answered for.
        """
        if requested is None:
            permitted = tuple(self.default_prefs["optimizations"])
        else:
            permitted = checked(requested)
            for one in permitted:
                blocked = self.optimization_blocked(one)
                if blocked is not None:
                    raise ValueError(blocked)
        logger.debug("optimizations = %s (%s)", permitted or "none",
                     "model default" if requested is None else "request")
        set_run(permitted)
        return permitted

    def lora_components(self) -> dict[str, torch.nn.Module]:
        """This model's LoRA-able components, by the role a request names them with.

        The keys are the roles `switch_loras` accepts and the wire may name, so a model
        with a second component adds an entry here rather than a second list to keep in
        step. The name is the one the component is registered for residency under.
        """
        return {DEFAULT_LORA_ROLE: self.dit}

__all__ = ["DiffusionModel", "Conditioning"]

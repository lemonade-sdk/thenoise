from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, ClassVar, List, Optional, Sequence, Tuple

import torch

from thenoise.models.base import DiffusionModel
from thenoise.models.config import ModelConfig
from thenoise.upscale import LatentUpscaler, UpscalerSpec

if TYPE_CHECKING:  # pragma: no cover - only for annotations
    from PIL import Image


class PixelModel(DiffusionModel):
    """Base class for adapters whose output is an image, or frames of one."""

    DEFAULT_PREFS = {**DiffusionModel.DEFAULT_PREFS,
                     "width": 1024,
                     "height": 1024,
                     "ref_method": "index"}

    CAPABILITIES = {**DiffusionModel.CAPABILITIES,
                    "image": {"t2i": True, "i2i": False}}

    #: The latent pass this model can run, or ``None``.
    LATENT_UPSCALE: ClassVar[Optional[UpscalerSpec]] = None

    def __init__(self, *, config: ModelConfig):
        super().__init__(config=config)
        self._upscaler: Optional[LatentUpscaler] = None

    # ------------------------------------------------------------ size
    def resolve_size(self, width: int, height: int) -> tuple[int, int]:
        """Return the effective (width, height). Override to round/validate."""
        return width, height

    #: Area an edit is sampled at when the request names no size.
    EDIT_DEFAULT_AREA: ClassVar[int] = 1024 * 1024

    def default_edit_size(self, width: int, height: int) -> Tuple[int, int]:
        """The result size of an edit that names none, for a ``width`` x ``height`` reference.

        The reference's aspect ratio at :data:`EDIT_DEFAULT_AREA`; ``resolve_size`` still
        rounds the answer onto this model's latent cell. Override it when a model was
        trained at particular sizes rather than at any size.
        """
        scale = (self.EDIT_DEFAULT_AREA / (width * height)) ** 0.5
        return round(width * scale), round(height * scale)

    def size_from_reference(self, width: int | None, height: int | None,
                            reference) -> tuple[int, int]:
        """What a request named, or the reference's size when it named neither.

        `default_edit_size` is what turns the reference into this model's answer.
        ``reference`` is a decoded image, or the ``(width, height)`` a file's header
        stated -- which is all a run needs from a reference that only names a size.
        """
        if width is None and height is None:
            return self.default_edit_size(*(reference.size if hasattr(reference, "size")
                                            else reference))
        return width, height

    # ------------------------------------------------------------ editing
    def fit_references(self, images: List[Image.Image],
                       target: Tuple[int, int]) -> List[Image.Image]:
        """Every reference of one edit, fitted for :meth:`encode_reference`.

        ``target`` is the size of the result. The default hands each image to
        :meth:`prepare_reference` and ignores it, because a reference normally keeps the
        shape it arrived in; a model whose edit lines up with its lone reference pixel
        for pixel overrides this to put that reference on the canvas's own grid.
        """
        return [self.prepare_reference(img) for img in images]

    def guide_fit(self, target: Tuple[int, int]
                  ) -> Callable[[Image.Image], Image.Image]:
        """One frame of a reference condition, fitted for :meth:`encode_references`: a
        model may be generous here about what it is only asked to resemble. Per frame, so
        they can be fitted as they are read.
        """
        def fit(image: Image.Image) -> Image.Image:
            return self.fit_references([image], target)[0]
        return fit

    def encode_sound(self, pcm, sample_rate=None) -> torch.Tensor:
        """A reference's sound as a latent.

        A model with no audio codec has nothing to put one in, and a trunk that has the
        codec but no condition rows for it says so when the packing is built.
        """
        raise ValueError(
            f"{self.name} has no audio codec: a reference's sound needs condition rows "
            "in the trunk's audio stream")

    def encode_reference(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode input pixels (``[C,H,W]`` in [-1, 1]) into the canonical latent."""
        raise NotImplementedError(f"{self.name} does not support reference editing")

    def encode_references(self, pixels: list[torch.Tensor],
                          frames: int = 1) -> list[torch.Tensor]:
        """The latents a run conditions on, one per condition, unless the model takes
        its reference some other way.

        An entry is a fitted picture ``[C,H,W]`` or the frames of a reference clip
        ``[C,T,H,W]``. `frames` is the temporal extent the run spans. A model whose
        reference is one latent for a whole clip has to override this rather than be
        handed per-frame latents, because the codec is causal: the later latent frames of
        a clip are not the first one repeated -- and one that cannot says so here, because
        a reference clip arrives through the same field as a picture and has no other way
        to be refused.
        """
        for one in pixels:
            if one.ndim != 3:
                raise ValueError(
                    f"{self.name} puts one picture in each latent: a reference clip "
                    "needs a codec that takes a clip's frames into one latent")
        return [self.encode_reference(image) for image in pixels]

    def pack_reference_latent(
        self,
        latents: torch.Tensor,
        method: str = "index",
        ref_index: int = 1,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Canonical reference latent -> model-internal (tokens, ids).

        ``ref_index`` is the 1-based position among the reference images.
        """
        return None

    # ------------------------------------------------------- latent upscaler
    def upscale_capability(self) -> Any:
        """The pass on offer, whether an unstated request gets it, or ``False``.

        A list of passes, because a temporal pass beside a spatial one is the shape this
        grows into and a client reading a list needs no notice when that happens: a bare
        `true` could not tell a trained 2x transcoder from a lossy round trip through the
        model's own codec. A share is answered here at the model's own default run, the
        only run it answers about.
        """
        spec = self.latent_pass()
        return False if spec is None else {
            "default": spec.default,
            "passes": [spec.as_pass(spec.refine.resolved(self.pref("steps"))).describe()],
        }

    def get_upscaler(self) -> LatentUpscaler:
        """This model's latent transform, built once on first use (under the lock), and
        registered with the memory manager in the same breath."""
        if self._upscaler is None:
            spec = self.latent_spec()
            built = spec.build(self)
            # Nothing else notices the two halves agreeing: a declared role with no module
            # behind it is a stage holding a name, weights no stage names are evictable.
            if set(built.components) != set(spec.roles):
                raise ValueError(
                    f"{spec.strategy} declares roles {sorted(spec.roles)} and built "
                    f"{sorted(built.components)}")
            for role, module in built.components.items():
                self.memory.register(role, module)
            self._upscaler = built
        return self._upscaler

    def renoise(self, latents: torch.Tensor, sigma: float, generator,
                params) -> torch.Tensor:
        """A clean latent, put back to the level a cleaning starts from.

        ``params`` is the canvas ``latents`` sits on, which is the pass's rather than the one
        the run sampled — the state the model steps on has not crossed over yet. One affine
        over the whole latent is what a model whose latent is one thing wants; one that
        carries streams with different schedules needs that canvas to know which rows are
        which, and re-noising a stream the pass means to hold still asks the trunk to
        rebuild it.
        """
        return (sigma * torch.randn_like(latents, generator=generator)
                + (1.0 - sigma) * latents)

    def enter_refine(self, latents: torch.Tensor, cond, params,
                     frames: Sequence[torch.Tensor] = ()) -> torch.Tensor:
        """Cross into the cleaning pass: the canonical latent becomes whatever this model
        steps on internally. A still has no use for ``frames``."""
        return self.prepare_latent(latents, cond, params)

    def exit_refine(self, latents: torch.Tensor, params) -> torch.Tensor:
        """The other way back, once the cleaning is done."""
        return self.finalize_latent(latents, params)

    def latent_pass(self) -> Optional[UpscalerSpec]:
        """The pass this model can run right now: its declaration, unless the pass needs a
        component the request left out. What every planner and every capability answer
        reads, so a pass that cannot run is never offered nor defaulted on.
        """
        return self.LATENT_UPSCALE

    def latent_spec(self) -> UpscalerSpec:
        """The declared pass. Absence is this one value, so the refusal says which model
        declared nothing.
        """
        spec = self.latent_pass()
        if spec is None:
            raise NotImplementedError(f"{self.name} has no latent upscaler")
        return spec

    # ------------------------------------------------------------ pixel format
    @property
    def pixel_channels(self) -> int:
        """Pixel channels this model's VAE consumes and emits (3 = RGB, 4 = RGBA)."""
        return getattr(getattr(self, "vae", None), "pixel_channels", 3)

    # ------------------------------------------------------------ decode
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Shared VAE decode — the final generation step.

        Canonical 4D latent -> pixels ``[C, H, W]`` in [-1, 1] as an fp32 GPU tensor.
        """
        dev = torch.device(self.device)
        pixels = self.vae.decode_to_pixels(latents.to(dev, dtype=self.vae.dtype))
        if pixels.ndim == 5:  # [B, C, 1, H, W] -> [B, C, H, W]
            pixels = pixels.squeeze(2)
        pixels = pixels.to(torch.float32)
        return pixels[0]  # [C, H, W] in [-1, 1]


def expect_latent_width(dit_channels: int, codec_channels: int,
                        *, also: Sequence[int] = ()) -> None:
    """Refuse a codec whose latent this DiT cannot read: they arrive as two files.

    ``also`` lists the widths that pair as well, for a model that widens its trunk on
    purpose — Wan 2.2's I2V takes a reference concatenated onto the noise, and a codec
    and a transformer from two different releases otherwise meet only in an error about
    tensor shapes, halfway into a run.
    """
    if dit_channels in (codec_channels, *also):
        return
    pairs = f"{codec_channels} channels"
    if also:
        pairs += (", or " + " or ".join(str(width) for width in also)
                  + " for a reference concatenated onto the noise")
    raise ValueError(
        f"the --vae codec writes a {codec_channels}-channel latent, which this DiT "
        f"cannot read: it denoises a {dit_channels}-channel one. The two pair at {pairs}.")


__all__ = ["PixelModel", "expect_latent_width"]

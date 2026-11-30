"""What the picture says to each Pixal3D stage."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from thenoise.utils.loader import parameter_dtype
from thenoise.utils.safetensors import Header, as_header

from .naf import NAF, load_pixal3d_naf
from .project import Camera, StageMaps, condition_on
from .vision import load_pixal3d_vision, preprocess, VisionTower

logger = logging.getLogger(__name__)

STAGE_VIEW: Dict[str, Tuple[int, Optional[int]]] = {
    "structure": (512, None),
    "shape512": (512, 512),
    "shape": (1024, 512),
    "texture": (1024, 1024),
}

SIDES = (512, 1024)


@dataclass(frozen=True)
class Seen:
    """The tower's answer at each side: tokens to attend to, grids to project."""

    globals: Dict[int, torch.Tensor]
    patches: Dict[int, torch.Tensor]

    def at(self, side: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.globals[side], self.patches[side]


class Pixal3DConditioner(nn.Module):
    """The DINOv3 tower, its NAF head, and the routing between the two and a stage."""

    compute_dtype = torch.float32

    def __init__(self, tower: VisionTower, head: Optional[NAF] = None) -> None:
        super().__init__()
        self.tower = tower
        self.head = head

    @property
    def dtype(self) -> torch.dtype:
        return parameter_dtype(self.tower)

    def see(self, image: torch.Tensor, sides: Sequence[int] = SIDES) -> Seen:
        """``[B, 3, H, W]`` in 0…1, framed square, read at each side."""
        globals_, patches = {}, {}
        for side in sides:
            # The reference resamples with Lanczos, which torch has no kernel for.
            resized = F.interpolate(image, size=(side, side), mode="bicubic", antialias=True)
            with torch.no_grad():
                every, grid = self.tower(preprocess(resized.to(self.dtype)))
            globals_[side], patches[side] = every, grid
        return Seen(globals=globals_, patches=patches)

    def maps(self, seen: Seen, stage: str, image: torch.Tensor) -> StageMaps:
        """What one stage projects, made per stage: a 1024² map of 1024 channels is 4 GiB."""
        if stage not in STAGE_VIEW:
            raise ValueError(f"no view recorded for stage {stage!r}; there are "
                             f"{', '.join(sorted(STAGE_VIEW))}")
        side, target = STAGE_VIEW[stage]
        patches = seen.patches[side]
        if target is None:
            return StageMaps(patches=patches, upsampled=None, image_resolution=side)
        if self.head is None:
            raise ValueError(f"stage {stage!r} needs the NAF-upsampled half of its projection "
                             f"features and this conditioner has no head")
        source = resized_side(image, target)
        return StageMaps(patches=patches,
                         upsampled=self.head(resized(image, source, source), patches,
                                              (target, target)),
                         image_resolution=side)

    def condition(self, seen: Seen, stage: str, world: torch.Tensor, camera: Camera,
                  image: torch.Tensor, batch: Optional[torch.Tensor] = None,
                  views: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """The tokens to attend to, and the features projected onto each position.

        The context is three thirds wide: the picture's own tokens, the pooled feature
        repeated over them, and a third that is always zero because the release ships no
        text projector.
        """
        view = seen.patches[STAGE_VIEW[stage][0]].flatten(2).transpose(1, 2)
        pooled = view.mean(dim=1, keepdim=True).expand(-1, view.shape[1], -1)
        context = torch.cat([view, pooled, torch.zeros_like(view)], dim=-1)
        projection = condition_on(self.maps(seen, stage, image), world, camera, batch=batch,
                                  views=views)
        return context, projection


def unconditioned(context: torch.Tensor) -> torch.Tensor:
    """The context with only the picture's own tokens blanked.

    That is the whole of the reference's negative pass, and it is why a negative prompt
    changes nothing here: the pooled feature, which carries the picture, survives.
    """
    third = context.shape[-1] // 3
    return torch.cat([torch.zeros_like(context[..., :third]), context[..., third:]], dim=-1)


def resized_side(image: torch.Tensor, target: int) -> int:
    """The side the picture is resampled to, never below what the head must produce."""
    return max(target, min(image.shape[-1], image.shape[-2]))


def resized(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if (image.shape[-2], image.shape[-1]) == (height, width):
        return image
    return F.interpolate(image, size=(height, width), mode="bicubic", antialias=True)


def load_pixal3d_conditioner(checkpoint: Union[str, Header], device,
                             dtype: Optional[torch.dtype] = None) -> Pixal3DConditioner:
    """Tower and head from one file; a headless file still conditions the structure stage."""
    path = as_header(checkpoint).path
    tower = load_pixal3d_vision(checkpoint, device, dtype)
    shapes = as_header(checkpoint).shapes
    head = None
    if any(key.startswith("naf.") for key in shapes):
        head = load_pixal3d_naf(checkpoint, device, dtype)
    else:
        logger.warning("%s carries no NAF head: the shape and texture stages cannot be "
                       "conditioned from it", path)
    return Pixal3DConditioner(tower=tower, head=head)


__all__ = ["SIDES", "STAGE_VIEW", "Pixal3DConditioner", "Seen", "load_pixal3d_conditioner",
           "resized", "resized_side"]

"""The latent-upscaler interface.

A ``LatentUpscaler`` owns *everything* that happens to a latent between the DiT
and the next DiT pass in the upscale-and-refine path: the format conversions the
upscaler network needs, the network itself, and the upscale factor.

The contract: input and output are the *canonical* 4D latent ``[B, C, H, W]`` —
the VAE's own latent format — and the output is the input at ``scale`` times the
spatial resolution, in the same space.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping

import torch

#: The role a latent pass's own network is registered under, whichever strategy built it.
UPSCALER_ROLE = "upscaler"


class LatentUpscaler(ABC):
    """Latent-domain upscaler: canonical latent in, canonical latent out."""

    scale: int

    #: The modules this transform owns, keyed by the roles its strategy declares. The model
    #: registers them at build time: a pass builds its weights inside the stage that runs
    #: them, and bytes the manager has never heard of can be neither evicted nor counted
    #: against a later stage's room. Empty when it runs through the model's own VAE.
    components: Mapping[str, torch.nn.Module] = {}

    @abstractmethod
    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        """Upscale the canonical latent ``[B, C, H, W]`` to ``[B, C, s*H, s*W]``."""
        ...


__all__ = ["LatentUpscaler", "UPSCALER_ROLE"]

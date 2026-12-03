"""The SesquiLSR latent upscaler strategy.

``SesquiLSRUpscaler`` is the ``LatentUpscaler`` built on the vendored SesquiLSR
network (``sesqui_net.SesquiLSRNet``). It is constructed from a *latent format
name* and owns the whole latent-domain transform: canonical latent -> the raw VAE
space Sesqui was trained on -> upscale -> canonical latent again.

Usage:
    upscaler = SesquiLSRUpscaler("wan21", device="cuda", dtype=torch.bfloat16)
    z_up = upscaler(z)   # canonical [B,C,H,W] -> canonical [B,C,2H,2W]
"""
from __future__ import annotations

import logging
from typing import Union

import torch

from .base import UPSCALER_ROLE, LatentUpscaler
from .inference_adaptors import (
    LatentFormatAdaptor,
    make_flux,
    make_flux2,
    make_wan21,
)
from .sesqui_net import SesquiLSRNet
from thenoise.inference import freeze
from thenoise.utils.loader import load_module_state
from thenoise.utils.safetensors import load_safetensors, upscale_weight_path

logger = logging.getLogger(__name__)

# Latent format name -> (adaptor factory, weight filename, raw-VAE channel count).
# A format must be added here together with its upscaler weights before it can
# be selected.
_UPSCALER_FORMATS = {
    "wan21": (make_wan21, "upscaler_Wan21.safetensors", 16),
    "flux":  (make_flux,  "upscaler_flux.safetensors", 16),
    "flux2": (make_flux2, "upscaler_flux2.safetensors", 32),
    # "sdxl":     (make_sdxl,     "upscaler_sdxl.safetensors", 4),  # not yet committed
    # "ideogram4":(make_ideogram4, "upscaler_ideogram4.safetensors", 32),  # not yet committed
}


def _load_net(
    format_name: str,
    device: Union[str, torch.device],
    dtype: torch.dtype,
) -> tuple[SesquiLSRNet, LatentFormatAdaptor]:
    """Load the Sesqui network + adaptor pair for ``format_name``."""
    entry = _UPSCALER_FORMATS.get(format_name)
    if entry is None:
        raise ValueError(
            f"unknown latent format '{format_name}'; no upscaler weights "
            f"available. Known formats: {sorted(_UPSCALER_FORMATS)}"
        )
    make_adaptor, filename, channels = entry
    adaptor = make_adaptor()

    path = upscale_weight_path(filename)
    logger.info("Loading Sesqui latent upscaler from %s", path)
    state_dict = load_safetensors(path, device=device)

    net = SesquiLSRNet(in_channels=channels)
    load_module_state(net, state_dict, path, what="Sesqui latent upscaler")
    net.to(device=device, dtype=dtype)
    freeze(net)

    logger.info("Latent upscaler ready on %s (%s)", device, dtype)
    return net, adaptor


class SesquiLSRUpscaler(LatentUpscaler):
    """SesquiLSR latent upscale: canonical latent in, canonical latent out.

    The network runs in the model's dtype; the adaptor's mean/std/scale arithmetic
    runs in fp32 (the vendored adaptors upcast).
    """

    # Fixed by the architecture: the reassembly head pixel-shuffles 2x.
    scale = 2

    def __init__(
        self,
        format_name: str,
        *,
        device: Union[str, torch.device],
        dtype: torch.dtype,
    ):
        self.device = device
        self.dtype = dtype
        self.format = format_name
        self.net, self.adaptor = _load_net(format_name, device=device, dtype=dtype)
        self.components = {UPSCALER_ROLE: self.net}

    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        """Upscale the canonical latent ``scale``x, staying in canonical space."""
        z = latents.to(device=self.device, dtype=self.dtype)
        scale = self.scale

        # Adaptor math in fp32; the network runs in the model dtype.
        raw = self.adaptor.to_vae_latent(z).to(self.dtype)
        h, w = z.shape[-2:]
        target = self.adaptor.vae_target_size((scale * h, scale * w))
        raw_up = self.net(raw, target)
        z_up = self.adaptor.from_vae_latent(raw_up.float()).to(self.dtype)

        return z_up


__all__ = ["SesquiLSRUpscaler"]

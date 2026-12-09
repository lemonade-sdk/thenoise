"""Latent-format adaptors for Sesqui inference.

A ``LatentFormatAdaptor`` converts between a pipeline's external latent space
(what the diffusion model passes around) and the canonical raw VAE latent space
that Sesqui upscalers operate on.

Copied and trimmed from https://github.com/LoganBooker/SesquiLSR (MIT).
"""

# Copyright (c) 2025 LoganBooker. Licensed under the MIT License.
# Source: https://github.com/LoganBooker/SesquiLSR
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


# ── Patchify helpers (shared by Flux2-family formats) ─────────────────────


def _patchify(z: Tensor) -> Tensor:
    """32ch -> 128ch via 2x2 spatial packing."""
    B, C, H, W = z.shape
    return (
        z.float()
        .reshape(B, C, H // 2, 2, W // 2, 2)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(B, C * 4, H // 2, W // 2)
    )


def _unpatchify(z: Tensor) -> Tensor:
    """128ch -> 32ch via 2x2 spatial unpacking."""
    B, C, H, W = z.shape
    return (
        z.float()
        .reshape(B, C // 4, 2, 2, H, W)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(B, C // 4, H * 2, W * 2)
    )


class LatentFormatAdaptor:
    """Convert between an external pipeline's latent and VAE latent.

    ``spatial_scale`` is the multiplier from external to VAE-latent coordinates:
    the Flux2-family formats use ``2`` (their raw latent is 2x larger spatially),
    all others ``1``.
    """

    def __init__(self, external_channels: int, spatial_scale: int = 1):
        self.external_channels = external_channels
        self.spatial_scale = spatial_scale

    def to_vae_latent(self, z: Tensor) -> Tensor:
        """External/pipeline latent -> raw VAE latent."""
        return z.float()

    def from_vae_latent(self, z: Tensor) -> Tensor:
        """Raw VAE latent -> external/pipeline latent."""
        return z

    def vae_target_size(self, target_size: tuple[int, int]) -> tuple[int, int]:
        """Target size in external coords -> VAE-latent coords."""
        h, w = target_size
        s = self.spatial_scale
        return (h * s, w * s) if s != 1 else target_size


# ── Constructors ──────────────────────────────────────────────────────────


def make_wan21(
    latents_mean: Tensor | None = None,
    latents_std: Tensor | None = None,
) -> LatentFormatAdaptor:
    """Wan21 / Anima / QwenImage — per-channel z-score: ``(VAE_raw - mean) / std``."""
    if latents_mean is None:
        latents_mean = torch.tensor([
            -0.7571, -0.7089, -0.9113,  0.1075, -0.1745,  0.9653, -0.1517,  1.5508,
             0.4134, -0.0715,  0.5517, -0.3632, -0.1922, -0.9497,  0.2503, -0.2921,
        ])
    if latents_std is None:
        latents_std = torch.tensor([
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
        ])
    return _ZScoreAdaptor(external_channels=16, mean=latents_mean, std=latents_std)


def make_sdxl() -> LatentFormatAdaptor:
    """SDXL - 4ch VAE latent with 0.13025 scaling."""
    return _AffineAdaptor(external_channels=4, scale=0.13025, shift=0.0)


def make_flux() -> LatentFormatAdaptor:
    """Flux / Z-Image Turbo / Lumina - 16ch VAE latent with shift/scale."""
    return _AffineAdaptor(external_channels=16, scale=0.3611, shift=0.1159)


def make_flux2(
    running_mean: Tensor | None = None,
    running_var: Tensor | None = None,
    eps: float = 1e-4,
) -> LatentFormatAdaptor:
    """Flux2 - 32ch raw VAE <-> 128ch patched + BN pipeline latent.

    The BN statistics are the official Flux2 VAE's.
    """
    if running_mean is None:
        running_mean = torch.tensor([
            -0.06762, -0.07152, -0.07534, -0.07449,  0.02228,  0.01800,  0.01420,  0.01836,
            -0.00006, -0.00625, -0.00021, -0.00314, -0.02720, -0.02811, -0.02765, -0.02903,
            -0.07689, -0.06717, -0.09019, -0.08921,  0.01684,  0.01521,  0.00790,  0.00858,
             0.00835,  0.00154,  0.00026, -0.00428, -0.04388, -0.04190, -0.04378, -0.04315,
            -0.01025, -0.01319, -0.00662, -0.00477, -0.03106, -0.03055, -0.02790, -0.01795,
             0.00302,  0.00150,  0.01259,  0.01447,  0.03472,  0.03377,  0.03366,  0.02830,
             0.00198,  0.00473,  0.00465,  0.00496,  0.01227,  0.00810,  0.00806,  0.01458,
             0.06811,  0.06790,  0.07665,  0.07319, -0.04621, -0.04739, -0.03919, -0.05109,
            -0.05278, -0.04774, -0.04700, -0.05172, -0.03171, -0.03163, -0.03447, -0.02826,
             0.05097,  0.04450,  0.05781,  0.04580, -0.04116, -0.04583, -0.04874, -0.04674,
            -0.00884, -0.01063, -0.00881, -0.00461, -0.03758, -0.04322, -0.04357, -0.04989,
             0.01185,  0.01664,  0.02028,  0.02790,  0.01127,  0.01290,  0.00156,  0.00716,
            -0.01180, -0.00184, -0.01414, -0.00537, -0.00910, -0.01380, -0.01447, -0.01870,
             0.03225,  0.03050,  0.02587,  0.02996,  0.05400,  0.06144,  0.04954,  0.05899,
            -0.05108, -0.06033, -0.04778, -0.05240, -0.02268, -0.02742, -0.01537, -0.02546,
            -0.05721, -0.05648, -0.05176, -0.04956,  0.01159,  0.00542,  0.01630,  0.01038,
        ])
    if running_var is None:
        running_var = torch.tensor([
            3.25021,  3.16341,  3.19243,  3.18137,  3.13891,  3.09414,  3.10118,  3.05509,
            3.00518,  3.01795,  3.00676,  3.00764,  3.46902,  3.43252,  3.47023,  3.45539,
            3.09498,  3.07138,  3.08192,  3.09134,  3.01471,  3.02746,  3.01199,  3.02529,
            3.00746,  2.97413,  3.02488,  2.99405,  3.08042,  3.06691,  3.08315,  3.05815,
            3.40362,  3.40553,  3.44087,  3.43550,  3.32671,  3.17300,  3.18745,  3.22017,
            3.25698,  3.19532,  3.13096,  3.12421,  3.16203,  3.12096,  3.21296,  3.18538,
            3.09027,  3.03003,  3.05658,  3.01625,  3.22585,  3.23913,  3.21108,  3.21309,
            3.16103,  3.14950,  3.14238,  3.15017,  3.07164,  3.04400,  3.11775,  3.06079,
            3.15937,  3.13995,  3.17299,  3.17302,  3.29846,  3.24451,  3.24831,  3.25173,
            3.07203,  3.00360,  3.08447,  3.05619,  3.10095,  3.06496,  3.12614,  3.10201,
            3.12051,  3.07826,  3.17810,  3.14189,  3.20242,  3.23967,  3.19097,  3.15400,
            3.10219,  3.10638,  3.08341,  3.08930,  3.16211,  3.12266,  3.17199,  3.16812,
            2.95874,  2.91292,  2.98084,  2.92094,  3.16569,  3.08972,  3.06321,  3.04655,
            3.09284,  3.06227,  3.07098,  3.01419,  3.10315,  3.08778,  3.04287,  3.03801,
            3.06550,  3.10085,  3.10954,  3.10174,  2.97687,  2.93585,  2.99999,  2.96735,
            3.12007,  3.10587,  3.13934,  3.12008,  3.04748,  3.04194,  3.08653,  3.07292,
        ])
    return _Flux2BNAdaptor(running_mean=running_mean, running_var=running_var, eps=eps)


# ── Internal implementations ──────────────────────────────────────────────


class _AffineAdaptor(LatentFormatAdaptor):
    """Affine latent format (SDXL, Flux): model latent = ``(raw - shift) * scale``."""

    def __init__(self, external_channels: int, scale: float, shift: float):
        super().__init__(external_channels=external_channels)
        self.scale = scale
        self.shift = shift

    def to_vae_latent(self, z: Tensor) -> Tensor:
        return z.float() / self.scale + self.shift

    def from_vae_latent(self, z: Tensor) -> Tensor:
        return (z.float() - self.shift) * self.scale


class _ZScoreAdaptor(LatentFormatAdaptor):
    """Per-channel z-score latent format: pipeline latent = ``(VAE_raw - mean) / std``."""

    def __init__(self, external_channels: int, mean: Tensor, std: Tensor):
        super().__init__(external_channels=external_channels)
        self.mean = mean.clone().view(1, -1, 1, 1)
        self.std = std.clone().view(1, -1, 1, 1)

    def _cast(self, z: Tensor) -> tuple[Tensor, Tensor]:
        d = z.device
        return (
            self.mean.to(dtype=z.dtype, device=d),
            self.std.to(dtype=z.dtype, device=d),
        )

    def to_vae_latent(self, z: Tensor) -> Tensor:
        m, s = self._cast(z)
        return z.float() * s + m

    def from_vae_latent(self, z: Tensor) -> Tensor:
        m, s = self._cast(z)
        return (z.float() - m) / s


class _Flux2BNAdaptor(LatentFormatAdaptor):
    """Flux2: 32ch raw VAE <-> 128ch patched + BN-normalized pipeline."""

    def __init__(self, running_mean: Tensor, running_var: Tensor, eps: float = 1e-4):
        super().__init__(external_channels=128, spatial_scale=2)
        self.bn_mean = running_mean.clone().float().view(1, -1, 1, 1)
        self.bn_var = running_var.clone().float().view(1, -1, 1, 1)
        self.bn_eps = eps

    def to_vae_latent(self, z: Tensor) -> Tensor:
        # Undo the BatchNorm: x * sqrt(var) + mean
        var = self.bn_var.to(dtype=z.dtype, device=z.device)
        mean = self.bn_mean.to(dtype=z.dtype, device=z.device)
        z = z.float() * torch.sqrt(var + self.bn_eps) + mean
        return _unpatchify(z)

    def from_vae_latent(self, z: Tensor) -> Tensor:
        z = _patchify(z)
        var = self.bn_var.to(dtype=z.dtype, device=z.device)
        mean = self.bn_mean.to(dtype=z.dtype, device=z.device)
        return F.batch_norm(
            z,
            running_mean=mean.squeeze(),
            running_var=var.squeeze(),
            momentum=0.0,
            eps=self.bn_eps,
        )


__all__ = [
    "LatentFormatAdaptor",
    "make_wan21",
    "make_sdxl",
    "make_flux",
    "make_flux2",
]

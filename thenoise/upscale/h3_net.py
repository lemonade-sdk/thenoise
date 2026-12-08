"""The MiniMax H3 latent resizer, 2D backbone.

A port of ``minimax_h3_latent_upscaler_2d_conv_v1`` (LBH-123-AI/Minimax_h3_latent_Upscaler):
24-channel H3 video latents in and out, a per-frame 2D conv backbone conditioned on the
scale it is asked for, and two shared temporal convolutions interleaved through it. The
resizer takes a target latent size rather than a factor and keeps the frame count, so one
call answers ``T`` unchanged with ``H`` and ``W`` wherever the pass wants them.

Three things about these weights are not visible in a tensor shape:

* The latent is normalised a *second* time here with the codec's own statistics. The
  canonical H3 latent is already ``(z - mean) / std``; these weights were trained on top
  of that, so skipping it is not a harmless simplification.
* The scale conditioning is a Fourier code of the raw ratio, with no factor of π. With π,
  ratios an even integer apart land on multiples of π, where every sine is 0 and every
  cosine ±1 — 2x and 4x become the same code.
* ``temporal_every`` is how the two temporal blocks are interleaved into the conv blocks.
  The checkpoint carries no trace of it, so it is stated here.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from thenoise.inference import freeze
from thenoise.utils.loader import load_module_state
from thenoise.utils.safetensors import load_safetensors
from thenoise.vae.h3 import LATENTS_MEAN, LATENTS_STD

logger = logging.getLogger(__name__)

#: Sharpness of the pass: 1 is the most faithful to the draft, 6 the sharpest. Pinned
#: because a latent pass has nowhere to carry a knob across the wire yet.
TIER = 1

#: Latent frames per chunk of a long clip. The temporal convolutions are local in time,
#: so a chunk taken with :func:`chunk_overlap` real frames either side answers what the
#: whole clip would have, frame for frame.
CHUNK_FRAMES = 32


def normalization(channels: int) -> nn.GroupNorm:
    """GroupNorm over 32 groups, or over the channels themselves when there are fewer."""
    return nn.GroupNorm(min(32, channels), channels)


def chunk_overlap(temporal_blocks: int, blocks: int, every: int, kernel: int) -> int:
    """Latent frames a chunk needs either side to be computed exactly.

    A chunk boundary standing where a convolution would otherwise have had real neighbours
    fills them with zeros instead, and that is a seam which flickers: the context is the
    temporal receptive field of the whole pass, not of one kernel.
    """
    applications = temporal_blocks * -(-blocks // every)
    return max(kernel // 2, 1) * max(applications, 1)


@dataclass(frozen=True)
class H3ResizerGeometry:
    """The architecture, read off the state dict."""

    in_channels: int
    channels: int
    blocks: int
    embed_dim: int
    frequencies: int
    tier_dim: int
    temporal_kernel: int
    temporal_blocks: int
    #: Interleaving of the temporal blocks into the conv blocks, which the file cannot say.
    temporal_every: int = 2

    @classmethod
    def of(cls, state_dict: dict) -> "H3ResizerGeometry":
        """The shape of these weights, or a refusal naming what is not supported.

        A backbone we cannot build has to be refused rather than built narrower: the
        modules nobody made keep their random initialisation, and the pass then answers
        plausible-looking noise for a checkpoint it claims to have read.
        """
        if not any(key.startswith("resizer.") for key in state_dict):
            raise ValueError("no resizer.* keys: this is not the MiniMax H3 2D latent "
                             "resizer (the 3D net is a different backbone)")
        for feature, named in (
                ("resizer.learned_up.", "a learned PixelShuffle upsampler"),
                ("resizer.post_up.", "a post-upsample refinement stack"),
                ("temporal_blocks.0.branches.", "multi-scale temporal convolutions"),
                (".se.fc.", "squeeze-excitation blocks")):
            if any(feature in key for key in state_dict):
                raise ValueError(
                    f"this resizer carries {named}, which is not built here; the released "
                    "2D video checkpoint carries none, so ask for that one")

        conv_in = state_dict["resizer.conv_in.weight"]
        conv_out = state_dict["resizer.conv_out.weight"]
        if conv_in.shape[1] != conv_out.shape[0]:
            raise ValueError(
                f"this resizer reads {conv_in.shape[1]} channels and writes "
                f"{conv_out.shape[0]}: a coordinate-plane input is not built here")
        if any(key.startswith("resizer.in_blocks.") and key.endswith(".dw.weight")
               for key in state_dict):
            raise ValueError("this resizer interleaves large-kernel blocks, which are "
                             "not built here")

        embed = state_dict["resizer.embed.linear.0.weight"]
        # 4F: sin and cos of each of the two ratios. The released weights are 96 wide,
        # which is 4*16 plus a 32-wide sharpness code; 64 is that code with no tier.
        width = int(embed.shape[1])
        frequencies, tier_dim = (16, 32) if width == 96 else (width // 4, 0)

        temporal = state_dict.get("temporal_blocks.0.dwconv.weight")
        if temporal is None:
            raise ValueError("this resizer has no temporal blocks, so it is not the video "
                             "release — and a still's latent is not its domain")

        return cls(
            in_channels=int(conv_out.shape[0]),
            channels=int(conv_in.shape[0]),
            blocks=max(int(key.split(".")[2]) for key in state_dict
                       if key.startswith("resizer.in_blocks.")) + 1,
            embed_dim=int(embed.shape[0]),
            frequencies=frequencies,
            tier_dim=tier_dim,
            temporal_kernel=int(temporal.shape[2]),
            temporal_blocks=1 + max(int(key.split(".")[1]) for key in state_dict
                                    if key.startswith("temporal_blocks.")),
        )


class _ScaleEmbedding(nn.Module):
    """Fourier codes of the two ratios (and of the tier), projected to the block width."""

    def __init__(self, frequencies: int, tier_dim: int, embed_dim: int):
        super().__init__()
        self.frequencies = frequencies
        self.tier_dim = tier_dim
        self.linear = nn.Sequential(
            nn.Linear(4 * frequencies + tier_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    @staticmethod
    def _code(values: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.sin(values * frequencies),
                          torch.cos(values * frequencies)], dim=-1)

    def forward(self, scale_h: float, scale_w: float, tier: int) -> torch.Tensor:
        device = self.linear[0].weight.device
        # The code is a function of a ratio, so it is taken at full precision and only
        # then brought to the weights: the high frequencies alias at fp16.
        frequencies = torch.pow(2.0, torch.arange(self.frequencies, device=device,
                                                  dtype=torch.float32))
        ratios = torch.tensor([[scale_h], [scale_w]], device=device, dtype=torch.float32)
        parts = [self._code(ratios, frequencies).flatten()[None]]
        if self.tier_dim:
            # Tier 1 is the calibration zero the weights were trained at.
            parts.append(self._code(torch.tensor([[tier - 1.0]], device=device,
                                                  dtype=torch.float32), frequencies))
        return self.linear(torch.cat(parts, dim=1).to(self.linear[0].weight.dtype))


class _ResBlock(nn.Module):
    """Two 3x3 convolutions with the scale code modulating between them, added back."""

    def __init__(self, channels: int, embed_dim: int):
        super().__init__()
        self.in_layers = nn.Sequential(
            normalization(channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 2 * channels))
        self.out_norm = normalization(channels)
        # The Identity is the dropout of the training graph: it holds the checkpoint's
        # module index (the conv is `out_layers.2`) and never fires under `freeze`.
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Identity(),
                                        nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        modulation = self.emb_layers(code)
        while modulation.ndim < h.ndim:
            modulation = modulation[..., None]
        scale, shift = modulation.chunk(2, dim=1)
        return x + self.out_layers(self.out_norm(h) * (1 + scale) + shift)


class _TemporalConv(nn.Module):
    """Depthwise along frames, then pointwise, added back onto the per-frame stream.

    ``forward`` is handed the ``(batch * frames)`` rows the conv blocks run on and puts the
    frame axis back for itself. The norm is per frame, which is also what lets one chunk of
    a clip be normalised exactly as the whole clip would be.
    """

    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.norm = normalization(channels)
        self.dwconv = nn.Conv3d(channels, channels, (kernel, 1, 1),
                                padding=(kernel // 2, 0, 0), groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def forward(self, x: torch.Tensor, frames: int) -> torch.Tensor:
        clip = self.norm(x).unflatten(0, (-1, frames)).permute(0, 2, 1, 3, 4)
        grown = self.pwconv(self.dwconv(F.silu(clip)))
        return x + grown.permute(0, 2, 1, 3, 4).flatten(0, 1)


class _Resizer(nn.Module):
    """conv_in -> blocks -> bilinear to the target -> blocks -> conv_out."""

    def __init__(self, geometry: H3ResizerGeometry):
        super().__init__()
        self.embed = _ScaleEmbedding(geometry.frequencies, geometry.tier_dim,
                                     geometry.embed_dim)
        self.conv_in = nn.Conv2d(geometry.in_channels, geometry.channels, 3, padding=1)
        self.in_blocks = nn.ModuleList(
            _ResBlock(geometry.channels, geometry.embed_dim) for _ in range(geometry.blocks))
        self.out_blocks = nn.ModuleList(
            _ResBlock(geometry.channels, geometry.embed_dim) for _ in range(geometry.blocks))
        self.norm_out = normalization(geometry.channels)
        self.conv_out = nn.Conv2d(geometry.channels, geometry.in_channels, 3, padding=1)


class MiniMaxH3LatentResizer2D(nn.Module):
    """H3 clip latents of one size in, the same clip at ``size`` out.

    ``size`` is ``(height, width)`` in latent cells and the frame count is kept. The
    bilinear middle is what these weights were trained with; every community variant that
    swaps in a learned branch is a different checkpoint, and is refused above.
    """

    def __init__(self, geometry: H3ResizerGeometry):
        super().__init__()
        self.geometry = geometry
        self.resizer = _Resizer(geometry)
        self.temporal_blocks = nn.ModuleList(
            _TemporalConv(geometry.channels, geometry.temporal_kernel)
            for _ in range(geometry.temporal_blocks))

    @property
    def latent_channels(self) -> int:
        """Channels of the canonical H3 latent this resizer reads."""
        return self.geometry.in_channels

    def forward(self, latents: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        """``[B, C, T, H, W]`` -> ``[B, C, T, size[0], size[1]]``, statistics included."""
        shape = latents.shape
        if shape[1] != self.latent_channels:
            raise ValueError(f"this resizer reads {self.latent_channels} channels, the "
                             f"latent has {shape[1]}")
        mean = torch.tensor(LATENTS_MEAN, device=latents.device, dtype=latents.dtype)
        std = torch.tensor(LATENTS_STD, device=latents.device, dtype=latents.dtype)
        view = (1, -1, 1, 1, 1)

        x = (latents - mean.view(view)) / std.view(view)
        geometry = self.geometry
        frames = shape[2]
        if frames <= CHUNK_FRAMES or not len(self.temporal_blocks):
            out = self._forward(x, size)
        else:
            # Real frames either side rather than zeros: a zero frame goes through the norm
            # and the bias as a frame that exists, which the ends of a clip are not.
            out = x.new_empty((shape[0], shape[1], frames, *size))
            overlap = chunk_overlap(geometry.temporal_blocks, geometry.blocks,
                                    geometry.temporal_every, geometry.temporal_kernel)
            for start in range(0, frames, CHUNK_FRAMES):
                end = min(frames, start + CHUNK_FRAMES)
                lo, hi = max(0, start - overlap), min(frames, end + overlap)
                grown = self._forward(x[:, :, lo:hi], size)
                out[:, :, start:end] = grown[:, :, start - lo:start - lo + end - start]
        return out * std.view(view) + mean.view(view)

    def _forward(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        _, channels, frames, height, width = x.shape
        code = self.resizer.embed(size[0] / height, size[1] / width, TIER)
        every = self.geometry.temporal_every
        blocks = list(self.temporal_blocks)

        stream = self.resizer.conv_in(x.permute(0, 2, 1, 3, 4).flatten(0, 1))
        for index, block in enumerate(self.resizer.in_blocks):
            stream = block(stream, code)
            if blocks and index % every == 0:
                stream = blocks[0](stream, frames)

        stream = F.interpolate(stream, size=size, mode="bilinear", align_corners=False)

        for index, block in enumerate(self.resizer.out_blocks):
            stream = block(stream, code)
            if len(blocks) > 1 and index % every == 0:
                stream = blocks[1](stream, frames)

        out = self.resizer.conv_out(F.silu(self.resizer.norm_out(stream)))
        return out.unflatten(0, (-1, frames)).permute(0, 2, 1, 3, 4)


def load_h3_latent_resizer(path: str, *, device: Union[str, torch.device],
                           dtype: torch.dtype) -> MiniMaxH3LatentResizer2D:
    """The resizer named by ``path``, built to the geometry its own tensors state."""
    logger.info("Loading MiniMax H3 latent resizer from %s", path)
    state_dict = load_safetensors(path, device=device)
    geometry = H3ResizerGeometry.of(state_dict)
    net = MiniMaxH3LatentResizer2D(geometry)
    load_module_state(net, state_dict, path, what="MiniMax H3 latent resizer")
    net.to(device=device, dtype=dtype)
    logger.info("MiniMax H3 latent resizer ready on %s (%s): %d channels, %d+%d blocks, "
                "%d temporal", device, dtype, geometry.channels, geometry.blocks,
                geometry.blocks, geometry.temporal_blocks)
    return freeze(net)


__all__ = ["CHUNK_FRAMES", "TIER", "H3ResizerGeometry", "MiniMaxH3LatentResizer2D",
           "chunk_overlap", "load_h3_latent_resizer"]

"""The image-guided upsampler of Pixal3D's conditioning, ported from valeoai/NAF (Apache-2.0)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from thenoise.utils.loader import load_codec
from thenoise.utils.safetensors import Header, as_header

WINDOW = 9
HEADS = 4

CHUNK_BYTES = 2 ** 29


def neighborhood_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                           window: Tuple[int, int], scale: float,
                           output: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Attention where key and value are nearest-upsampled onto the query grid, in a window."""
    batch, heads, depth, height, width = query.shape
    low_h, low_w = key.shape[-2:]
    depth_value = value.shape[1] // heads
    window_h, window_w = window
    rise, run = height // low_h, width // low_w
    taps, cells_each = window_h * window_w, rise * run
    out = output if output is not None else torch.empty(
        (batch, heads, depth_value, height, width), device=query.device, dtype=query.dtype)
    if height % low_h or width % low_w:
        raise ValueError(f"a {low_h}x{low_w} feature grid does not divide a "
                         f"{height}x{width} target")
    pad = (window_w // 2, window_w // 2, window_h // 2, window_h // 2)
    key, value = F.pad(key, pad), F.pad(value, pad)

    each = query.element_size()
    window_bytes = depth * (each + 4) + depth_value * each
    cell_bytes = depth * (each + 4) + taps * (8 + each) + 2 * depth_value * each
    row_bytes = batch * heads * width * (taps * window_bytes + cells_each * cell_bytes)
    # Rows of the low grid are the chunk unit: a cell shares one window.
    rows = max(1, CHUNK_BYTES // row_bytes)
    for first in range(0, low_h, rows):
        last = min(first + rows, low_h)
        cells = (last - first) * low_w
        key_window = F.unfold(key[:, :, first:last + window_h - 1],
                              (window_h, window_w)).view(batch, heads, depth, taps, cells)
        key_window = key_window.transpose(2, 4)
        value_window = F.unfold(value[:, :, first:last + window_h - 1],
                                (window_h, window_w)).view(batch, heads, depth_value, taps, cells)
        value_window = value_window.transpose(2, 4)
        asked = query[..., first * rise:last * rise, :].reshape(
            batch, heads, depth, last - first, rise, low_w, run)
        asked = asked.permute(0, 1, 3, 5, 4, 6, 2).reshape(batch, heads, cells, cells_each, depth)
        scores = torch.matmul(asked.float(), key_window.float().transpose(-1, -2)) * scale
        attend = scores.softmax(dim=-1).to(value_window.dtype)
        read = torch.matmul(attend, value_window).view(batch, heads, last - first, low_w,
                                                       rise, run, depth_value)
        out[..., first * rise:last * rise, :] = read.permute(
            0, 1, 6, 2, 4, 3, 5).reshape(batch, heads, depth_value, (last - first) * rise, width)
    return out


def _rotate_halves(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat([-second, first], dim=-1)


class RoPE(nn.Module):
    """Positions for the conv features; the periods come out of the checkpoint."""

    def __init__(self, embed_dim: int, heads: int, base: float = 100.0) -> None:
        super().__init__()
        if embed_dim % (4 * heads):
            raise ValueError(f"{embed_dim} channels do not divide into rotations of {4 * heads}")
        self.heads = heads
        self.head_dim = embed_dim // heads
        self.base = base
        # The checkpoint carries the fitted periods; ones is the neutral stand-in.
        self.register_buffer("periods", torch.ones(self.head_dim // 4), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        channels = x.view(batch, self.heads, self.head_dim, height, width).permute(
            0, 1, 3, 4, 2).reshape(batch, self.heads, height * width, self.head_dim)
        angles = self._angles(height, width, x)
        channels = (channels * angles[0]) + (_rotate_halves(channels) * angles[1])
        channels = channels.view(batch, self.heads, height, width, self.head_dim).permute(
            0, 1, 4, 2, 3).reshape(batch, self.heads * self.head_dim, height, width)
        return channels

    def _angles(self, height: int, width: int, like: torch.Tensor):
        periods = self.periods.to(like.device, torch.float32)
        across = torch.arange(0.5, height, device=like.device, dtype=torch.float32) / height
        down = torch.arange(0.5, width, device=like.device, dtype=torch.float32) / width
        coords = torch.stack(torch.meshgrid(across, down, indexing="ij"), dim=-1).flatten(0, 1)
        coords = coords * 2.0 - 1.0
        angles = 2 * math.pi * coords[:, :, None] / periods[None, None, :]
        angles = angles.flatten(1, 2).tile(2)
        return torch.cos(angles).to(like.dtype), torch.sin(angles).to(like.dtype)


class FilterBlock(nn.Module):
    """Norm, activation, conv, twice over, and no skip — as the weights were fit."""

    def __init__(self, channels: int, kernel: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=kernel,
                               padding=kernel // 2, padding_mode="reflect", bias=True)
        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=kernel,
                               padding=kernel // 2, padding_mode="reflect", bias=True)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(self.activation(self.norm1(x)))
        return self.conv2(self.activation(self.norm2(x)))


def _stack(in_channels: int, hidden: int, kernel: int, layers: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, hidden, kernel_size=kernel, padding=kernel // 2,
                  padding_mode="reflect", bias=True),
        *[FilterBlock(hidden, kernel) for _ in range(layers)],
    )


class ImageEncoder(nn.Module):
    """Two conv stacks over the picture, concatenated, pooled to the target, given positions."""

    def __init__(self, out_channels: int = 256, heads_rope: int = 4, in_channels: int = 3,
                 layers: int = 2) -> None:
        super().__init__()
        half = out_channels // 2
        self.encoder = _stack(in_channels, half, kernel=1, layers=layers)
        self.sem_encoder = _stack(in_channels, half, kernel=3, layers=layers)
        self.rope = RoPE(out_channels, heads=heads_rope)

    def forward(self, x: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
        high, wide = output_size
        if x.shape[-2] > 4 * high or x.shape[-1] > 4 * wide:
            x = F.interpolate(x, size=(min(x.shape[-2], 4 * high), min(x.shape[-1], 4 * wide)),
                              mode="bilinear", align_corners=False)
        x = torch.cat([self.encoder(x), self.sem_encoder(x)], dim=1)
        return self.rope(F.adaptive_avg_pool2d(x, output_size=output_size))


class NAF(nn.Module):
    """The image-guided upsampler, and the module the ``naf.`` prefix names."""

    compute_dtype = torch.float32

    def __init__(self, dim: int = 256, heads_attention: int = 4, heads_rope: int = 4,
                 kernel: int = 9, layers: int = 2) -> None:
        super().__init__()
        self.image_encoder = ImageEncoder(out_channels=dim, heads_rope=heads_rope, layers=layers)
        self.window = (kernel, kernel)
        self.scale = (dim // heads_attention) ** -0.5
        self.heads = heads_attention

    def forward(self, image: torch.Tensor, features: torch.Tensor,
                output_size: Tuple[int, int],
                output: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`features` upsampled to `output_size`, into `output` when the caller brings one."""
        high, wide = output_size
        query = self.image_encoder(image, output_size=output_size)
        low = F.adaptive_avg_pool2d(query, output_size=features.shape[-2:])
        batch = query.shape[0]
        buffer = (None if output is None
                  else output.view(batch, self.heads, -1, high, wide))
        made = neighborhood_attention(query.view(batch, self.heads, -1, high, wide),
                                      low.to(query.dtype), features.to(query.dtype),
                                      self.window, self.scale, output=buffer)
        return made.view(batch, -1, high, wide)


@dataclass(frozen=True)
class HeadParams:
    """The head's geometry, as the file describes it."""

    dim: int
    layers: int
    heads_rope: int
    window: int = WINDOW
    heads: int = HEADS


def head_params(checkpoint: Union[str, Header]) -> HeadParams:
    """How wide, how deep and how the rotations split — all three are written in the tensors."""
    shapes = as_header(checkpoint).shapes
    stack = "naf.image_encoder.encoder."
    blocks = max(int(key.split(".")[3]) for key in shapes
                 if key.startswith(stack) and key.split(".")[3].isdigit())
    half = shapes[f"{stack}0.weight"][0]
    periods = shapes["naf.image_encoder.rope.periods"][0]
    dim = half * 2
    if dim % (periods * 16):
        raise ValueError(f"{dim} channels do not divide into the rope the file carries")
    return HeadParams(dim=dim, layers=blocks, heads_rope=dim // (periods * 4))


def _head_key(key: str) -> str:
    """The head is filed under ``naf.`` beside the tower it guides."""
    return key[len("naf."):] if key.startswith("naf.") else key


def _head_state(state_dict: dict, model: nn.Module) -> dict:
    """Only the head; the tower in the same file loads on its own."""
    return {key: value for key, value in state_dict.items() if key.startswith("image_encoder.")}


def load_pixal3d_naf(checkpoint: Union[str, Header], device,
                     dtype: Optional[torch.dtype] = None) -> NAF:
    """The NAF half of a Pixal3D conditioner file, refusing a file that has no head."""
    shapes = as_header(checkpoint).shapes
    if not any(key.startswith("naf.") for key in shapes):
        raise ValueError(f"{as_header(checkpoint).path} carries no NAF head; Pixal3D's shape and "
                         f"texture stages need the upsampled half of their projection features")
    params = head_params(checkpoint)
    return load_codec(checkpoint, device, what="Pixal3D NAF head",
                      construct=lambda header: NAF(dim=params.dim, heads_attention=params.heads,
                                                   heads_rope=params.heads_rope,
                                                   kernel=params.window, layers=params.layers),
                      key_map=_head_key, state_map=_head_state, dtype=dtype)


__all__ = ["CHUNK_BYTES", "HEADS", "WINDOW", "FilterBlock", "HeadParams", "ImageEncoder", "NAF",
           "RoPE", "head_params", "load_pixal3d_naf", "neighborhood_attention"]

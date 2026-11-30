"""DINOv3 ViT/16: the picture reader every Pixal3D stage conditions on."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from thenoise.utils.attention import attention
from thenoise.utils.loader import load_codec
from thenoise.utils.safetensors import Header, as_header

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

HEADS_BY_WIDTH = {1024: 16, 1280: 20}

NORM_EPS = 1e-5
ROPE_THETA = 100.0


@dataclass(frozen=True)
class VisionParams:
    """One tower's geometry."""

    hidden_size: int
    layers: int
    heads: int
    intermediate: int
    registers: int
    patch: int
    channels: int = 3
    norm_eps: float = NORM_EPS
    theta: float = ROPE_THETA

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.heads


def vision_params(checkpoint: Union[str, Header]) -> VisionParams:
    """The tower a file describes, refusing a width whose head count nobody knows."""
    shapes = as_header(checkpoint).shapes
    hidden = shapes["embeddings.cls_token"][-1]
    if hidden not in HEADS_BY_WIDTH:
        raise ValueError(f"a tower {hidden} wide is not one whose head count is known; this "
                         f"file has {', '.join(str(w) for w in sorted(HEADS_BY_WIDTH))}")
    conv = shapes["embeddings.patch_embeddings.weight"]
    return VisionParams(hidden_size=hidden,
                        layers=1 + max(int(key.split(".")[1]) for key in shapes
                                       if key.startswith("layer.")),
                        heads=HEADS_BY_WIDTH[hidden],
                        intermediate=shapes["layer.0.mlp.up_proj.weight"][0],
                        registers=shapes["embeddings.register_tokens"][1],
                        patch=conv[-1], channels=conv[1])


def rotate_halves(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat([-second, first], dim=-1)


def preprocess(pixels: torch.Tensor) -> torch.Tensor:
    """``[B, 3, H, W]`` in 0…1 to what the tower expects."""
    mean = torch.tensor(IMAGE_MEAN, device=pixels.device, dtype=pixels.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=pixels.device, dtype=pixels.dtype).view(1, 3, 1, 1)
    return (pixels - mean) / std


class LayerScale(nn.Module):
    """One learned gain per channel, on the far side of each sublayer."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.lambda1


class PatchRope(nn.Module):
    """Rotary positions over the patch lattice, computed per forward and never stored."""

    def __init__(self, head_dim: int, patch: int, theta: float) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.patch = patch
        self.theta = theta
        self.register_buffer("inv_freq",
                             1.0 / theta ** torch.arange(0, 1, 4 / head_dim, dtype=torch.float32),
                             persistent=False)

    def forward(self, height: int, width: int, like: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        patches_h, patches_w = height // self.patch, width // self.patch
        across = torch.arange(0.5, patches_h, device=like.device, dtype=torch.float32) / patches_h
        down = torch.arange(0.5, patches_w, device=like.device, dtype=torch.float32) / patches_w
        coords = torch.stack(torch.meshgrid(across, down, indexing="ij"), dim=-1).flatten(0, 1)
        coords = coords * 2.0 - 1.0
        angles = (2 * math.pi * coords[:, :, None]
                  * self.inv_freq.to(like.device)[None, None, :]).flatten(1, 2).tile(2)
        return torch.cos(angles).to(like.dtype), torch.sin(angles).to(like.dtype)


def rotate_patches(query: torch.Tensor, key: torch.Tensor, prefix: int,
                   cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate the patch tokens only: the class and register tokens have no place in the lattice."""
    turned = []
    for tensor in (query, key):
        before, patches = tensor.split((prefix, tensor.shape[-2] - prefix), dim=-2)
        turned.append(torch.cat([before, (patches * cos) + (rotate_halves(patches) * sin)],
                                dim=-2))
    return turned[0], turned[1]


class VisionAttention(nn.Module):
    """Query, key, value and output; the key is filed without a bias."""

    def __init__(self, params: VisionParams) -> None:
        super().__init__()
        self.heads = params.heads
        self.head_dim = params.head_dim
        self.q_proj = nn.Linear(params.hidden_size, params.hidden_size, bias=True)
        self.k_proj = nn.Linear(params.hidden_size, params.hidden_size, bias=False)
        self.v_proj = nn.Linear(params.hidden_size, params.hidden_size, bias=True)
        self.o_proj = nn.Linear(params.hidden_size, params.hidden_size, bias=True)

    def forward(self, x: torch.Tensor, rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> torch.Tensor:
        query, key, value = (self._heads(projection(x)) for projection in
                             (self.q_proj, self.k_proj, self.v_proj))
        if rope is not None:
            cos, sin = rope
            query, key = rotate_patches(query, key, x.shape[1] - cos.shape[0], cos, sin)
        return self.o_proj(attention(query, key, value))

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        return x.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)


class VisionMlp(nn.Module):
    def __init__(self, params: VisionParams) -> None:
        super().__init__()
        self.up_proj = nn.Linear(params.hidden_size, params.intermediate)
        self.down_proj = nn.Linear(params.intermediate, params.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.up_proj(x)))


class VisionBlock(nn.Module):
    """Attention then feed-forward, each scaled and each on its own norm."""

    def __init__(self, params: VisionParams) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(params.hidden_size, eps=params.norm_eps)
        self.attention = VisionAttention(params)
        self.layer_scale1 = LayerScale(params.hidden_size)
        self.norm2 = nn.LayerNorm(params.hidden_size, eps=params.norm_eps)
        self.mlp = VisionMlp(params)
        self.layer_scale2 = LayerScale(params.hidden_size)

    def forward(self, x: torch.Tensor,
                rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        x = x + self.layer_scale1(self.attention(self.norm1(x), rope))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class PatchEmbeddings(nn.Module):
    """The patch conv, with the class and register tokens concatenated in front of it."""

    def __init__(self, params: VisionParams) -> None:
        super().__init__()
        # A tower nobody has loaded weights into still has to be finite.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, params.hidden_size))
        self.register_tokens = nn.Parameter(torch.zeros(1, params.registers, params.hidden_size))
        self.patch_embeddings = nn.Conv2d(params.channels, params.hidden_size,
                                          kernel_size=params.patch, stride=params.patch)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embeddings(pixels).flatten(2).transpose(1, 2)
        batch = patches.shape[0]
        return torch.cat([self.cls_token.expand(batch, -1, -1),
                          self.register_tokens.expand(batch, -1, -1), patches], dim=1)


class VisionTower(nn.Module):
    """Pixels in; the class-and-register tokens and the 2-D patch grid out."""

    compute_dtype = torch.float32

    def __init__(self, params: VisionParams) -> None:
        super().__init__()
        self.params = params
        self.embeddings = PatchEmbeddings(params)
        self.rope = PatchRope(params.head_dim, params.patch, params.theta)
        self.layer = nn.ModuleList(VisionBlock(params) for _ in range(params.layers))
        self.norm = nn.LayerNorm(params.hidden_size, eps=params.norm_eps)
        self.prefix = 1 + params.registers

    def forward(self, pixels: torch.Tensor, *, affine: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        """``[B, 3, H, W]`` in, prefix and patch tokens out; ``affine`` is whether the last
        norm keeps its gain, which the stages were trained not to see."""
        batch, _, height, width = pixels.shape
        tokens = self.embeddings(pixels)
        angles = self.rope(height, width, tokens)
        for block in self.layer:
            tokens = block(tokens, angles)
        read = F.layer_norm(tokens, tokens.shape[-1:]) if not affine else self.norm(tokens)
        grid = read[:, self.prefix:].transpose(1, 2)
        return read[:, :self.prefix], grid.contiguous().view(
            batch, self.params.hidden_size, height // self.params.patch,
            width // self.params.patch)


def _tower_state(state_dict: dict, model: nn.Module) -> dict:
    """The tower's own subtree; the head filed beside it loads on its own."""
    return {key: value for key, value in state_dict.items()
            if not key.startswith("naf.") and key != "embeddings.mask_token"}


def load_pixal3d_vision(checkpoint: Union[str, Header], device,
                        dtype: Optional[torch.dtype] = None) -> VisionTower:
    """The DINOv3 half of a Pixal3D conditioner file."""
    return load_codec(checkpoint, device, what="Pixal3D DINOv3 tower",
                      construct=lambda header: VisionTower(vision_params(header)),
                      state_map=_tower_state, dtype=dtype)


__all__ = ["HEADS_BY_WIDTH", "IMAGE_MEAN", "IMAGE_STD", "LayerScale", "NORM_EPS",
           "PatchEmbeddings", "PatchRope", "ROPE_THETA", "VisionAttention", "VisionBlock",
           "VisionMlp", "VisionParams", "VisionTower", "load_pixal3d_vision", "preprocess",
           "rotate_halves", "rotate_patches", "vision_params"]

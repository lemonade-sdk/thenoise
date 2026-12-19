# Flux VAE (AutoencoderKL), ported from diffusers / black-forest-labs.
#
# The encoder follows black-forest-labs/flux ``src/flux/modules/autoencoder.py`` — the
# implementation the checkpoint's own metadata names — including its right/bottom zero
# pad before each stride-2 conv. Latent post-processing follows the Flux convention in
# both directions: canonical = scale * (mean - shift), and
# z = (latent / scaling_factor) + shift_factor before decoding.
#
# Copyright 2023 The HuggingFace Team. Licensed under the Apache-2.0 License.
# Copyright 2024 Black Forest Labs. The Flux VAE is released under the Apache-2.0 License.

import logging
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from thenoise.utils.attention import single_head_attention
from thenoise.utils.c2s import Spectrum
from .fused import (
    FusedResnetMixin,
    fused_available,
    group_norm_only,
    interleaved_view,
    pointwise,
    region,
    strip_conv,
)
from thenoise.utils.loader import load_codec


#: The fitted C2S spatial spectrum of this codec's canonical latents — the
#: FLUX.1 AE stream, measured with scripts/c2s_fit_spectrum.py on 100 z-image
#: generations (8087 rings; beta 95% CI [2.035, 2.094]).
FLUX_VAE_SPECTRUM = Spectrum(A_sp=755.52, beta_sp=2.065)
from thenoise.utils.safetensors import Signature
from thenoise.utils.setup_logging import setup_logging

setup_logging()

logger = logging.getLogger(__name__)


class _ResnetBlock(FusedResnetMixin, nn.Module):
    """Resnet block with ComfyUI / Flux-VAE key naming (``norm1/conv1/norm2/conv2/nin_shortcut``)."""

    def __init__(self, in_channels, out_channels, norm_num_groups, act_fn="silu", *, fused: bool):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.fused = fused
        self.norm1 = nn.GroupNorm(norm_num_groups, in_channels, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(norm_num_groups, out_channels, eps=1e-6, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.nonlinearity = nn.SiLU() if act_fn == "silu" else None
        if in_channels != out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.nin_shortcut = nn.Identity()

    def forward(self, x, hidden=None):
        if self.fused and fused_available(x.device, x.dtype):
            return self.fused_forward(x, hidden)
        hidden = self.nonlinearity(self.norm1(x))
        hidden = self.conv1(hidden)
        hidden = self.nonlinearity(self.norm2(hidden))
        hidden = self.conv2(hidden)
        return hidden + self.nin_shortcut(x)


class _Attention(nn.Module):
    """Single-head spatial attention with QKV 1x1 convs (``norm/q/k/v/proj_out``)."""

    def __init__(self, channels, norm_num_groups, *, fused: bool):
        super().__init__()
        self.fused = fused
        self.norm = nn.GroupNorm(norm_num_groups, channels, eps=1e-6, affine=True)
        self.q = nn.Conv2d(channels, channels, kernel_size=1)
        self.k = nn.Conv2d(channels, channels, kernel_size=1)
        self.v = nn.Conv2d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)

    def attention(self, hidden, fused):
        b, c, h, w = hidden.shape
        if fused:
            # [B, C, H, W] -> [B, 1, H*W, C], one head over the H*W positions. The channel
            # rows of a channels-last image are already those positions, so neither this
            # nor the trip back through ``view`` needs a copy.
            q = pointwise(self.q, hidden).flatten(2).transpose(1, 2).unsqueeze(1)
            k = pointwise(self.k, hidden).flatten(2).transpose(1, 2).unsqueeze(1)
            v = pointwise(self.v, hidden).flatten(2).transpose(1, 2).unsqueeze(1)
        else:
            q = self.q(hidden).view(b, 1, c, -1).transpose(2, 3).contiguous()  # (b, 1, hw, c)
            k = self.k(hidden).view(b, 1, c, -1).transpose(2, 3).contiguous()
            v = self.v(hidden).view(b, 1, c, -1).transpose(2, 3).contiguous()
        # ``q``/``k`` of this AE reach ~1e3, whose product is off the end of FP16 twice over
        # (the head's own 1/sqrt(C) is nowhere near enough). BF16 has the range and the same
        # tensor path. The cast sits after the position view, whose last axis has to stay the
        # contiguous one for the matmul to keep its fast kernels.
        fp16 = q.dtype is torch.float16
        if fp16:
            q, k, v = (t.bfloat16() for t in (q, k, v))
        hidden = single_head_attention(q, k, v)
        if fp16:
            hidden = hidden.half()
        if fused:
            return hidden.squeeze(1).view(b, h, w, c).permute(0, 3, 1, 2)
        return hidden.transpose(2, 3).reshape(b, c, h, w).contiguous()

    def forward(self, x):
        fused = self.fused and fused_available(x.device, x.dtype)
        hidden = group_norm_only(x, self.norm) if fused else self.norm(x)
        hidden = self.attention(hidden, fused)
        return x + (pointwise(self.proj_out, hidden) if fused else self.proj_out(hidden))


class _Downsample(nn.Module):
    """Stride-2 conv fed by the zero pad the checkpoint was trained with (``downsample.conv``).

    Torch convs cannot pad asymmetrically, and the trained convention pads right and
    bottom; the windows that follow sample the grid that choice fixes.
    """

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class _DownBlock(nn.Module):
    """Residual encoder stages, halving resolution at the end but the last
    (``down.<i>.block.<j>``, ``down.<i>.downsample.conv``)."""

    def __init__(self, num_layers, in_channels, out_channels, norm_num_groups, act_fn,
                 add_downsampling, *, fused: bool):
        super().__init__()
        blocks = []
        for i in range(num_layers):
            res_in = in_channels if i == 0 else out_channels
            blocks.append(_ResnetBlock(res_in, out_channels, norm_num_groups, act_fn, fused=fused))
        self.block = nn.ModuleList(blocks)  # -> block.0 / block.1
        self.downsample = _Downsample(out_channels) if add_downsampling else nn.Identity()

    def forward(self, x):
        for resnet in self.block:
            x = resnet(x)
        return self.downsample(x)


class _Upsample(nn.Module):
    """Nearest 2x upsampler followed by a 3x3 conv (``upsample.conv``)."""

    def __init__(self, channels, *, fused: bool):
        super().__init__()
        self.fused = fused
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x, out=None):
        if self.fused and fused_available(x.device, x.dtype):
            return strip_conv(self.conv, x, scale=2, out=out)
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class _MidBlock(nn.Module):
    def __init__(self, channels, norm_num_groups, act_fn, add_attention=True, *, fused: bool):
        super().__init__()
        self.block_1 = _ResnetBlock(channels, channels, norm_num_groups, act_fn, fused=fused)
        self.attn_1 = _Attention(channels, norm_num_groups, fused=fused) if add_attention else nn.Identity()
        self.block_2 = _ResnetBlock(channels, channels, norm_num_groups, act_fn, fused=fused)

    def forward(self, x):
        x = self.block_1(x)
        x = self.attn_1(x)
        return self.block_2(x)


class _UpBlock(nn.Module):
    def __init__(self, num_layers, in_channels, out_channels, norm_num_groups, act_fn,
                 add_upsampling, *, fused: bool):
        super().__init__()
        blocks = []
        for i in range(num_layers):
            res_in = in_channels if i == 0 else out_channels
            blocks.append(_ResnetBlock(res_in, out_channels, norm_num_groups, act_fn, fused=fused))
        self.block = nn.ModuleList(blocks)  # -> block.0 / block.1 / block.2
        self.upsample = _Upsample(out_channels, fused=fused) if add_upsampling else nn.Identity()

    def forward(self, x):
        for resnet in self.block:
            x = resnet(x)
        x = self.upsample(x)
        return x


COMPUTE_DTYPE = torch.float16


class _Encoder(nn.Module):
    """The encoder half, in black-forest-labs/flux key naming (``conv_in``,
    ``down.<i>``, ``mid``, ``norm_out``, ``conv_out``): downsamples ``0 -> 3``,
    and answers the ``2 * z_channels`` moments whose first half is the latent.
    """

    def __init__(self, pixel_channels, z_channels, block_out_channels, layers_per_block,
                 norm_num_groups, act_fn, mid_block_add_attention, *, fused: bool):
        super().__init__()
        self.conv_in = nn.Conv2d(pixel_channels, block_out_channels[0], kernel_size=3, padding=1)
        ins = [block_out_channels[0]] + block_out_channels[:-1]
        self.down = nn.ModuleDict(
            {
                idx: _DownBlock(
                    layers_per_block, in_c, out_c, norm_num_groups, act_fn,
                    add_downsampling=flag, fused=fused
                )
                for idx, in_c, out_c, flag in zip(("0", "1", "2", "3"), ins, block_out_channels,
                                                  (True, True, True, False))
            }
        )
        self.mid = _MidBlock(block_out_channels[-1], norm_num_groups, act_fn,
                             mid_block_add_attention, fused=fused)
        self.norm_out = nn.GroupNorm(norm_num_groups, block_out_channels[-1], eps=1e-6, affine=True)
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[-1], 2 * z_channels, kernel_size=3, padding=1)

    def forward(self, x):
        h = self.conv_in(x)
        for idx in ("0", "1", "2", "3"):
            h = self.down[idx](h)
        h = self.mid(h)
        return self.conv_out(self.conv_act(self.norm_out(h)))


class AutoencoderKLFlux(nn.Module):
    """Flux VAE, with ComfyUI / Flux-VAE key naming.

    The decoder up blocks are applied in the order ``up.3 -> up.2 -> up.1 ->
    up.0`` (512 -> 512 -> 256 -> 128); the encoder downsamples ``0 -> 3``.
    Accepts canonical 4D latents ``[B, C, H, W]``.
    """

    compute_dtype = COMPUTE_DTYPE

    z_dim = 16
    spatial_compression = 8  # pixel / latent ratio
    pixel_channels = 3  # RGB
    scaling_factor = 0.3611
    shift_factor = 0.1159

    def __init__(self, in_channels=16, out_channels=3, block_out_channels=(128, 256, 512, 512),
                 layers_per_block=2, norm_num_groups=32, act_fn="silu", mid_block_add_attention=True,
                 fused: bool = True):
        """``fused`` asks every stage to run through :mod:`thenoise.vae.fused`, each still
        falling back to its plain path wherever those kernels are not served."""
        super().__init__()
        self.fused = fused
        self.block_out_channels = list(block_out_channels)

        self.encoder = _Encoder(self.pixel_channels, in_channels, self.block_out_channels,
                                layers_per_block, norm_num_groups, act_fn,
                                mid_block_add_attention, fused=fused)
        self.conv_in = nn.Conv2d(in_channels, self.block_out_channels[-1], kernel_size=3, padding=1)
        self.mid = _MidBlock(self.block_out_channels[-1], norm_num_groups, act_fn, mid_block_add_attention,
                             fused=fused)

        outs = self.block_out_channels[::-1]                 # [512, 512, 256, 128]
        ins = [self.block_out_channels[-1]] + outs[:-1]      # [512, 512, 512, 256]
        flags = [True, True, True, False]
        indices = ["3", "2", "1", "0"]
        self.up = nn.ModuleDict(
            {
                idx: _UpBlock(
                    layers_per_block + 1, in_c, out_c, norm_num_groups, act_fn, add_upsampling=flag,
                    fused=fused
                )
                for idx, in_c, out_c, flag in zip(indices, ins, outs, flags)
            }
        )

        self.norm_out = nn.GroupNorm(norm_num_groups, self.block_out_channels[0], eps=1e-6, affine=True)
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(self.block_out_channels[0], out_channels, kernel_size=3, padding=1)

    @property
    def dtype(self):
        return self.conv_in.weight.dtype

    @property
    def device(self):
        return self.conv_in.weight.device

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if self.fused and fused_available(z.device, z.dtype):
            # The shared buffer works on one image, so a batch is decoded one at a time.
            out = [self._decode_fused(z[i : i + 1]) for i in range(z.shape[0])]
            return out[0] if len(out) == 1 else torch.cat(out)

        x = self.conv_in(z)
        x = self.mid(x)
        for idx in ("3", "2", "1", "0"):
            x = self.up[idx](x)
        x = self.norm_out(x)
        x = self.conv_act(x)
        x = self.conv_out(x)
        return x

    def _decode_fused(self, z: torch.Tensor) -> torch.Tensor:
        """One image, on one buffer the size of the largest upsample output.

        A level scratches in the region just before the residual stream it reads at the end
        of the buffer, and its upsample writes the next level over that end: four elements
        produced per element consumed, from further back, so the write front never catches
        the read front. A block halving the channels keeps hidden state and result inside
        the stream itself (:meth:`FusedResnetMixin.halves_in_place`) rather than in a
        region, which the last level needs: by then the buffer is nothing but the stream.
        """
        levels = len(self.up)
        h = self.conv_in(z.contiguous(memory_format=torch.channels_last))
        h = self.mid(h)

        buf = torch.empty(
            max(
                self.up[str(i)].block[-1].out_channels
                * (h.shape[2] << (levels - i))
                * (h.shape[3] << (levels - i))
                for i in range(1, levels)
            ),
            dtype=h.dtype,
            device=h.device,
        )
        for i_level in reversed(range(levels)):
            level = self.up[str(i_level)]
            # One scratch region per level: only one block's hidden state is live at a time.
            hidden: Optional[torch.Tensor] = None
            for i_block, block in enumerate(level.block):
                if i_block == 0:
                    if block.halves_in_place(h):
                        hidden = interleaved_view(h, block.out_channels, 0)
                    else:
                        n = block.out_channels * h.shape[2] * h.shape[3]
                        room = buf.numel() - (h.numel() if i_level < levels - 1 else 0)
                        # A stream that fills the buffer leaves this level's blocks to
                        # allocate, which the fallback below allows.
                        hidden = (
                            region(buf, room, block.out_channels, h.shape[2], h.shape[3])
                            if room >= n
                            else None
                        )
                h = block(h, hidden)
            if i_level != 0:
                h = level.upsample(
                    h, out=region(buf, buf.numel(), h.shape[1], 2 * h.shape[2], 2 * h.shape[3])
                )
        return strip_conv(self.conv_out, h, self.norm_out)

    def encode_pixels_to_latents(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode pixels ``[B, 3, H, W]`` in [-1, 1] -> canonical latent ``[B, C, h, w]``.

        The canonical is the inverse of :meth:`decode_to_pixels`' pre-processing,
        ``scale * (mean - shift)``; the mean, because the released AE has no
        quantization convolutions and eval-mode encoding takes the first half of
        the ``conv_out`` moments and samples nothing.
        """
        moments = self.encoder(pixels.to(device=self.device, dtype=self.dtype))
        mean = moments.chunk(2, dim=1)[0]
        return (mean.float() - self.shift_factor) * self.scaling_factor

    def decode_to_pixels(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode canonical 2D latents ``[B, C, H, W]`` to ``[B, C, H, W]`` pixels in [-1, 1]."""
        z = (latents.float() / self.scaling_factor) + self.shift_factor
        image = self.decode(z.to(self.dtype))
        return image.clamp(-1.0, 1.0)


#: The AE ships whole: this engine reads both halves.
FLUX_AE_SIGNATURE = Signature("Flux AE", prefixes=("decoder.", "encoder."))


def load_flux_vae(
    vae_path: str,
    device: Union[str, torch.device],
    dtype: Optional[torch.dtype] = None,
) -> AutoencoderKLFlux:
    """Load the Flux VAE from ``vae_path`` (e.g. flux-dev/ae.safetensors).

    The AE runs in its own :attr:`AutoencoderKLFlux.compute_dtype`; ``dtype`` is an
    override, not a request for FP32.
    """
    return load_codec(
        vae_path, device,
        what="Flux VAE",
        signature=FLUX_AE_SIGNATURE,
        construct=lambda header: AutoencoderKLFlux(),
        # The decoder is flattened into the model's root, so its keys lose the
        # prefix; the encoder's tree already matches the file, which carries
        # nothing else — and a key the tree cannot hold is reported, not hidden.
        state_map=lambda sd, vae: {
            (k[len("decoder."):] if k.startswith("decoder.") else k): v
            for k, v in sd.items()
        },
        dtype=dtype,
    )

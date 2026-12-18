# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 The Lightricks Team and the HuggingFace Team.
# Native model port for TheNoise. Numerical reference:
# huggingface/diffusers v0.43.0, autoencoder_kl_ltx2.py (Apache-2.0).
"""LTX-2.3/2.5 video VAE, using native PyTorch and TheNoise's VAE contract.

This module implements the released distilled video VAE geometry, not the
Diffusers pipeline, loader, tiling framework, or config model. The original
parameter names are preserved for TheNoise's strict streamed Safetensors loader.
"""
from __future__ import annotations

import functools

import torch
from torch import nn
from torch.nn import functional as F

from thenoise.vae.fused import fused_available, pad_conv3d
from thenoise.vae.qwen_image import DiagonalGaussianDistribution


@functools.lru_cache(maxsize=None)
def _fused_at(device: torch.device, dtype: torch.dtype) -> bool:
    return fused_available(device, dtype)


class _PixelNorm(nn.Module):
    """Per-pixel RMS across channels, reduced in FP32: squaring the values the decoder carries
    at its finest level overflows FP16, and a finite number over an infinite one is a silent
    zero that nothing downstream can see.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.float().square().mean(dim=1, keepdim=True).add_(1e-8).sqrt_().to(x.dtype)
        return x / scale


def _edge_frames(x: torch.Tensor, n: int, causal: bool) -> torch.Tensor:
    """Repeat the end frames along T, in whatever layout the tensor is in.

    ``torch.cat`` answers NCHW however it is handed, so the obvious expression for this transposes
    a channels-last walk at every convolution — 42 copies and half a decode, measured. Writing into
    a buffer laid out like the input costs the same bytes and none of the transpose. Contiguous
    input has no layout to lose, and torch's concat is one kernel rather than three copies, so it
    keeps its own.
    """
    r = n if causal else n // 2
    if not x.is_contiguous(memory_format=torch.channels_last_3d):
        parts = [x[:, :, :1].expand(-1, -1, r, -1, -1), x]
        if not causal:
            parts.append(x[:, :, -1:].expand(-1, -1, r, -1, -1))
        return torch.cat(parts, dim=2)
    t = x.shape[2]
    out = torch.empty((x.shape[0], x.shape[1], t + n, x.shape[3], x.shape[4]),
                      device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
    out[:, :, :r].copy_(x[:, :, :1])
    out[:, :, r:r + t].copy_(x)
    if not causal:
        out[:, :, r + t:].copy_(x[:, :, -1:])
    return out


class _Conv3d(nn.Module):
    """3D convolution with frame-edge temporal padding (LTX causal/noncausal)."""

    def __init__(self, cin: int, cout: int, *, kernel_size: int = 3,
                 stride: int | tuple[int, int, int] = 1,
                 spatial_padding_mode: str = "zeros"):
        super().__init__()
        stride = (stride,) * 3 if isinstance(stride, int) else stride
        self.kernel_size = (kernel_size,) * 3
        self.conv = nn.Conv3d(cin, cout, kernel_size, stride=stride,
                              padding=(0, kernel_size // 2, kernel_size // 2),
                              padding_mode=spatial_padding_mode)
        #: The fused pad is a zero border of one, so the conv must not apply one of its own.
        self.fusable = (self.kernel_size == (3, 3, 3)
                        and self.conv.padding_mode == "zeros"
                        and tuple(self.conv.padding) == (0, 1, 1))

    def forward(self, x: torch.Tensor, *, causal: bool = True) -> torch.Tensor:
        x = _edge_frames(x, self.kernel_size[0] - 1, causal)
        if self.fusable and _fused_at(x.device, x.dtype):
            return pad_conv3d(x, self.conv.weight, self.conv.bias,
                              stride=self.conv.stride, zero_pad=True)
        return self.conv(x)


class _Resnet(nn.Module):
    """LTX pixel-RMS ResNet, with the released checkpoint's shortcut layout."""

    def __init__(self, cin: int, cout: int, *, spatial_padding_mode: str):
        super().__init__()
        self.norm1 = _PixelNorm()
        self.nonlinearity = nn.SiLU()
        self.conv1 = _Conv3d(cin, cout, spatial_padding_mode=spatial_padding_mode)
        self.norm2 = _PixelNorm()
        self.dropout = nn.Dropout(0.0)
        self.conv2 = _Conv3d(cout, cout, spatial_padding_mode=spatial_padding_mode)
        self.norm3 = nn.LayerNorm(cin, eps=1e-6) if cin != cout else None
        self.conv_shortcut = nn.Conv3d(cin, cout, kernel_size=1) if cin != cout else None

    def forward(self, x: torch.Tensor, temb=None, generator=None, causal=True) -> torch.Tensor:
        residual = x
        y = self.conv1(self.nonlinearity(self.norm1(x)), causal=causal)
        y = self.conv2(self.dropout(self.nonlinearity(self.norm2(y))), causal=causal)
        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(self.norm3(residual.movedim(1, -1)).movedim(-1, 1))
        return y + residual


class _Downsample(nn.Module):
    def __init__(self, cin: int, cout: int, stride: tuple[int, int, int],
                 *, spatial_padding_mode: str):
        super().__init__()
        self.stride = stride
        self.group_size = (cin * stride[0] * stride[1] * stride[2]) // cout
        self.conv = _Conv3d(cin, cout // (stride[0] * stride[1] * stride[2]),
                            spatial_padding_mode=spatial_padding_mode)

    def _pack(self, x: torch.Tensor) -> torch.Tensor:
        t, h, w = self.stride
        x = x.unflatten(4, (-1, w)).unflatten(3, (-1, h)).unflatten(2, (-1, t))
        return x.permute(0, 1, 3, 5, 7, 2, 4, 6).flatten(1, 4)

    def forward(self, x: torch.Tensor, causal=True) -> torch.Tensor:
        x = torch.cat((x[:, :, :self.stride[0]-1], x), dim=2)
        residual = self._pack(x).unflatten(1, (-1, self.group_size)).mean(dim=2)
        return self._pack(self.conv(x, causal=causal)) + residual


class _Upsample(nn.Module):
    def __init__(self, channels: int, stride: tuple[int, int, int], *, residual: bool,
                 factor: int, spatial_padding_mode: str):
        super().__init__()
        self.stride = stride
        self.residual = residual
        self.upscale_factor = factor
        count = stride[0] * stride[1] * stride[2]
        self.conv = _Conv3d(channels, channels * count // factor,
                            spatial_padding_mode=spatial_padding_mode)

    def _unpack(self, x: torch.Tensor) -> torch.Tensor:
        b, _, f, h, w = x.shape
        t, y, z = self.stride
        if x.is_contiguous(memory_format=torch.channels_last_3d):
            # Unpacking undoes a split of the channel axis, which is the innermost axis here,
            # so the scatter into the finer grid is one strided copy and the answer stays
            # channels-last. The plain path pays twice for the same tensor: once to become
            # contiguous, once to move the sub-cell axes -- and converting back out of this
            # layout is not an option, it is 27-37x its own bandwidth.
            cout = x.shape[1] // (t * y * z)
            out = torch.empty((b, cout, f * t, h * y, w * z), device=x.device, dtype=x.dtype,
                              memory_format=torch.channels_last_3d)
            dst = out.permute(0, 2, 3, 4, 1).reshape(b, f, t, h, y, w, z, cout)
            src = x.permute(0, 2, 3, 4, 1).reshape(b, f, h, w, cout, t, y, z)
            dst.copy_(src.permute(0, 1, 5, 2, 6, 3, 7, 4))
            return out[:, :, t - 1:]
        x = x.reshape(b, -1, t, y, z, f, h, w)
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        return x[:, :, t - 1:]

    def forward(self, x: torch.Tensor, causal=True) -> torch.Tensor:
        y = self._unpack(self.conv(x, causal=causal))
        if self.residual:
            b, _, f, h, w = x.shape
            t, sy, sx = self.stride
            r = x.reshape(b, -1, t, sy, sx, f, h, w)
            r = r.permute(0, 1, 5, 2, 6, 3, 7, 4).flatten(6, 7).flatten(4, 5).flatten(2, 3)
            r = r.repeat(1, t * sy * sx // self.upscale_factor, 1, 1, 1)[:, :, t - 1:]
            y = y + r
        return y


class _DownBlock(nn.Module):
    def __init__(self, cin: int, cout: int, num_layers: int, downsample_type: str,
                 downsample: bool, *, spatial_padding_mode: str):
        super().__init__()
        self.resnets = nn.ModuleList([_Resnet(cin, cin, spatial_padding_mode=spatial_padding_mode)
                                      for _ in range(num_layers)])
        strides = {"spatial": (1, 2, 2), "temporal": (2, 1, 1),
                   "spatiotemporal": (2, 2, 2)}
        if downsample:
            if downsample_type not in strides:
                raise ValueError(f"Unsupported LTX downsample type {downsample_type!r}")
            self.downsamplers = nn.ModuleList([_Downsample(
                cin, cout, strides[downsample_type], spatial_padding_mode=spatial_padding_mode)])
        else:
            self.downsamplers = None

    def forward(self, x: torch.Tensor, causal=True) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x, causal=causal)
        if self.downsamplers is not None:
            for downsample in self.downsamplers:
                x = downsample(x, causal=causal)
        return x


class _MidBlock(nn.Module):
    def __init__(self, channels: int, num_layers: int, *, spatial_padding_mode: str):
        super().__init__()
        self.resnets = nn.ModuleList([_Resnet(channels, channels, spatial_padding_mode=spatial_padding_mode)
                                      for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, temb=None, generator=None, causal=True) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x, causal=causal)
        return x


class _UpBlock(nn.Module):
    def __init__(self, cin: int, cout: int, num_layers: int, scale: bool,
                 upsample_type: str, factor: int, residual: bool,
                 *, spatial_padding_mode: str):
        super().__init__()
        self.conv_in = (_Resnet(cin, cout, spatial_padding_mode=spatial_padding_mode)
                        if cin != cout else None)
        strides = {"spatial": (1, 2, 2), "temporal": (2, 1, 1),
                   "spatiotemporal": (2, 2, 2)}
        if scale:
            if upsample_type not in strides:
                raise ValueError(f"Unsupported LTX upsample type {upsample_type!r}")
            self.upsamplers = nn.ModuleList([_Upsample(
                cout * factor, strides[upsample_type], residual=residual,
                factor=factor, spatial_padding_mode=spatial_padding_mode)])
        else:
            self.upsamplers = None
        self.resnets = nn.ModuleList([_Resnet(cout, cout, spatial_padding_mode=spatial_padding_mode)
                                      for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, temb=None, generator=None, causal=True) -> torch.Tensor:
        if self.conv_in is not None:
            x = self.conv_in(x, causal=causal)
        if self.upsamplers is not None:
            for upsample in self.upsamplers:
                x = upsample(x, causal=causal)
        for resnet in self.resnets:
            x = resnet(x, causal=causal)
        return x


class _Encoder(nn.Module):
    def __init__(self, cin: int, latent: int, channels: tuple[int, ...],
                 layers: tuple[int, ...], scaling: tuple[bool, ...],
                 downsample_types: tuple[str, ...], patch_size: int,
                 *, spatial_padding_mode: str, causal: bool):
        super().__init__()
        self.patch_size = patch_size
        self.patch_size_t = 1
        self.is_causal = causal
        self.conv_in = _Conv3d(cin * patch_size**2, latent, spatial_padding_mode=spatial_padding_mode)
        current = latent
        self.down_blocks = nn.ModuleList()
        for i, next_channels in enumerate(channels):
            self.down_blocks.append(_DownBlock(current, next_channels, layers[i],
                                               downsample_types[i], scaling[i],
                                               spatial_padding_mode=spatial_padding_mode))
            current = next_channels
        self.mid_block = _MidBlock(current, layers[-1], spatial_padding_mode=spatial_padding_mode)
        self.norm_out = _PixelNorm()
        self.conv_act = nn.SiLU()
        self.conv_out = _Conv3d(current, latent + 1, spatial_padding_mode=spatial_padding_mode)

    def forward(self, x: torch.Tensor, causal: bool | None = None) -> torch.Tensor:
        causal = self.is_causal if causal is None else causal
        b, c, t, h, w = x.shape
        p = self.patch_size
        if h % p or w % p:
            raise ValueError("LTX encoder spatial dimensions must be divisible by patch size")
        x = x.reshape(b, c, t, 1, h // p, p, w // p, p)
        x = x.permute(0, 1, 3, 7, 5, 2, 4, 6).flatten(1, 4)
        x = self.conv_in(x, causal=causal)
        for block in self.down_blocks:
            x = block(x, causal=causal)
        x = self.mid_block(x, causal=causal)
        x = self.conv_out(self.conv_act(self.norm_out(x)), causal=causal)
        last = x[:, -1:].repeat(1, x.shape[1] - 2, 1, 1, 1)
        return torch.cat((x, last), dim=1)


class _Decoder(nn.Module):
    def __init__(self, latent: int, cout: int, channels: tuple[int, ...],
                 layers: tuple[int, ...], scaling: tuple[bool, ...],
                 upsample_types: tuple[str, ...], factors: tuple[int, ...],
                 residuals: tuple[bool, ...], patch_size: int,
                 *, spatial_padding_mode: str, causal: bool):
        super().__init__()
        self.patch_size = patch_size
        self.patch_size_t = 1
        self.is_causal = causal
        channels = tuple(reversed(channels))
        layers = tuple(reversed(layers))
        scaling = tuple(reversed(scaling))
        factors = tuple(reversed(factors))
        residuals = tuple(reversed(residuals))
        current = channels[0]
        self.conv_in = _Conv3d(latent, current, spatial_padding_mode=spatial_padding_mode)
        self.mid_block = _MidBlock(current, layers[0], spatial_padding_mode=spatial_padding_mode)
        self.up_blocks = nn.ModuleList()
        for i in range(len(channels)):
            cin = current // factors[i]
            cout_block = channels[i] // factors[i]
            self.up_blocks.append(_UpBlock(cin, cout_block, layers[i + 1], scaling[i],
                                           upsample_types[i], factors[i], residuals[i],
                                           spatial_padding_mode=spatial_padding_mode))
            current = cout_block
        self.norm_out = _PixelNorm()
        self.conv_act = nn.SiLU()
        self.conv_out = _Conv3d(current, cout * patch_size**2, spatial_padding_mode=spatial_padding_mode)

    def forward(self, x: torch.Tensor, temb=None, causal: bool | None = None) -> torch.Tensor:
        causal = self.is_causal if causal is None else causal
        x = self.conv_in(x, causal=causal)
        x = self.mid_block(x, causal=causal)
        for block in self.up_blocks:
            x = block(x, causal=causal)
        x = self.conv_out(self.conv_act(self.norm_out(x)), causal=causal)
        b, c, t, h, w = x.shape
        p = self.patch_size
        x = x.reshape(b, -1, 1, p, p, t, h, w)
        return x.permute(0, 1, 5, 2, 6, 4, 7, 3).flatten(6, 7).flatten(4, 5).flatten(2, 3)


#: What one latent cell of the released codec stands for: 32x32 pixels and 8 frames. The
#: frame count a request is rounded to is derived from the second of these, so it is the
#: codec that states it and not the adapter that remembers it.
SPATIAL_COMPRESSION = 32
TEMPORAL_COMPRESSION = 8


class LTXVideoVAE(nn.Module):
    """LTX video codec: the encoder and decoder, and the statistics either side of them.

    The latents a run carries are normalised; the checkpoint's own scale is converted at
    this boundary and never escapes, except through :meth:`from_canonical` for the one
    thing trained on it -- the spatial upscaler.
    """

    #: What LTX components are read at, which is the encoder's width and the decoder's until
    #: :func:`use_fused_decode` says otherwise.
    compute_dtype = torch.bfloat16

    def __init__(self, *, in_channels: int = 3, out_channels: int = 3,
                 latent_channels: int = 128,
                 block_out_channels: tuple[int, ...] = (256, 512, 1024, 1024),
                 down_block_types: tuple[str, ...] = ("LTX2VideoDownBlock3D",) * 4,
                 decoder_block_out_channels: tuple[int, ...] = (256, 512, 512, 1024),
                 layers_per_block: tuple[int, ...] = (4, 6, 4, 2, 2),
                 decoder_layers_per_block: tuple[int, ...] = (4, 6, 4, 2, 2),
                 spatio_temporal_scaling: tuple[bool, ...] = (True,) * 4,
                 decoder_spatio_temporal_scaling: tuple[bool, ...] = (True,) * 4,
                 decoder_inject_noise: tuple[bool, ...] = (False,) * 5,
                 downsample_type: tuple[str, ...] = ("spatial", "temporal", "spatiotemporal", "spatiotemporal"),
                 upsample_type: tuple[str, ...] = ("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
                 upsample_residual: tuple[bool, ...] = (False,) * 4,
                 upsample_factor: tuple[int, ...] = (2, 2, 1, 2),
                 patch_size: int = 4, patch_size_t: int = 1,
                 resnet_norm_eps: float = 1e-6, encoder_causal: bool = True,
                 decoder_causal: bool = False,
                 encoder_spatial_padding_mode: str = "zeros",
                 decoder_spatial_padding_mode: str = "zeros",
                 spatial_compression_ratio: int = SPATIAL_COMPRESSION,
                 temporal_compression_ratio: int = TEMPORAL_COMPRESSION,
                 timestep_conditioning: bool = False,
                 **kwargs):
        super().__init__()
        if (kwargs or timestep_conditioning or any(decoder_inject_noise)
                or any(kind != "LTX2VideoDownBlock3D" for kind in down_block_types)
                or patch_size_t != 1 or resnet_norm_eps != 1e-6):
            raise ValueError("Native LTX video VAE supports the released distilled non-timestep configuration only")
        if len(layers_per_block) != len(block_out_channels) + 1:
            raise ValueError("Invalid LTX encoder layers")
        if len(decoder_layers_per_block) != len(decoder_block_out_channels) + 1:
            raise ValueError("Invalid LTX decoder layers")
        self.encoder = _Encoder(in_channels, latent_channels, block_out_channels,
                                layers_per_block, spatio_temporal_scaling, downsample_type,
                                patch_size, spatial_padding_mode=encoder_spatial_padding_mode,
                                causal=encoder_causal)
        self.decoder = _Decoder(latent_channels, out_channels, decoder_block_out_channels,
                                decoder_layers_per_block, decoder_spatio_temporal_scaling,
                                upsample_type, upsample_factor, upsample_residual, patch_size,
                                spatial_padding_mode=decoder_spatial_padding_mode,
                                causal=decoder_causal)
        self.register_buffer("latents_mean", torch.zeros(latent_channels), persistent=True)
        self.register_buffer("latents_std", torch.ones(latent_channels), persistent=True)
        self.latent_channels = latent_channels
        self.spatial_compression_ratio = spatial_compression_ratio
        self.temporal_compression_ratio = temporal_compression_ratio

    @property
    def dtype(self) -> torch.dtype:
        return self.decoder.conv_in.conv.weight.dtype

    @property
    def encode_dtype(self) -> torch.dtype:
        """The encoder's, which need not be :attr:`dtype`: see :func:`use_fused_decode`."""
        return self.encoder.conv_in.conv.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.decoder.conv_in.conv.weight.device

    def encode(self, x: torch.Tensor, *, causal: bool | None = None) -> torch.Tensor:
        """Pixels in [-1, 1] -> the encoder's latent means, in the checkpoint's scale."""
        return DiagonalGaussianDistribution(self.encoder(x, causal=causal)).mode()

    def decode(self, z: torch.Tensor, *, causal: bool | None = None) -> torch.Tensor:
        """Latents in the checkpoint's scale -> pixels, unclamped."""
        return self.decoder(z, None, causal=causal)

    def to_canonical(self, raw: torch.Tensor) -> torch.Tensor:
        """The checkpoint's latent scale -> the scale the stream carries."""
        return (raw - self._mean(raw)) / self._std(raw)

    def from_canonical(self, latents: torch.Tensor) -> torch.Tensor:
        """The stream's latents -> the checkpoint's scale.

        The spatial upscaler was trained on this scale, so a stage boundary crosses it
        twice: out of the stream, through the upscaler, back in.
        """
        return latents * self._std(latents) + self._mean(latents)

    def encode_pixels_to_latents(self, pixels: torch.Tensor) -> torch.Tensor:
        """Pixels in [-1, 1] -> the stream's latents."""
        return self.to_canonical(self.encode(pixels.to(self.device, self.encode_dtype)))

    def decode_to_pixels(self, latents: torch.Tensor) -> torch.Tensor:
        """The stream's latents -> pixels in [-1, 1]."""
        return self.decode(self.from_canonical(
            latents.to(self.device, self.dtype)).to(self.dtype))

    def _mean(self, like: torch.Tensor) -> torch.Tensor:
        return self.latents_mean.to(like.device, like.dtype).reshape(1, -1, 1, 1, 1)

    def _std(self, like: torch.Tensor) -> torch.Tensor:
        return self.latents_std.to(like.device, like.dtype).reshape(1, -1, 1, 1, 1)


#: What the video decoder runs at, where :func:`pad_conv3d` is available.
DECODE_DTYPE = torch.float16


def use_fused_decode(vae: LTXVideoVAE, device: torch.device) -> bool:
    """Run the video decoder in FP16, and answer whether that happened.

    Kitchen's conv takes FP16; with the FP32 reduction in :class:`_PixelNorm` an FP16
    decode lands about eight times closer to an FP32 run of the same weights than the BF16
    every LTX component is read in. The encoder keeps BF16 and MIOpen: its residual stream runs
    past 65 504, three times what FP16 holds, so FP16 would clip it.
    """
    # The loader's device_for may answer with a string.
    if not fused_available(torch.device(device), DECODE_DTYPE):
        return False
    vae.decoder.to(DECODE_DTYPE)
    return True


def load_ltx_video_vae(vae_path, device, *, dtype: torch.dtype | None = None):
    """The LTX video VAE alone, from its own file.

    The runtime builds every component through ``load_original_components``,
    which needs the transformer as primary; a route that only encodes — the
    spectrum fit — must not pay for a trunk it will not run. This claims
    exactly the ``vae`` part with the same key routing the runtime uses, so
    the two cannot disagree about which tensors are the codec's.
    """
    from thenoise.dit.ltx_video.checkpoint import make_video_vae
    from thenoise.dit.ltx_video.keys import component_for
    from thenoise.utils.loader import load_selected_state, partition_keys
    from thenoise.utils.safetensors import read_header

    vae = make_video_vae()
    header = read_header(str(vae_path))
    expected = {"vae": {name: tuple(param.shape)
                        for name, param in vae.state_dict().items()}}
    picks, _ = partition_keys(
        header, expected,
        part_of=lambda raw: component_for(raw, named=("vae",)),
        strict=frozenset({"vae"}))
    if not picks["vae"]:
        raise ValueError(f"{vae_path} carries no LTX video-VAE tensors")
    load_selected_state(vae, [(str(vae_path), picks["vae"])],
                        dtype=dtype or vae.compute_dtype, device=device,
                        what="LTX video VAE")
    return vae.to(device).eval().requires_grad_(False)


__all__ = ["DECODE_DTYPE", "LTXVideoVAE", "load_ltx_video_vae",
           "use_fused_decode"]

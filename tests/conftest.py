"""Shared fixtures and helpers for the test-suite.

Everything here is weight-free, GPU-free and working-directory independent.
Import the plain helpers directly (``from conftest import header_of``); use the
``@pytest.fixture`` ones as usual.
"""
from __future__ import annotations

import inspect
import json
import os
from collections import Counter
from pathlib import Path
from typing import Optional

import torch

from thenoise.store.recipes import without_prefix
from thenoise.utils import device as device_mod
from thenoise.utils.optimizations import DEFAULT_OPTIMIZATIONS, set_run

# Every tensor in the suite is toy-sized, and the intra-op thread pool spends more in
# barrier time than it can win back: one tiny Lumina forward is ~0.25s on 24 threads
# and ~0.01s on one, which is most of the suite's wall time. One thread is also a
# deterministic reduction order.
torch.set_num_threads(1)

# Tests exercise model math, not Inductor. The variable is read where ``torch.compile``
# is applied, so it makes the decorator a no-op; ``torch._dynamo.config.disable`` leaves
# the wrapper on, and a ``fullgraph`` block that traced nothing raises rather than
# running eager. Set here rather than inherited.
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_run_optimizations():
    """The run policy is process-global, so no test inherits another's permission."""
    set_run(DEFAULT_OPTIMIZATIONS)
    yield
    set_run(DEFAULT_OPTIMIZATIONS)

from thenoise.dit.quantized import QuantizedLinear  # noqa: E402
from thenoise.upscale import (  # noqa: E402
    STRATEGIES, UPSCALER_ROLE, Refine, Strategy, UpscalerSpec)
from thenoise.utils.safetensors import Header  # noqa: E402
from thenoise.models import (  # noqa: E402
    MODEL_CATALOG,
    AnimaModel,
    Fibo2Model,
    Flux3Model,
    FluxKleinModel,
    H3ImageModel,
    Hunyuan3D21ShapeModel,
    Ideogram46Model,
    Krea2Model,
    MageFlowModel,
    MingImageModel,
    MossImageModel,
    QwenImageModel,
    QwenImage21Model,
    LTX23Video,
    LTX25Video,
    VideoModel,
    Wan22Model,
    ZImageModel,
)
from thenoise.models.base import (
    LATENT_REF_METHODS, VISION_REF_METHOD, Conditioning, DiffusionModel)  # noqa: E402
from thenoise.models.config import ModelConfig, SamplingParams  # noqa: E402
from thenoise.models.pixel_base import PixelModel  # noqa: E402
from thenoise.samplers import Step  # noqa: E402
from thenoise.upscale import LatentUpscaler  # noqa: E402
from thenoise.utils.lora_roles import DEFAULT_LORA_ROLE  # noqa: E402
from thenoise.vae import AutoencoderKLFlux2  # noqa: E402


@pytest.fixture(autouse=True)
def a_store_of_our_own(monkeypatch, tmp_path):
    """Never the developer's own store. A ``Settings`` with no directory reads the store's
    pools, so a test that means *nothing installed* would otherwise depend on what this
    machine happens to have fetched."""
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))


# --------------------------------------------------------------- safetensors helpers


def place_lora(lora_sd, paths, aliases=(), native=None):
    """A LoRA's adapters by the layer they land on, among ``paths``: ``{path: adapters}``."""
    from thenoise.utils.lora import _parse, _place
    from thenoise.utils.lora_names import lora_names

    placed, _ = _place(_parse(lora_sd)[0], lora_names(paths, aliases, native))
    return {path: group for path, (_, group) in placed.items()}


def assert_lands_like_our_names(model, to_theirs, aliases, untouched=()):
    """A random LoRA on every layer of ``model``, saved in our names and again through
    ``to_theirs`` (another tool's names for the same factors), changes every layer the
    same way. The layers in ``untouched`` must keep their weights under ``to_theirs``."""
    import copy

    from thenoise.utils.lora import apply_lora_to_model

    torch.manual_seed(1)
    # A factor pair needs a square reading of the layer; a norm takes dense
    # addends only, so it is not what this helper is comparing.
    layers = [(p, m) for p, m in model.named_modules()
              if hasattr(m, "apply_lora") and hasattr(m, "in_features")]
    lora = {}
    for path, layer in layers:
        lora[f"{path}.lora_A.weight"] = torch.randn(2, layer.in_features)
        lora[f"{path}.lora_B.weight"] = torch.randn(layer.out_features, 2)
    ours, theirs = copy.deepcopy(model), copy.deepcopy(model)
    apply_lora_to_model(ours, [lora], aliases=aliases)
    apply_lora_to_model(theirs, [to_theirs(lora)], aliases=aliases)
    for path, layer in layers:
        landed = theirs.get_submodule(path).weight
        if path in untouched:
            assert torch.equal(landed, layer.weight), path
        else:
            assert not torch.equal(ours.get_submodule(path).weight, layer.weight), path
            torch.testing.assert_close(landed, ours.get_submodule(path).weight, msg=path)


def header_of(names, path: str = "synthetic.safetensors",
              model_cls: type | None = None) -> Header:
    """A header over bare tensor names, for detection tests that have no file.

    A ``Signature`` matches names only, so no shape is needed; the wrapper prefixes are
    stripped here exactly as ``read_header`` strips them, so a repackaged key-set
    answers like the file it stands for.
    """
    from thenoise.utils.safetensors import unwrap_key

    header = Header(path, {unwrap_key(name): () for name in names},
                    {unwrap_key(name): "F32" for name in names}, {}, {})
    header.model_cls = model_cls
    return header


def write_safetensors(path, tensors: dict, metadata: dict | None = None) -> str:
    """Write ``tensors`` (and any ``__metadata__`` section) as a safetensors file."""
    from safetensors.torch import save_file

    save_file(tensors, str(path), metadata=metadata)
    return str(path)


def write_key_checkpoint(path, keys) -> str:
    """Write a throwaway checkpoint carrying one zero scalar per key name.

    Detection reads names only, so the values never matter.
    """
    return write_safetensors(path, {k: torch.zeros(1) for k in keys})


# ---------------------------------------------------------------- MiniMax H3 helpers


def h3_bracketed(vae, spatial: dict | None = None) -> dict:
    """``vae``'s weights plus the two pointwise convs a release brackets the latent with.

    The codec folds both into the layer beside them at load, so a test that wants the
    file's own layout asks for this. Neither conv is the identity: a fold that dropped one
    would then still answer the same. ``spatial`` gives a conv its trailing singleton axes
    -- 3 for a ``Conv3d``'s ``(1, 1, 1)``, 2 for a ``Conv2d``'s ``(1, 1)`` -- which is the
    one way the two released files differ here.
    """
    spatial = {"quant_conv": 3, "post_quant_conv": 3, **(spatial or {})}
    spans = {"quant_conv": 2 * vae.z_dim, "post_quant_conv": vae.z_dim}
    generator = torch.Generator().manual_seed(0)
    state = dict(vae.state_dict())
    for name, span in spans.items():
        state[f"{name}.weight"] = (torch.eye(span)
                                   + 0.2 * torch.randn(span, span, generator=generator)).view(
            span, span, *([1] * spatial[name]))
        state[f"{name}.bias"] = 0.1 * torch.randn(span, generator=generator)
    return state


# ------------------------------------------------------------------ Wan 2.2 helpers

#: The inverse of ``wan_dit_key``: this repository's module paths back to the names a
#: Comfy-Org Wan checkpoint carries.
_WAN_RAW_KEYS = {
    "condition_embedder.text_linear_1.": "text_embedding.0.",
    "condition_embedder.text_linear_2.": "text_embedding.2.",
    "condition_embedder.time_linear_1.": "time_embedding.0.",
    "condition_embedder.time_linear_2.": "time_embedding.2.",
    "condition_embedder.time_proj.": "time_projection.1.",
    "proj_out.": "head.head.",
    "norm_out.": "head.norm.",
    "scale_shift_table": "head.modulation",
}

_WAN_RAW_BLOCK_KEYS = (
    ("attn1.to_q.", "self_attn.q."), ("attn1.to_k.", "self_attn.k."),
    ("attn1.to_v.", "self_attn.v."), ("attn1.to_out.", "self_attn.o."),
    ("attn1.qk_norm.query_norm.", "self_attn.norm_q."),
    ("attn1.qk_norm.key_norm.", "self_attn.norm_k."),
    ("attn2.to_q.", "cross_attn.q."), ("attn2.to_k.", "cross_attn.k."),
    ("attn2.to_v.", "cross_attn.v."), ("attn2.to_out.", "cross_attn.o."),
    ("attn2.qk_norm.query_norm.", "cross_attn.norm_q."),
    ("attn2.qk_norm.key_norm.", "cross_attn.norm_k."),
    ("ffn_in.", "ffn.0."), ("ffn_out.", "ffn.2."),
)


def wan_raw_key(key: str) -> str:
    """One module path as a Wan checkpoint would spell it.

    ComfyUI's ``norm2`` is the FFN norm and ``norm3`` the cross-attention one, the
    reverse of this repository's, and a block's modulation table is its
    ``scale_shift_table``.
    """
    for dest, src in _WAN_RAW_KEYS.items():
        if key.startswith(dest):
            return src + key[len(dest):]
    if not key.startswith("blocks."):
        return key
    head, suffix = ".".join(key.split(".", 2)[:2]) + ".", key.split(".", 2)[2]
    if suffix == "scale_shift_table":
        return head + "modulation"
    if suffix.startswith("norm2."):
        return head + "norm3." + suffix[len("norm2."):]
    for dest, src in _WAN_RAW_BLOCK_KEYS:
        if suffix.startswith(dest):
            return head + src + suffix[len(dest):]
    return key


def wan_tiny_params(channels: int = 48):
    """A Wan transformer small enough to build in a test.

    Still legal geometry for ``detect_params``: one 128-wide head, two blocks.
    """
    from thenoise.dit.wan_video.model import Wan22Params

    return Wan22Params(in_channels=channels, out_channels=channels, dim=128,
                       num_layers=2, ffn_dim=256, freq_dim=32, text_dim=32,
                       patch_size=(1, 2, 2))


def write_wan_dit(path, *, channels: int = 48) -> str:
    """Write a tiny but shape-valid Wan 2.2 DiT under Comfy-Org's key names.

    Anything that asks a transformer how big it is needs real shapes in the header, so
    a throwaway file of zero scalars will not do.
    """
    from thenoise.dit.wan_video.model import WanNativeDiT

    with torch.random.fork_rng():
        torch.manual_seed(123)
        source = WanNativeDiT(wan_tiny_params(channels))
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.uniform_(-0.1, 0.1)
    return write_safetensors(path, {
        wan_raw_key(name): value.detach().half().contiguous()
        for name, value in source.state_dict().items()
    })


def write_wan_vae(path, *, channels: int = 48) -> str:
    """Write a file whose header claims a Wan codec of that latent width.

    The encoder output conv and the quant conv are the only entries, because those are
    all `detect_latent_width` reads; the codec itself is stubbed by whoever points here.
    """
    return write_safetensors(path, {
        "encoder.head.2.weight": torch.zeros(2 * channels, 1, 1, 1, 1),
        "conv2.weight": torch.zeros(channels, channels, 1, 1, 1),
    })


def stub_wan_components(channels: int = 48):
    """Stand-ins for the two components a Wan adapter loads and a policy test never touches.

    An adapter loads what it is pointed at as it is built, like every image adapter, so
    even a test that only asks it about requests or LoRA names has to answer the loads.
    The transformer is not stubbed: its header says which variant this is, which is what
    most of these tests are really asking.
    """
    from thenoise.vae.wan_video import TEMPORAL_COMPRESSION

    class VAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.z_dim = channels
            self.temporal_compression = TEMPORAL_COMPRESSION
            # The 2.1 family halves the spatial factor of its still-image codec.
            self.spatial_compression = 16 if channels == 48 else 8

        @property
        def dtype(self):
            return self.weight.dtype

        def encode_pixels_to_latents(self, pixels):
            """A toy codec, exact about the grid: latent frame 0 is pixel frame 0, every
            later one is the four it packs, pooled over channels and space.
            """
            temporal, spatial = TEMPORAL_COMPRESSION, self.spatial_compression
            groups = [torch.nn.functional.avg_pool3d(pixels[:, :, :1],
                                                     kernel_size=(1, spatial, spatial))]
            groups += [torch.nn.functional.avg_pool3d(
                pixels[:, :, 1 + temporal * i:1 + temporal * (i + 1)],
                kernel_size=(temporal, spatial, spatial))
                for i in range((pixels.shape[2] - 1) // temporal)]
            return (torch.cat(groups, dim=2).mean(dim=1, keepdim=True)
                    .repeat(1, channels, 1, 1, 1))

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

    class Tokenizer:
        def encode(self, prompt):
            return (torch.ones(1, 4, dtype=torch.long),
                    torch.ones(1, 4, dtype=torch.bool))

    return (lambda _path, _device: VAE(),
            lambda _path, _device: (Text(), Tokenizer()))


def wan_adapter(variant: str = "ti2v_5b"):
    """A Wan adapter built for real on a throwaway tiny DiT of that variant.

    Enough to ask it about requests, capabilities and schedules: construction reads the
    DiT header to pick the variant and the codec header to check it pairs, which is what
    no fake path can do. An adapter loads its components as it is built, so the codec
    and the text encoder are stood in for here — the transformer is the real one, since
    its header is what the adapter is being asked about.
    """
    import tempfile
    from unittest.mock import patch

    from thenoise.dit.wan_video.model import CHANNELS
    from thenoise.models.config import ModelConfig
    from thenoise.models.wan_video import Wan22Model

    from thenoise.models.wan_video import VARIANTS

    spec = VARIANTS[variant]
    channels = CHANNELS[variant]
    # A variant that concatenates its reference has a trunk wider than the codec it
    # pairs with, which is exactly the relation the adapter checks.
    codec = (channels - 4) // 2 if spec.ref_method == "concat_channels" else channels
    vae, text_encoder = stub_wan_components(codec)
    with tempfile.TemporaryDirectory() as work:
        dit = write_wan_dit(Path(work) / "dit.safetensors", channels=channels)
        config = ModelConfig(
            # A two-expert variant is two files; one tiny transformer serves as both.
            dit_paths=({"": dit, "low": dit} if spec.experts else {"": dit}),
            vae_path=write_wan_vae(Path(work) / "vae.safetensors", channels=codec),
            text_encoder_path="", device="cpu", offload_device="cpu")
        with patch("thenoise.models.wan_video.load_wan_video_vae", vae), \
             patch("thenoise.models.wan_video.load_wan_text_encoder", text_encoder):
            return Wan22Model(config=config)


def video_pipeline(variant: str = "ti2v_5b"):
    """The controller a video request is put to: the refusal of what the variant cannot
    serve, then the adapter's defaults and geometry.
    """
    from thenoise.video.controller import VideoPipelineController

    return VideoPipelineController(wan_adapter(variant))


def wan_prefs(variant: str = "ti2v_5b") -> dict:
    """The complete request defaults the given Wan variant resolves against."""
    from thenoise.models.wan_video import VARIANTS, Wan22Model

    spec = VARIANTS[variant]
    prefs = {**Wan22Model.DEFAULT_PREFS, **spec.prefs}
    if spec.ref_method is not None:
        prefs["ref_method"] = spec.ref_method
    return prefs


def tiny_ltx_video_vae():
    """The LTX video codec at the smallest size its block arithmetic accepts."""
    from thenoise.vae.ltx_video import LTXVideoVAE

    return LTXVideoVAE(
        in_channels=3, out_channels=3, latent_channels=8, patch_size=2,
        block_out_channels=(32, 64), down_block_types=("LTX2VideoDownBlock3D",) * 2,
        decoder_block_out_channels=(32, 64),
        layers_per_block=(1, 1, 1), decoder_layers_per_block=(1, 1, 1),
        spatio_temporal_scaling=(True, True),
        decoder_spatio_temporal_scaling=(True, True),
        decoder_inject_noise=(False,) * 3,
        downsample_type=("spatiotemporal", "spatiotemporal"),
        upsample_type=("spatiotemporal", "spatiotemporal"),
        upsample_factor=(2, 2), upsample_residual=(False,) * 2,
        spatial_compression_ratio=8, temporal_compression_ratio=4,
    ).eval()


#: The W4A8 group width these fixtures quantize at, and that a test divides by to ask
#: how wide a group scale should be.
W4A8_GROUP = 16


def quant_marker(conf: dict) -> torch.Tensor:
    """A ``comfy_quant`` marker tensor: the JSON profile an exporter writes per layer."""
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


def comfy_quant(convrot: bool = True, groupsize: int = 256) -> torch.Tensor:
    """Build a ``comfy_quant`` marker tensor like ComfyUI's INT8 exporter."""
    conf = {"convrot": bool(convrot)}
    if convrot:
        conf["convrot_groupsize"] = int(groupsize)
    conf["per_row"] = True
    return quant_marker(conf)


def w4a8_marker(group_size: int = W4A8_GROUP, convrot_groupsize: int = 256,
                **overrides) -> torch.Tensor:
    """The marker a packed ConvRot W4A8 export writes for one weight.

    ``group_size`` is what says how wide the packed codes really are, so it is the one
    field a packed fixture cannot leave out.
    """
    return quant_marker({"format": "asym_w4a8_int8", "group_size": group_size,
                         "convrot_groupsize": convrot_groupsize, **overrides})


# The canonical tiny DiT layout used across the quantized tests: one layer that
# loads quantized (``q``) and one that stays full precision (``plain``).
TINY_DIM = (512, 256)  # (out_features, in_features)


def _repackaged(tensors: dict, *, prefix: str = "", extra: Optional[dict] = None,
                 drop: tuple[str, ...] = ()) -> dict:
    """Prefix every name, add ``extra``, drop ``drop``: the tail each tensor-set shares."""
    if prefix:
        tensors = {f"{prefix}{k}": v for k, v in tensors.items()}
    if extra:
        tensors.update(extra)
    for key in drop:
        tensors.pop(key, None)
    return tensors


def int8_tensors(
    *,
    convrot: bool = True,
    groupsize: int = 256,
    marker="default",
    weight_dtype: torch.dtype = torch.int8,
    scale: Optional[torch.Tensor] = None,
    prefix: str = "",
    extra: Optional[dict] = None,
    drop: tuple[str, ...] = (),
) -> dict:
    """Tensor set of the canonical 5-tensor quantized mini checkpoint."""
    if weight_dtype == torch.int8:
        qweight, default_scale = int8_pair()
    else:
        qweight, default_scale = fp8_pair()
    scale = default_scale if scale is None else scale

    tensors = {
        "q.weight": qweight,
        "q.weight_scale": scale,
        "plain.weight": torch.randn(*TINY_DIM, dtype=torch.bfloat16),
        "plain.bias": torch.randn(TINY_DIM[0], dtype=torch.bfloat16),
    }
    if marker == "default":
        tensors["q.comfy_quant"] = comfy_quant(convrot=convrot, groupsize=groupsize)
    elif marker is not None:
        tensors["q.comfy_quant"] = marker
    return _repackaged(tensors, prefix=prefix, extra=extra, drop=drop)


def int8_checkpoint(path, **kwargs) -> tuple[str, dict]:
    """Write :func:`int8_tensors` to ``path``; return ``(path, tensors)``.

    Keyword arguments are forwarded to :func:`int8_tensors`, so a test can ask for
    an FP8 / unparseable-marker / wrapper-prefixed variant of the same fixture.
    """
    tensors = int8_tensors(**kwargs)
    return write_safetensors(path, tensors), tensors


def w4a8_qt(**quant_kwargs):
    """A real packed ConvRot W4A8 weight for :data:`TINY_DIM`, quantized by the layout.

    Quantizing a random weight rather than inventing codes keeps the fixture loadable:
    a packed layout recovers the true width from its group scale, so codes and scales
    have to belong to one export.
    """
    from comfy_kitchen.tensor import QuantizedTensor

    quant_kwargs.setdefault("group_size", W4A8_GROUP)
    quant_kwargs.setdefault("convrot_groupsize", 256)
    return QuantizedTensor.from_float(torch.randn(*TINY_DIM, dtype=torch.bfloat16),
                                      "AsymW4A8Int8Layout", **quant_kwargs)


def w4a8_tensors(*, marker="default", prefix: str = "",
                 drop: tuple[str, ...] = ()) -> dict:
    """Tensor set of a packed W4A8 mini checkpoint: codes at half width, plus scales.

    The counterpart of :func:`int8_tensors` for the format whose weight cannot state its
    own shape: the group grid, the row scale and the codebook are what make it readable.
    """
    tensors = {
        **w4a8_qt().state_dict("q.weight"),
        "plain.weight": torch.randn(*TINY_DIM, dtype=torch.bfloat16),
        "plain.bias": torch.randn(TINY_DIM[0], dtype=torch.bfloat16),
    }
    if marker == "default":
        tensors["q.comfy_quant"] = w4a8_marker()
    elif marker is not None:
        tensors["q.comfy_quant"] = marker
    return _repackaged(tensors, prefix=prefix, drop=drop)


def w4a8_checkpoint(path, **kwargs) -> tuple[str, dict]:
    """Write :func:`w4a8_tensors` to ``path``; return ``(path, tensors)``."""
    tensors = w4a8_tensors(**kwargs)
    return write_safetensors(path, tensors), tensors


def bf16_tensors(*, prefix: str = "", extra: Optional[dict] = None) -> dict:
    """The full-precision counterpart of :func:`int8_tensors`."""
    tensors = {
        "q.weight": torch.randn(*TINY_DIM, dtype=torch.bfloat16),
        "plain.weight": torch.randn(*TINY_DIM, dtype=torch.bfloat16),
        "plain.bias": torch.randn(TINY_DIM[0], dtype=torch.bfloat16),
    }
    if prefix:
        tensors = {f"{prefix}{k}": v for k, v in tensors.items()}
    if extra:
        tensors.update(extra)
    return tensors


def int8_lora_state_dict(module: str = "q", rank: int = 8, gain: float = 1.0) -> dict:
    """A LoRA state dict targeting ``module`` (sd-scripts style factor names).

    ``gain`` scales the down factor, and so the whole delta: the default is orders
    of magnitude wider than any quantization step (a bakeable LoRA), a small gain
    makes it finer than one (the degenerate LoRAs the runtime path exists for).
    """
    out_f, in_f = TINY_DIM
    return {
        f"{module}.lora_down.weight": torch.randn(rank, in_f, dtype=torch.bfloat16) * gain,
        f"{module}.lora_up.weight": torch.randn(out_f, rank, dtype=torch.bfloat16),
        f"{module}.alpha": torch.tensor(float(rank)),
    }


class TinyDiT(torch.nn.Module):
    """Smallest DiT shape the quantized loader/LoRA paths accept.

    Layout matches :func:`int8_tensors` (``q`` loads quantized, ``plain`` stays
    full precision). ``quantized=True`` pre-loads ``q`` with an INT8 weight for
    the tests that never touch a checkpoint file.
    """

    def __init__(self, quantized: bool = False):
        super().__init__()
        out_f, in_f = TINY_DIM
        self.q = QuantizedLinear(in_f, out_f, bias=False)
        self.plain = QuantizedLinear(in_f, out_f, bias=True)
        if quantized:
            self.q.load_quantized(wrapped_int8_tensor())


def int8_qt(qweight, scale, convrot: bool = True, groupsize: int = 256):
    """Wrap an int8 weight + per-row scale into a ``TensorWiseINT8Layout`` tensor."""
    from comfy_kitchen.tensor import QuantizedTensor
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    params = TensorWiseINT8Layout.Params(
        scale=scale,
        orig_dtype=torch.bfloat16,
        orig_shape=tuple(qweight.shape),
        is_weight=True,
        convrot=convrot,
        convrot_groupsize=groupsize,
    )
    return QuantizedTensor(qweight, "TensorWiseINT8Layout", params)


def fp8_qt(qweight, scale):
    """Wrap an fp8 weight + per-tensor scale into a ``TensorCoreFP8Layout`` tensor."""
    from comfy_kitchen.tensor import QuantizedTensor
    from comfy_kitchen.tensor.fp8 import TensorCoreFP8Layout

    params = TensorCoreFP8Layout.Params(
        scale=scale,
        orig_dtype=torch.bfloat16,
        orig_shape=tuple(qweight.shape),
    )
    return QuantizedTensor(qweight, "TensorCoreFP8Layout", params)


def fp8_pair(shape=TINY_DIM):
    """A random bf16 weight quantized to fp8 E4M3 plus its per-tensor scale."""
    bf16 = torch.randn(*shape, dtype=torch.bfloat16)
    scale = torch.tensor(bf16.abs().amax().item() / 448.0, dtype=torch.float32)
    return bf16.to(torch.float8_e4m3fn), scale


def int8_pair(shape=TINY_DIM):
    """A random int8 weight plus a per-row scale."""
    return (
        torch.randint(-127, 127, shape, dtype=torch.int8),
        torch.rand(shape[0], 1, dtype=torch.float32),
    )


def int8_realistic_pair(shape=TINY_DIM, sigma: float = 0.02):
    """An int8 weight whose per-row scale actually matches its codes.

    :func:`int8_pair` draws the scale independently of the codes, so the
    dequantized weight is absurdly large. Harmless for layout tests, but a test
    that needs a layer output and a small LoRA add-on to be comparable in BF16
    needs weights of a plausible magnitude.
    """
    weight = torch.randn(*shape) * sigma
    scale = (weight.abs().amax(dim=1, keepdim=True) / 127).to(torch.float32)
    qweight = (weight / scale).round().clamp_(-127, 127).to(torch.int8)
    return qweight, scale


def wrapped_int8_tensor(
    convrot: bool = True, groupsize: int = 256, realistic: bool = False
):
    """A ready-made ``TensorWiseINT8Layout`` QuantizedTensor matching :data:`TINY_DIM`."""
    qweight, scale = int8_realistic_pair() if realistic else int8_pair()
    return int8_qt(qweight, scale, convrot=convrot, groupsize=groupsize)


def wrapped_fp8_tensor():
    """A ready-made ``TensorCoreFP8Layout`` QuantizedTensor matching :data:`TINY_DIM`."""
    qweight, scale = fp8_pair()
    return fp8_qt(qweight, scale)


# ------------------------------------------------------------------- model key-sets

# Key-set name -> (owning model class or ``None`` for "must match nothing", keys).
# The ``*_wrapped`` variants are the same checkpoints repackaged under ComfyUI's
# generic ``model.diffusion_model.`` wrapper: detection must strip the prefix
# (or the model fails to resolve and another falsely claims it).
MODEL_KEYSETS: dict[str, tuple[Optional[type[DiffusionModel]], list[str]]] = {
    "anima": (
        AnimaModel,
        [
            "model.diffusion_model.blocks.0.adaln_modulation_self_attn.1.weight",
            "model.diffusion_model.llm_adapter.layers.0.weight",
            "model.diffusion_model.x_embedder.linear.weight",
        ],
    ),
    # A generic adaLN DiT WITHOUT Anima's LLM adapter must not be claimed as Anima.
    "adaln_only": (
        None,
        [
            "model.diffusion_model.blocks.0.adaln_modulation_self_attn.1.weight",
            "model.diffusion_model.blocks.0.mlp.gate.weight",
        ],
    ),
    "krea2": (
        Krea2Model,
        [
            "x_embedder.linear.weight",
            "txtfusion.layerwise_blocks.0.attn.q_proj.weight",
            "blocks.0.mod.lin.weight",
            "txtmlp.1.weight",
        ],
    ),
    "krea2_wrapped": (
        Krea2Model,
        [
            "model.diffusion_model.x_embedder.linear.weight",
            "model.diffusion_model.txtfusion.layerwise_blocks.0.attn.q_proj.weight",
            "model.diffusion_model.blocks.0.mod.lin.weight",
            "model.diffusion_model.txtmlp.1.weight",
        ],
    ),
    # The two S3-DiTs are the same transformer, so the learned pad tokens Z-Image
    # ships are the whole separator: without them this key-set is a Ming-Image file.
    "zimage": (
        ZImageModel,
        [
            "x_embedder.weight",
            "x_pad_token",
            "cap_pad_token",
            "cap_embedder.1.weight",
            "context_refiner.0.attention_norm1.weight",
            "t_embedder.mlp.0.weight",
            "layers.0.attention_norm1.weight",
        ],
    ),
    "zimage_wrapped": (
        ZImageModel,
        [
            "model.diffusion_model.x_embedder.weight",
            "model.diffusion_model.x_pad_token",
            "model.diffusion_model.cap_embedder.1.weight",
            "model.diffusion_model.context_refiner.0.attention_norm1.weight",
            "model.diffusion_model.layers.0.attention_norm1.weight",
        ],
    ),
    # Ming-Image, bf16 release: legacy Lumina naming (``all_x_embedder["2-1"]``,
    # separate ``to_q/to_k/to_v``) and NO pad tokens.
    "ming_image": (
        MingImageModel,
        [
            "all_x_embedder.2-1.weight",
            "all_final_layer.2-1.linear.weight",
            "cap_embedder.1.weight",
            "context_refiner.0.attention.to_q.weight",
            "layers.0.attention.to_q.weight",
            "t_embedder.mlp.0.weight",
        ],
    ),
    "ming_image_wrapped": (
        MingImageModel,
        [
            "model.diffusion_model.all_x_embedder.2-1.weight",
            "model.diffusion_model.cap_embedder.1.weight",
            "model.diffusion_model.context_refiner.0.attention.to_q.weight",
            "model.diffusion_model.layers.0.attention.to_q.weight",
        ],
    ),
    # Ming-Image, int8-convrot release: already fused, and named EXACTLY like
    # Z-Image apart from the missing pad tokens — the detection trap of this family.
    "ming_image_int8": (
        MingImageModel,
        [
            "x_embedder.weight",
            "cap_embedder.1.weight",
            "context_refiner.0.attention.qkv.weight",
            "layers.0.attention.qkv.weight",
            "layers.0.attention.q_norm.weight",
            "final_layer.linear.weight",
        ],
    ),
    "flux_klein": (
        FluxKleinModel,
        [
            "double_stream_modulation_img.lin.weight",
            "double_stream_modulation_txt.lin.weight",
            "single_stream_modulation.lin.weight",
            "img_in.weight",
            "txt_in.weight",
            "final_layer.adaLN_modulation.1.weight",
        ],
    ),
    "flux_klein_wrapped": (
        FluxKleinModel,
        [
            "model.diffusion_model.double_stream_modulation_img.lin.weight",
            "model.diffusion_model.double_stream_modulation_txt.lin.weight",
            "model.diffusion_model.single_stream_modulation.lin.weight",
            "model.diffusion_model.img_in.weight",
            "model.diffusion_model.final_layer.adaLN_modulation.1.weight",
        ],
    ),
    # Flux.3: the per-mode blocks and modulations are its own, and the flow-map
    # ``ref_time_in`` / split q/k/v variants change nothing about that fingerprint.
    "flux3": (
        Flux3Model,
        [
            "content_mode_blocks.image.0.attn_out.weight",
            "content_mode_blocks.image.0.qkv.weight",
            "content_mode_blocks.image_cond.0.qkv.weight",
            "txt_mode_blocks.0.mlp_in.weight",
            "single_blocks.0.qkv.weight",
            "early_stream_modulations.image_cond.lin.weight",
            "single_stream_modulations.txt.lin.weight",
            "emb_in.image.weight",
            "emb_in.image_cond.weight",
            "time_in.in_layer.weight",
            "ref_time_in.in_layer.weight",
            "txt_in.weight",
            "final_layer.image.linear.weight",
        ],
    ),
    "flux3_wrapped": (
        Flux3Model,
        [
            "model.diffusion_model.content_mode_blocks.image.0.attn_out.weight",
            "model.diffusion_model.single_blocks.0.qkv.weight",
            "model.diffusion_model.single_stream_modulations.txt.lin.weight",
            "model.diffusion_model.emb_in.image.weight",
            "model.diffusion_model.final_layer.image.linear.weight",
            "model.diffusion_model.txt_in.weight",
            "model.diffusion_model.txt_mode_blocks.0.mlp_in.weight",
        ],
    ),
    # MOSS-Image runs one joint stream, so its shared block modulation and its fused
    # up/gate FFN are the whole fingerprint.
    "moss_image": (
        MossImageModel,
        [
            "video_embedder.weight",
            "text_embedder.proj.weight",
            "text_embedder.blocks.1.qkv.weight",
            "time_embedding.0.weight",
            "shared_block_modulation.weight",
            "layers.0.proj.qkv.weight",
            "layers.0.proj.ffn_up_gate.weight",
            "layers.41.proj.ffn_down.weight",
            "layers.0.q_norm.weight",
            "final_norm_video.weight",
            "final_linear_video.weight",
            "video_head_modulation.weight",
        ],
    ),
    "moss_image_wrapped": (
        MossImageModel,
        [
            "model.diffusion_model.video_embedder.weight",
            "model.diffusion_model.shared_block_modulation.weight",
            "model.diffusion_model.layers.0.proj.ffn_up_gate.weight",
            "model.diffusion_model.layers.41.proj.qkv.weight",
            "model.diffusion_model.final_linear_video.weight",
            "model.diffusion_model.text_embedder.proj.weight",
            "model.diffusion_model.video_head_modulation.weight",
            "model.diffusion_model.layers.0.q_norm.weight",
            "model.diffusion_model.time_embedding.0.weight",
        ],
    ),
    "qwen_image": (
        QwenImageModel,
        [
            "img_in.weight",
            "txt_in.weight",
            "time_text_embed.timestep_embedder.linear_1.weight",
            "transformer_blocks.0.attn.to_q.weight",
            "transformer_blocks.0.attn.add_q_proj.weight",
            "transformer_blocks.0.img_mlp.net.2.weight",
            "transformer_blocks.59.attn.to_q.weight",
            "norm_out.linear.weight",
            "proj_out.weight",
        ],
    ),
    "qwen_image_wrapped": (
        QwenImageModel,
        [
            "model.diffusion_model.img_in.weight",
            "model.diffusion_model.txt_in.weight",
            "model.diffusion_model.time_text_embed.timestep_embedder.linear_1.weight",
            "model.diffusion_model.transformer_blocks.0.attn.to_q.weight",
            "model.diffusion_model.transformer_blocks.0.attn.add_q_proj.weight",
            "model.diffusion_model.transformer_blocks.0.img_mlp.net.2.weight",
            "model.diffusion_model.transformer_blocks.59.attn.to_q.weight",
            "model.diffusion_model.norm_out.linear.weight",
            "model.diffusion_model.proj_out.weight",
        ],
    ),
    # Mage-Flow IS the Qwen-Image block, at 12 layers instead of 60: the depth in the
    # key-set is the only thing that separates the two (see dit/qwen_image/keys.py).
    "mage_flow": (
        MageFlowModel,
        [
            "img_in.weight",
            "txt_in.weight",
            "time_text_embed.timestep_embedder.linear_1.weight",
            "txt_norm.weight",
            "transformer_blocks.0.attn.add_q_proj.weight",
            "transformer_blocks.0.img_mlp.net.2.weight",
            "transformer_blocks.11.attn.to_q.weight",
            "transformer_blocks.0.attn.norm_q.weight",
            "norm_out.linear.weight",
            "proj_out.weight",
        ],
    ),
    "mage_flow_wrapped": (
        MageFlowModel,
        [
            "model.diffusion_model.img_in.weight",
            "model.diffusion_model.txt_in.weight",
            "model.diffusion_model.time_text_embed.timestep_embedder.linear_1.weight",
            "model.diffusion_model.txt_norm.weight",
            "model.diffusion_model.transformer_blocks.0.attn.add_q_proj.weight",
            "model.diffusion_model.transformer_blocks.0.img_mlp.net.2.weight",
            "model.diffusion_model.transformer_blocks.11.attn.to_q.weight",
            "model.diffusion_model.transformer_blocks.0.attn.norm_q.weight",
            "model.diffusion_model.norm_out.linear.weight",
            "model.diffusion_model.proj_out.weight",
        ],
    ),
    "qwen_image21": (
        QwenImage21Model,
        [
            "img_in.weight",
            "proj_out.weight",
            "modulation.1.weight",
            "txt_in.text_norm.weight",
            "txt_in.in_layer.weight",
            "time_text_embed.timestep_embedder.linear_1.weight",
            "transformer_blocks.0.attn.norm_q.weight",
            "transformer_blocks.0.attn.to_q.weight",
            "transformer_blocks.0.img_mlp.gate_up.weight",
        ],
    ),
    "qwen_image21_wrapped": (
        QwenImage21Model,
        [
            "model.diffusion_model.img_in.weight",
            "model.diffusion_model.proj_out.weight",
            "model.diffusion_model.modulation.1.weight",
            "model.diffusion_model.txt_in.text_norm.weight",
            "model.diffusion_model.time_text_embed.timestep_embedder.linear_1.weight",
            "model.diffusion_model.transformer_blocks.0.attn.norm_q.weight",
            "model.diffusion_model.transformer_blocks.0.img_mlp.gate_up.weight",
        ],
    ),
    # The two Qwen-Images share the img_in / txt_in / time_text_embed prefixes: the
    # detection matrix below pins down that neither claims the other's key-set.
    # The same matrix is what keeps Mage-Flow (12 blocks) out of Qwen-Image's 60.
    # Fibo 2.0 shares the fused self-attention and the bare head with the Lumina-Next
    # models; the Perceiver's queries are the whole fingerprint.
    "fibo2": (
        Fibo2Model,
        [
            "perceiver.latent_queries",
            "perceiver.layers.0.cross_attention.to_kv.weight",
            "noise_refiner.0.attention.qkv.weight",
            "layers.0.attention.qkv.weight",
            "layers.0.attention.q_norm.weight",
            "layers.0.adaLN_modulation.0.weight",
            "layers.6.cross_attn_gate",
            "layers.0.feed_forward.w13.weight",
            "t_embedder.mlp.0.weight",
            "final_layer.linear.weight",
        ],
    ),
    "fibo2_wrapped": (
        Fibo2Model,
        [
            "model.diffusion_model.perceiver.latent_queries",
            "model.diffusion_model.layers.0.attention.qkv.weight",
            "model.diffusion_model.layers.0.adaLN_modulation.0.weight",
            "model.diffusion_model.layers.0.feed_forward.w13.weight",
            "model.diffusion_model.perceiver.layers.0.cross_attention.norm_q.weight",
            "model.diffusion_model.t_embedder.mlp.0.weight",
            "model.diffusion_model.final_layer.linear.weight",
            "model.diffusion_model.perceiver.layers.0.cross_attention.to_kv.weight",
        ],
    ),
    # The un-fused SwiGLU spelling is the same model: an export that stores w1/w3
    # apart must still resolve to it.
    "fibo2_split_ffn": (
        Fibo2Model,
        [
            "perceiver.latent_queries",
            "layers.0.attention.qkv.weight",
            "layers.0.adaLN_modulation.0.weight",
            "layers.0.feed_forward.w1.weight",
            "layers.0.feed_forward.w3.weight",
            "perceiver.layers.0.cross_attention.to_kv.weight",
            "t_embedder.mlp.0.weight",
            "final_layer.linear.weight",
        ],
    ),
    # Ideogram 4.6: the fused qkv and bare head are the Lumina family's, but the
    # reference projection and the two indicator tables are its own — the whole
    # separator from the Ideogram 4 key-set below.
    "ideogram46": (
        Ideogram46Model,
        [
            "ref_latent_proj.weight",
            "input_proj.weight",
            "llm_cond_norm.weight",
            "adaln_proj.weight",
            "embed_image_indicator.weight",
            "reference_latent_indicator.weight",
            "t_embedding.mlp_in.weight",
            "layers.0.attention.qkv.weight",
            "layers.0.attention.norm_q.weight",
            "final_layer.linear.weight",
        ],
    ),
    "ideogram46_wrapped": (
        Ideogram46Model,
        [
            "model.diffusion_model.ref_latent_proj.weight",
            "model.diffusion_model.input_proj.weight",
            "model.diffusion_model.llm_cond_norm.weight",
            "model.diffusion_model.adaln_proj.weight",
            "model.diffusion_model.embed_image_indicator.weight",
            "model.diffusion_model.reference_latent_indicator.weight",
            "model.diffusion_model.t_embedding.mlp_in.weight",
            "model.diffusion_model.layers.0.attention.qkv.weight",
            "model.diffusion_model.layers.0.attention.norm_q.weight",
            "model.diffusion_model.final_layer.linear.weight",
        ],
    ),
    # Ideogram 4 — the same family one release back, conditioning on references through
    # no such projection. This engine does not serve it, and 4.6's loader refuses its
    # files rather than build a DiT with a reference path and no weights to fill it.
    "ideogram4": (
        None,
        [
            "input_proj.weight",
            "llm_cond_norm.weight",
            "adaln_proj.weight",
            "embed_image_indicator.weight",
            "t_embedding.mlp_in.weight",
            "layers.0.attention.qkv.weight",
            "layers.0.attention.norm_q.weight",
            "final_layer.linear.weight",
        ],
    ),
    # The packed H3 DiT without an audio stream. The video sibling shares every key but
    # ``audio_patch_proj``, and is claimed by nobody here rather than by this adapter.
    "h3_image": (
        H3ImageModel,
        [
            "video_patch_proj.weight",
            "condition_proj.weight",
            "blocks.0.attn.qkv_proj.weight",
            "final_layer.video_out.weight",
            "adaln_t_table",
            "rope.inv_freq",
            "blocks.0.attn.q_norm.weight",
            "blocks.0.mlp.fc2.weight",
        ],
    ),
    "h3_image_wrapped": (
        H3ImageModel,
        [
            "model.diffusion_model.video_patch_proj.weight",
            "model.diffusion_model.condition_proj.weight",
            "model.diffusion_model.blocks.0.attn.qkv_proj.weight",
            "model.diffusion_model.final_layer.video_out.weight",
            "model.diffusion_model.adaln_t_table",
            "model.diffusion_model.rope.inv_freq",
            "model.diffusion_model.blocks.0.attn.q_norm.weight",
            "model.diffusion_model.blocks.0.mlp.fc2.weight",
        ],
    ),
    "h3_video": (
        None,
        [
            "video_patch_proj.weight",
            "audio_patch_proj.weight",
            "condition_proj.weight",
            "final_layer.audio_out.weight",
        ],
    ),
    "wan22": (
        Wan22Model,
        [
            "patch_embedding.weight",
            "blocks.0.self_attn.q.weight",
            "text_embedding.0.weight",
            "blocks.0.ffn.0.weight",
            "head.head.weight",
            "time_embedding.0.weight",
        ],
    ),
    # LTX audiovisual key signatures, in original and Comfy-wrapped files.
    "ltx23": (LTX23Video, [
        "patchify_proj.weight",
        "audio_patchify_proj.weight",
    ]),
    "ltx23_wrapped": (LTX23Video, [
        "model.diffusion_model.patchify_proj.weight",
        "model.diffusion_model.audio_patchify_proj.weight",
    ]),
    "ltx25": (LTX25Video, [
        "patchify_proj.weight",
        "audio_patchify_proj.weight",
        "keyframes_abs_pos_embedding",
    ]),
    "ltx25_wrapped": (LTX25Video, [
        "model.diffusion_model.patchify_proj.weight",
        "model.diffusion_model.audio_patchify_proj.weight",
        "model.diffusion_model.keyframes_abs_pos_embedding",
    ]),
    "hunyuan3d21": (
        Hunyuan3D21ShapeModel,
        [
            "model.t_embedder.mlp.2.weight",
            "model.blocks.0.attn1.k_norm.weight",
            "conditioner.main_image_encoder.model.embeddings.patch_embeddings.projection.weight",
            "vae.post_kl.weight",
        ],
    ),
    "unknown": (None, ["some.random.key", "blocks.0.attn.gate.weight"]),
}

KEYSET_IDS = sorted(MODEL_KEYSETS)
CATALOG_IDS = [cls.name for cls in MODEL_CATALOG]
# The contracts only the image medium answers to: a latent upscaler, and a sampler in
# the class defaults (a video variant carries its own recipe, layered at resolve time).
IMAGE_CATALOG = [cls for cls in MODEL_CATALOG if cls.MEDIUM == "image"]
IMAGE_CATALOG_IDS = [cls.name for cls in IMAGE_CATALOG]


# ------------------------------------------------------------------------ stub models


class StubLatentUpscaler(LatentUpscaler):
    """A mock latent upscaler: the interface with no strategy, weights or device.

    Pipeline tests must not care *how* the latent gets bigger, so this stands in
    for any ``LatentUpscaler``: it grows the latent by ``scale`` and returns a
    constant value, which lets a test reproduce the refine's input exactly.
    ``calls`` counts invocations (i.e. that the pipeline asked at all, and once).
    """

    def __init__(self, scale: int, value: float = 0.5):
        self.scale = scale
        self.value = value
        self.calls = 0

    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        h, w = latents.shape[-2:]
        # Whatever leads the spatial grid stays put: a clip latent has a frame axis and a
        # spatial pass does not touch it.
        return torch.full(
            (*latents.shape[:-2], self.scale * h, self.scale * w),
            self.value,
            dtype=latents.dtype,
            device=latents.device,
        )


class StubVideo(VideoModel):
    """A weight-free video adapter: enough of a codec and a DiT to drive a controller.

    Its latent is the canonical 5D form, ``[1, 4, T, H/8, W/8]``, at a temporal
    compression of 4 and one frame decoded per latent frame. Kernels answer zero, so a
    test sees orchestration — staging, progress, cancellation, teardown — without maths.
    """

    name = "stub-video"
    DEFAULT_PREFS = {**VideoModel.DEFAULT_PREFS, "width": 64, "height": 64,
                     "frames": 5, "fps": 8, "steps": 2, "guidance_scale": 1.0,
                     "sampler": "euler", "flow_shift": 5.0}
    Z_DIM = 4
    SCALE = 8

    def __init__(self, *, config):
        super().__init__(config=config)
        self.dit = torch.nn.Linear(1, 1)
        self.calls = Counter()

    @staticmethod
    def detect(_checkpoint):
        return False

    def _clear_weights(self):
        self.dit = None

    def encode_prompt(self, args):
        self.calls["encode_prompt"] += 1
        self.encode_prompt_args = args
        return Conditioning(cond=torch.zeros(1, 2, 4),
                            null=torch.zeros(1, 2, 4) if args.guidance_scale > 1 else None)

    def init_latents(self, params):
        self.calls["init_latents"] += 1
        return torch.zeros(1, self.Z_DIM, (params.frames - 1) // 4 + 1,
                           params.height // self.SCALE, params.width // self.SCALE)

    def schedule(self, params):
        grid = torch.linspace(1.0, 0.0, params.steps + 1)
        return [Step(t=grid[i], delta=grid[i] - grid[i + 1]) for i in range(params.steps)]

    def denoise_step(self, latents, t, cond, guidance_scale, i):
        self.calls["denoise_step"] += 1
        return torch.zeros_like(latents)

    def encode_reference(self, pixels):
        self.calls["encode_reference"] += 1
        return torch.zeros(1, self.Z_DIM, 1, pixels.shape[-2] // self.SCALE,
                           pixels.shape[-1] // self.SCALE)

    def decode_frames(self, latents, params):
        for _ in range(latents.shape[2]):
            yield torch.zeros(3, latents.shape[3] * self.SCALE,
                              latents.shape[4] * self.SCALE)


# A transform for the stubs to name, so a stub reaches its mock by the road an
# adapter takes rather than by overriding it.
STRATEGIES["test:mock"] = Strategy(
    2, lambda model, spec: StubLatentUpscaler(spec.resolved_scale))


class StubModel(PixelModel):
    """A fully functional weight-free adapter for pipeline/sampler tests.

    Every kernel is real enough to drive the pipeline end to end on CPU fp32 and
    every one of them is counted in ``self.calls`` so cache behaviour, call
    counts and the refine schedule are directly observable.
    """

    name = "stub"
    DEFAULT_PREFS = {
        **PixelModel.DEFAULT_PREFS,
        "width": 64,
        "height": 64,
        "steps": 2,
        "guidance_scale": 1.0,
        "sampler": "euler",
    }
    # Stub-local latent geometry: a real adapter reads these off its VAE
    # (``vae.z_dim`` / ``vae.spatial_compression``), which this stub has none of.
    LATENT_CHANNELS = 4
    _VAE_SCALE = 8
    REF_METHODS = LATENT_REF_METHODS
    LATENT_UPSCALE = UpscalerSpec("test:mock",
                                 refine=Refine(ladder=(0.1, 0.0)))

    def __init__(
        self,
        *,
        config: Optional[ModelConfig] = None,
        capabilities: Optional[dict] = None,
        lora_dir: Optional[str] = None,
    ):
        super().__init__(
            config=config
            or ModelConfig(
                dit_paths={"": "dit"}, vae_path="vae", text_encoder_path="te",
                offload_device="cpu", device="cpu", dtype=torch.float32, lora_dir=lora_dir,
                # No file behind the path: the header the adapter reads is stated here.
                headers={"": header_of(["weight"])},
            )
        )
        if capabilities is not None:
            self.CAPABILITIES = {**self.CAPABILITIES, **capabilities}
        self.calls: Counter = Counter()
        self.dit = torch.nn.Identity()  # ``switch_loras`` is handed this module
        self.sizes: list[tuple[int, int]] = []
        self.params_seen: list[SamplingParams] = []
        # ``prepare_latent`` / ``switch_loras`` call log (see those methods).
        self.prepared: list[dict] = []
        self.lora_switches: list[Optional[list]] = []
        self.encode_prompt_args = None

    # ---------------------------------------------------------------- kernels
    def encode_prompt(self, args) -> Conditioning:
        self.calls["encode_prompt"] += 1
        self.encode_prompt_args = args
        return Conditioning(cond=torch.zeros(1, 4, 8), null=None)

    def fuse_text(self, cond):
        self.calls["fuse_text"] += 1
        return cond

    def init_latents(self, params: SamplingParams) -> torch.Tensor:
        self.calls["init_latents"] += 1
        self.sizes.append((params.width, params.height))
        gen = torch.Generator(device="cpu").manual_seed(params.seed)
        return torch.randn(
            1,
            self.LATENT_CHANNELS,
            params.height // self._VAE_SCALE,
            params.width // self._VAE_SCALE,
            generator=gen,
        )

    def prepare_latent(self, latents, cond, params, ref=None, ref_method="index"):
        self.calls["prepare_latent"] += 1
        self.prepared.append({"latents": latents, "ref": ref, "method": ref_method})
        return latents

    def schedule(self, params: SamplingParams) -> list[Step]:
        self.calls["schedule"] += 1
        self.params_seen.append(params)
        grid = torch.linspace(1.0, 0.0, params.steps + 1)
        return [
            Step(t=grid[i], delta=grid[i] - grid[i + 1]) for i in range(params.steps)
        ]

    def denoise_step(self, latents, t, cond, guidance_scale, i):
        self.calls["denoise_step"] += 1
        return torch.zeros_like(latents)

    def encode_reference(self, pixels):
        self.calls["encode_reference"] += 1
        return pixels.unsqueeze(0).float()  # [1, C, H, W]

    def decode(self, latents):
        self.calls["decode"] += 1
        h, w = latents.shape[-2:]
        return torch.zeros(3, h * self._VAE_SCALE, w * self._VAE_SCALE)

    def switch_loras(self, lora_specs, module, role=DEFAULT_LORA_ROLE):
        self.calls["switch_loras"] += 1
        self.lora_switches.append(list(lora_specs) if lora_specs else None)
        return super().switch_loras(lora_specs, module, role)


class EditingStubModel(StubModel):
    """A stub that answers the image medium's ``i2i`` mode, by latent or by tower."""

    CAPABILITIES = {**StubModel.CAPABILITIES,
                    "image": {**StubModel.CAPABILITIES["image"], "i2i": True}}
    REF_METHODS = LATENT_REF_METHODS + (VISION_REF_METHOD,)


class VisionReferenceStubModel(StubModel):
    """A stub whose only way with a picture is to have the conditioner read it: no
    reference method of the latent kind, so the VAE stage never runs."""

    DEFAULT_PREFS = {**StubModel.DEFAULT_PREFS, "ref_method": VISION_REF_METHOD}

    CAPABILITIES = {**StubModel.CAPABILITIES,
                    "image": {**StubModel.CAPABILITIES["image"], "i2i": True}}
    REF_METHODS = (VISION_REF_METHOD,)


# ---------------------------------------------------------------------------- fixtures


@pytest.fixture
def stub_model_cls():
    """The minimal concrete :class:`DiffusionModel` subclass.

    Use ``object.__new__(cls)`` to get an instance without ``__init__`` when only
    the pure helper methods are under test.
    """

    class _Stub(DiffusionModel):
        name = "test"

        def encode_prompt(self, args):
            pass

        def init_latents(self, params):
            pass

        def schedule(self, params):
            pass

        def denoise_step(self, latents, t, cond, guidance_scale, i):
            pass

    return _Stub


# --------------------------------------------------------------------- tiny Qwen3-VL
#
# A conditioner at a width a CPU test can afford. Reduced from a vendored release
# config rather than written out, so it cannot drift from the fields a real one has.

TINY_HIDDEN = 64
TINY_LAYERS = 5


def tiny_qwen_config():
    """A vendored Qwen3-VL conditioner config shrunk to CPU size: 64-wide text, five
    layers, and a two-layer vision tower whose merger lands on the same width.
    """
    import copy

    from transformers import Qwen3VLConfig

    from thenoise.utils.qwen_configs import QWEN3_VL_32B_H3_CONFIG

    config = Qwen3VLConfig.from_dict(copy.deepcopy(QWEN3_VL_32B_H3_CONFIG))
    for name, value in {
        "hidden_size": TINY_HIDDEN, "num_hidden_layers": TINY_LAYERS,
        "num_attention_heads": 4, "num_key_value_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 4096,
    }.items():
        setattr(config.text_config, name, value)
    for name, value in {
        "depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
        "out_hidden_size": TINY_HIDDEN,
    }.items():
        setattr(config.vision_config, name, value)
    return config


def resolves_to(cls):
    """A stand-in for ``models.resolve``: a header saying ``cls`` claimed the file.

    Tests that install a fake catalog answer the lookup itself, since the real one
    would need the file to exist.
    """
    return lambda path: header_of(["weight"], path=path, model_cls=cls)


@pytest.fixture
def fake_model_cls():
    """Factory for stand-in entries of ``thenoise.models.MODEL_CATALOG``.

    ``make(name=..., constructed=list)`` returns a class whose ``__init__`` records
    the kwargs it was built with (that is what the runtime hands to an adapter).
    """

    def make(name: str = "fake", constructed: Optional[list] = None, **attrs):
        def __init__(self, **kwargs):
            if constructed is not None:
                constructed.append(kwargs)

        namespace = {
            "name": name,
            "MEDIUM": "image",
            "REQUIRED_COMPONENTS": ("vae", "text_encoder"),
            "COMPONENT_ROLES": (),
            "__init__": __init__,
            "detect": classmethod(lambda cls, header: False),
            # A catalog entry answers for its own DiT files and releases its own state;
            # these stand-ins have no opinions, and the adapter tests cover the real hooks.
            "validate_paths": classmethod(lambda cls, dit_paths: None),
            "unload": lambda self: None,
            # A model that declares no capability; tests override it via ``**attrs``.
            "CAPABILITIES": {},
            "upscale_capability": lambda self: False,
            "REF_METHODS": (),
            "default_prefs": {"optimizations": DEFAULT_OPTIMIZATIONS},
            "optimizations_supported": lambda self: DEFAULT_OPTIMIZATIONS,
            "resolve_optimizations": lambda self, requested: (
                tuple(requested) if requested is not None
                else DEFAULT_OPTIMIZATIONS),
            **attrs,
        }
        return type("FakeModel", (), namespace)

    return make


@pytest.fixture
def stub_model():
    """A fresh :class:`StubModel` (weight-free, CPU, fp32)."""
    return StubModel()


@pytest.fixture
def editing_stub_model():
    """A fresh :class:`StubModel` with the ``edit`` capability enabled."""
    return EditingStubModel()


@pytest.fixture(scope="module")
def flux2_vae():
    """One random-init Flux.2 VAE per module (building it costs ~0.2s)."""
    return AutoencoderKLFlux2().eval().requires_grad_(False)


# For a test that asks a real card, not the figures ``stub_room`` supplies: a CPU-only
# torch raises here.
cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="a CUDA device")


@pytest.fixture
def compilation_on(monkeypatch):
    """Pin the switch ``device.compile_supported`` reads.

    ``TORCHDYNAMO_DISABLE`` is read once, at import, and the assignment above happens
    after thenoise is already imported, so what a module saw depends on the ambient
    environment. Tests of a device's compile support, or of a Triton kernel, say so.
    """
    monkeypatch.setattr(device_mod, "_compilation", True)


def pytest_addoption(parser):
    parser.addoption(
        "--compile-audit", action="store_true",
        help="count graph breaks of compiled blocks against pinned baselines (slow; run near release)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--compile-audit"):
        return
    skip = pytest.mark.skip(reason="compile audit: --compile-audit near release")
    for item in items:
        if "compile_audit" in item.keywords:
            item.add_marker(skip)


def capture_region_calls(run):
    """The first genuine call of every ``compile_block`` region that ``run()``
    performs, keyed by registry name: key -> ``(module, args, kwargs)``.

    Captured eager (the suite's environment), so the arguments are the ones
    the model itself built. Only ``nn.Module.__call__`` entries are visible;
    a region invoked as a plain method is audited inside the replay of the
    region that calls it.
    """
    from thenoise.utils.block_compile import REGIONS

    found = {}

    def record(module, args):
        key = f"{type(module).__module__}.{type(module).__name__}.forward"
        if key in REGIONS and key not in found:
            found[key] = (module, args, {})

    handle = torch.nn.modules.module.register_module_forward_pre_hook(record)
    try:
        with torch.no_grad():
            run()
    finally:
        handle.remove()
    return found


def assert_breaks_as_declared(monkeypatch, block, args, kwargs=None, method="forward"):
    """Trace one genuine call of the region and require its graph-break count
    to equal the baseline pinned at the site.

    ``explain`` counts through breaks instead of failing on them, so a single
    measurement serves the ``breaks=0`` contract and the baselines of breaky
    regions alike.
    """
    from thenoise.utils.block_compile import REGIONS

    key = f"{type(block).__module__}.{type(block).__name__}.{method}"
    assert key in REGIONS, f"{key} declares no compile_block baseline"

    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    torch._dynamo.reset()
    try:
        with torch.no_grad():
            traced = torch._dynamo.explain(getattr(block, method))(*(args or ()), **(kwargs or {}))
    finally:
        torch._dynamo.reset()

    expected = REGIONS[key]
    reasons = [str(r)[:160] for r in traced.break_reasons] if traced.graph_break_count else []
    assert traced.graph_break_count == expected, (
        f"{key}: baseline breaks={expected}, traced {traced.graph_count} graph(s) "
        f"with {traced.graph_break_count} break(s)" + "".join(f"\n  {r}" for r in reasons))


def stub_room(monkeypatch, free, *, total=None, reserved: int = 0, live: int = 0) -> None:
    """The room a CUDA device reports: driver ``free``, allocator ``reserved``/``live``.
    ``free`` and ``total`` both None for a device that quotes nothing.
    """
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr("thenoise.utils.device.get_free_memory", lambda _dev: free)
    monkeypatch.setattr("thenoise.utils.device.get_device_memory", lambda _dev: total)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: live)


def kernels_at(*widths: int):
    """A stand-in for ``sol_attention.available`` on a device with sol kernels at these
    head widths. Which widths a device has is the backend's answer, so a test states the set
    rather than that some kernel exists.
    """
    return lambda device, head_dim: head_dim in widths


class TrackedModule(torch.nn.Module):
    """Weights parked on ``meta`` at a stated size, plus a log of every device move.

    ``meta`` makes an offload legal where there is no device, and a meta tensor still
    reports the byte size a placement decision reads. ``device`` is what the manager is
    *told* the module sits on, spelled as the manager spells its own.
    """

    def __init__(self, nbytes: int, device: str = "meta"):
        super().__init__()
        self.p = torch.nn.Parameter(torch.empty(max(nbytes // 4, 1), device="meta"))
        self._at = torch.device(device)
        self.moves: list[str] = []

    @property
    def device(self):
        return self._at

    def to(self, device=None, *args, **kwargs):  # noqa: D102
        self._at = torch.device(device)
        self.moves.append(self._at.type)
        return self


# ------------------------------------------------------------------------ mesh helpers


def volume_of(sdf, resolution: int = 64, bounds: float = 1.0, level: float = 0.0,
              start: int = 8):
    """The surface of ``sdf`` cut on the host, at a resolution a test can afford."""
    from thenoise.mesh.extract import extract_surface
    from thenoise.mesh.octree import sample_sdf

    return extract_surface(sample_sdf(sdf, resolution, device="cpu", bounds=bounds,
                                      level=level, start=start))


def sphere_cut(resolution: int = 64, radius: float = 0.4):
    """A real cut of a sphere: closed, outward, and rough the way a cut is."""
    return volume_of(lambda points: points.norm(dim=-1) - radius, resolution)


def tetra(centre=(3.0, 3.0, 3.0), size: float = 0.05):
    """A closed piece of its own, nowhere near the origin."""
    from thenoise.mesh.extract import Mesh

    corners = torch.tensor([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]],
                           dtype=torch.float32) * size
    corners += torch.tensor(centre, dtype=torch.float32)
    faces = torch.tensor([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]], dtype=torch.long)
    return Mesh(corners, faces)


def beside_the_shape(shape, piece):
    """Two meshes joined without sharing a point, so they stay two pieces."""
    from thenoise.mesh.extract import Mesh

    return Mesh(torch.cat((shape.vertices, piece.vertices)),
                torch.cat((shape.faces, piece.faces + len(shape.vertices))))


def cut_with_junk(resolution: int = 32):
    """A sphere with a small closed piece beside it: a cut with something to throw away."""
    return beside_the_shape(sphere_cut(resolution), tetra())


def edge_multiplicity(faces) -> torch.Tensor:
    """How many faces share each edge: two everywhere but at a hole's rim."""
    pairs = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    span = int(faces.max().item()) + 1
    keys = pairs.min(dim=1).values * span + pairs.max(dim=1).values
    return torch.unique(keys, return_counts=True)[1]


# ----------------------------------------------------------------- a transform with weights


class StubNetUpscaler(StubLatentUpscaler):
    """The mock transform with a network of its own, so the residency of a lazily built
    net can be tested without a checkpoint.
    """

    def __init__(self, scale: int, nbytes: int = 4096):
        super().__init__(scale)
        self.net = TrackedModule(nbytes, device="meta")
        self.components = {UPSCALER_ROLE: self.net}


# ---------------------------------------------------------------------------- recipes


def recipe_file(directory: Path, name: str = "user.Test", stem: str = "",
                **over) -> Path:
    """One recipe written out, with the fields every recipe has. Returns its file."""
    document = {"model_name": name, "recipe": "thenoise", "source": "huggingface",
                "checkpoints": {"main": "org/repo:dit/main.safetensors",
                                "vae": "org/repo:vae/vae.safetensors"},
                "labels": ["custom", "image"], "size": 1.25,
                "recipe_options": {"steps": 8}}
    document.update(over)
    path = directory / "family" / f"{stem or without_prefix(name)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document))
    return path


@pytest.fixture
def no_shipped_recipes(monkeypatch):
    """Close off the recipes shipped with the tree, so an index holds only the test's."""
    monkeypatch.setattr("thenoise.store.recipes.built_in_dir", lambda: None)



def models_args(tmp_path, action: str = "list", *, name: str = "", extra: str = "",
                as_name: str = "", into: str = "", as_json: bool = False,
                dry_run: bool = False, variant: str = "", keep=(), recipe_dir=None,
                store_dir=None):
    """The arguments `run_models` reads, in the shape `cli.py`\'s parser gives them.

    Started from the parser rather than written out, so a flag added there cannot leave a
    test asserting the behaviour of a command that no longer takes it.
    """
    from thenoise.cli import build_parser

    args = build_parser().parse_args(["models", action])
    for key, value in (("name", name), ("extra", extra), ("as_name", as_name),
                       ("into", into), ("json", as_json), ("dry_run", dry_run),
                       ("variant", variant), ("keep", list(keep)),
                       ("recipe_dir", [str(tmp_path)] if recipe_dir is None
                        else list(recipe_dir)),
                       ("store_dir", str(tmp_path / "store") if store_dir is None
                        else store_dir)):
        setattr(args, key, value)
    return args


def pool_manifest(directory: Path, name: str = "controlmaps", **over) -> Path:
    """One valid pool manifest, written out. ``over`` replaces a top-level field."""
    document = {
        "pool": name,
        "note": "Control-map checkpoints, one directory each.",
        "entries": [
            {"id": "small", "default": True, "note": "Enough at 1024.",
             "checkpoints": [{"repo": "org/depth-small",
                              "files": ["config.json", "model.safetensors"],
                              "directory": "depth_small", "size": 0.09}]},
            {"id": "pose", "note": "One entry, two checkpoints.",
             "checkpoints": [{"repo": "org/vitpose", "files": ["model.safetensors"],
                              "directory": "vitpose", "size": 0.32},
                             {"repo": "org/rtdetr", "files": ["model.safetensors"],
                              "directory": "rtdetr", "size": 0.08}]},
            {"id": "pose-r50", "checkpoints": [
                {"repo": "org/vitpose", "files": ["model.safetensors"],
                 "directory": "vitpose", "size": 0.32},
                {"repo": "org/rtdetr-large", "files": ["model.safetensors"],
                 "directory": "rtdetr_large", "size": 0.48}]},
        ],
    }
    document.update(over)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(document))
    return path


#: Every file the manifest above names, for a fake registry to price.
POOL_FILES = ["config.json", "model.safetensors"]


@pytest.fixture
def shipped_pools(tmp_path, monkeypatch):
    """The manifests a checkout ships, in a directory of their own: a test's pool is then
    its own, and the tree's ``pools/`` cannot decide an assertion."""
    where = tmp_path / "bundle" / "pools"
    where.mkdir(parents=True)
    monkeypatch.setattr("thenoise.store.pools.pools_dir", lambda *a, **kw: where)
    return where


@pytest.fixture
def no_shipped_pools(monkeypatch):
    """An install with no manifests at all: nothing to fetch, and no refusal either."""
    monkeypatch.setattr("thenoise.store.pools.pools_dir", lambda *a, **kw: None)


# ---------------------------------------------------------------------- the store


#: A commit hash of the right shape; the store's snapshot directory is named for one.
REVISION = "0123456789abcdef0123456789abcdef01234567"


def hub_file(root: Path, repo: str, path: str, *, linked: bool = True,
             revision: str = REVISION) -> Path:
    """One file in the store, as a downloader leaves it. Returns the snapshot path."""
    folder = root / f"models--{repo.replace('/', '--')}"
    target = folder / "snapshots" / revision / path
    target.parent.mkdir(parents=True, exist_ok=True)
    if linked:
        blob = folder / "blobs" / ("etag-of-" + path.replace("/", "-"))
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(b"weights")
        if not target.exists():
            os.symlink(os.path.relpath(blob, target.parent), target)
    else:
        target.write_bytes(b"weights")
    refs = folder / "refs" / "main"
    refs.parent.mkdir(parents=True, exist_ok=True)
    refs.write_text(revision)
    return target


class HubResponse:
    """Enough of an HTTP response for the hub's own exceptions to be built in a test."""

    headers = {}
    request = None
    status_code = 400
    url = "https://huggingface.co/api/models/org/repo"
    text = ""


def hub_error(kind, message="refused"):
    """A `huggingface_hub` error, with the response some of them want. An already-built
    exception — an `OSError`, the way a filesystem complains — passes through."""
    if isinstance(kind, BaseException):
        return kind
    if "response" in inspect.signature(kind.__init__).parameters:
        return kind(message, response=HubResponse())
    return kind(message)


class FakeHub:
    """`hf_hub_download` for tests: a dry run answers sizes, a real call writes the
    layout the library writes, through the progress class it is handed.

    `missing` is which paths the store lacks, `raises` which path raises what. The
    transfer leaves a `.incomplete` scratch file and moves it only at the end, so an
    aborted fetch leaves what a real one leaves.

    `local_dir=` is honoured as well, and writes the file there with no blob and no
    snapshot: that is how a pool of shared checkpoints is filled.
    """

    def __init__(self, sizes, missing=(), raises=None, chunks=4):
        self.sizes = dict(sizes)
        self.missing = set(missing)
        self.raises = dict(raises or {})
        self.chunks = chunks
        self.calls: list[tuple] = []

    def __call__(self, repo_id, filename, **kwargs):
        from huggingface_hub.file_download import DryRunFileInfo

        self.calls.append((repo_id, filename, kwargs))
        if filename in self.raises:
            raise self.raises[filename]
        size = self.sizes[filename]
        cached = filename not in self.missing
        if kwargs.get("dry_run"):
            return DryRunFileInfo(commit_hash=REVISION, file_size=size, filename=filename,
                                  local_path="", is_cached=cached,
                                  will_download=not cached)

        if local := kwargs.get("local_dir"):
            where = Path(local) / filename
            root = None
        else:
            root = Path(kwargs["cache_dir"])
            where = (root / f"models--{repo_id.replace('/', '--')}" / "blobs"
                     / ("etag-of-" + filename.replace("/", "-")))
        where.parent.mkdir(parents=True, exist_ok=True)
        scratch = where.with_name(where.name + ".01234567.incomplete")
        scratch.write_bytes(b"")
        step = max(1, size // self.chunks)
        bar = kwargs["tqdm_class"](desc=filename, total=size)
        try:
            for _ in range(self.chunks):
                bar.update(step)
        finally:
            bar.close()
        scratch.unlink()
        if root is None:
            where.write_bytes(b"weights")
            return str(where)
        hub_file(root, repo_id, filename)
        return str(root)

    def asked(self, filename: str) -> list[str]:
        """What the fake was called for `filename` with: dry runs and fetches apart."""
        return ["dry" if kwargs.get("dry_run") else "fetch"
                for repo, path, kwargs in self.calls if path == filename]

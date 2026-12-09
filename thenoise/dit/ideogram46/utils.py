"""Ideogram 4.6 DiT loading: geometry out of the safetensors header.

Reading the knobs off the file lets an export of a different size load without touching
this package, and turns a wrong checkpoint into a clear message rather than a shape error
halfway through the load. :data:`IDEOGRAM46_SIGNATURE` is what the catalog and this read
agree makes a file Ideogram 4.6 — and the one name in it that Ideogram 4 does not have is
what keeps a 4 file out of a loader that would build it with a reference path and no
weights to fill it.

The released exports store the block projections **fused** (``layers.<i>.attention.qkv``),
which is also this module's layout, and their INT8 pair carries the per-layer
``comfy_quant`` marker the shared loader reads for itself. The only naming difference to
bridge is the attention's QK norms, which the checkpoint calls ``norm_q``/``norm_k``.
"""
from __future__ import annotations

import logging
from typing import Union

import torch

from thenoise.dit.ideogram46.models import Ideogram46, Ideogram46Params
from thenoise.utils.loader import build_dit
from thenoise.utils.qk_norm import qk_norm_key_map
from thenoise.utils.safetensors import (
    Header,
    Signature,
    as_header,
    require_divisible,
)

logger = logging.getLogger(__name__)

RELAY_STORES = True

IDEOGRAM46_SIGNATURE = Signature(
    "Ideogram 4.6 DiT",
    keys=(
        #: The reference projection. Ideogram 4 conditions on latents through no such
        #: module, so its files carry no key here and this loader refuses them.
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
    ),
)


def detect_params(checkpoint: Union[str, Header]) -> Ideogram46Params:
    """Read the Ideogram 4.6 architecture knobs out of a checkpoint header."""
    header = as_header(checkpoint)
    header.require(IDEOGRAM46_SIGNATURE)

    emb_dim = header.shape("input_proj.weight")[0]
    head_dim = header.shape("layers.0.attention.norm_q.weight")[0]
    require_divisible(emb_dim, head_dim, "embedding width", "head dim")

    # The scalar embedder sinusoids into, and then reshapes within, one width: a file
    # whose `mlp_in` reads anything else needs two widths this module cannot name.
    sinusoid = header.shape("t_embedding.mlp_in.weight")
    if sinusoid[1] != emb_dim:
        raise ValueError(
            f"{header.path}: t_embedding.mlp_in reads {sinusoid[1]} channels, which is "
            f"not the model width ({emb_dim}) the sinusoid is computed at"
        )

    params = Ideogram46Params(
        num_heads=emb_dim // head_dim,
        head_dim=head_dim,
        num_layers=header.block_count("layers."),
        mlp_dim=header.shape("layers.0.feed_forward.w1.weight")[0],
        in_channels=header.shape("input_proj.weight")[1],
        adaln_dim=header.shape("adaln_proj.weight")[0],
        context_in_dim=header.shape("llm_cond_norm.weight")[0],
        ref_in_channels=header.shape("ref_latent_proj.weight")[1],
    )
    logger.info(
        "Ideogram 4.6 DiT: %d layers, %dx%d, mlp %d, latent %d, context %d, reference %d",
        params.num_layers, params.num_heads, params.head_dim, params.mlp_dim,
        params.in_channels, params.context_in_dim, params.ref_in_channels,
    )
    return params


def load_ideogram46_dit(
    checkpoint: Union[str, Header],
    params: Ideogram46Params,
    device: Union[str, torch.device],
    dtype: torch.dtype,
) -> Ideogram46:
    """Build the DiT on meta from the checkpoint's own geometry, then load its weights."""
    return build_dit(
        lambda: Ideogram46(params),
        checkpoint,
        device=device,
        dtype=dtype,
        key_map=lambda key: qk_norm_key_map(key, "norm_q", "norm_k"),
        relay_stores=RELAY_STORES,
    )


__all__ = ["IDEOGRAM46_SIGNATURE", "RELAY_STORES", "detect_params", "load_ideogram46_dit"]

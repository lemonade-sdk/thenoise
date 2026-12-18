#!/usr/bin/env python
"""Photograph the runtime cost of every DiT transformer block in the repo.

This is a *camera*, not a lab: it measures what the blocks in the working tree do
right now, prints a table and writes a JSON snapshot. There are deliberately no
A/B switches — nothing here patches a model, swaps an attention backend or
toggles compilation. Snapshot before a change, snapshot after it, and a regression is
a row: ``diff_bench.py`` is that diff, and it is the only way to read a snapshot.

The one axis in the photograph is the *weight format*, because both ends of it
ship: every model here has an int8-convrot recipe, so a block genuinely runs both,
and a camera that saw only one would be photographing half the engine.

What gets photographed
----------------------
One case per ``(block, scenario, weights, token count)``:

* **block** — every transformer block class the engine ships, at its real
  production width, with random (seeded) weights. No checkpoints, no server.
* **scenario** — the paths a block actually runs: ``plain`` (no KV cache) and
  ``fill`` / ``read`` (the reference-token KV cache of ``thenoise.dit.kvcache``,
  which changes the sequence a block attends over and its modulation layout).
* **weights** — ``bf16``, and ``int8``: the INT8 + ConvRot weights an int8-convrot
  checkpoint loads, with the codes quantized from those same seeded weights instead
  of read off disk (see ``to_int8_convrot``). Both formats of one block, scenario
  and count are measured back to back, so their ratio is a comparison rather than
  two moments in a warming box.
* **tokens** — the image-token ladder from ``--tokens``, which is the token grid the
  block sees (the default 4096, 9216, 16384 are 64x64, 96x96 and 128x128). What a
  token is worth in pixels depends on the model's VAE and patch size, so the ladder
  is in tokens only. Entries should be perfect squares, or ``grid_side`` snaps them
  to the nearest one (with a warning). A video block reads the same count as a whole
  clip and snaps it to ``21 x side x side`` instead, since its grid has a temporal
  axis: 5 seconds at the codec's temporal compression, square in space.

Inputs are built the way the owning model builds them — the same RoPE builders,
position ids, key-padding masks, modulation rows, 256-token padding and KV
buffers — and each block's weights land in the store its own loader leaves them
in (``RELAY_STORES``, ``thenoise.utils.layout``), so each block sees the shapes,
layouts and strides it sees in the server, on the backend it is photographed
on. Text/context length is ``--txt``; editing cases get ``--refs`` reference
images at the target's resolution (``--refs 0`` drops those scenarios). Blocks whose
sequence does not depend on the image ladder (text-only ones) run once, at the first
rung, rather than once per rung under a different key.

Measurement protocol
--------------------
Fixed, and recorded in the JSON: numbers are only comparable between runs of the
same protocol *and* environment, which the JSON records next to them.

* batch 1, ``bfloat16`` activations, ``torch.no_grad()``, the block's own
  ``@torch.compile`` forward — compiled from quantized weights too, exactly as an
  int8 checkpoint is — in the order printed: every block at one token count, then
  the next count, bf16 immediately followed by int8. The first count compiles
  statically and later ones exercise Dynamo's dynamic promotion — the order a
  server sees. Every key names its format — ``krea2/block/plain/bf16@9216``,
  ``krea2/block/plain/int8@9216`` — so nothing in ``snapshots/`` predates the axis
  usefully: retake a baseline before diffing against one.
* weights are seeded from the block's name (so a block gets identical weights at
  every token count, scenario and format — the int8 codes are quantized from the
  same bf16 weights every time), activations from the case key.
* one call to compile (timed as ``comp``), ``--warmup`` warmup calls, then
  ``--repeats`` groups of ``--iters`` timed calls. ``ms`` is the median of the
  groups, ``±%`` their coefficient of variation — read it before believing a small
  delta. The raw groups go into the JSON too, so a comparison can judge a delta
  against the two runs' own scatter instead of trusting one summary number.
* ``GiB`` is the allocator's peak for that case alone (stats reset per case), and
  ``t_s`` is when a case ran since the start of the run: the ladder runs in order,
  so anything drifting over the several minutes a run takes (clocks, thermals, a
  neighbour) would otherwise be indistinguishable from a token-count effect.
* a case that raises is reported and skipped, so one broken block still leaves a
  snapshot of everything else (the exit code is 1).
* at the end, a *watchlist*: cases over ``±1%``, blocks that end the ladder costing
  more per FLOP than they started it, and int8 cases that did not beat the bf16 one
  measured next to them. In a single snapshot a block that decays while its
  neighbours stay flat is the interesting row, and spotting that costs no
  arithmetic; nor does an int8 row no faster than its bf16 twin, which is what a
  quantized GEMM that could not find its kernel looks like — it dequantizes and
  carries on in bf16, and nothing else in the run complains.

A cold ``TORCHINDUCTOR_CACHE_DIR`` costs compile time, never measured time — with one
exception worth knowing: a graph is cached under the graph, not under the SDPA backends
that were available while it was written, so a block first compiled without
``TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`` comes back with its attention on the
math path long after the variable is set. Clear the cache when a block looks slow for no
structural reason. The first int8 case also prints one AOT-autograd warning about
``QuantizedTensor`` not implementing ``_stable_hash_for_caching`` — comfy_kitchen's, not a
compile failure.

Usage
-----
    .venv/bin/python bench-scripts/block_bench.py --list
    .venv/bin/python bench-scripts/block_bench.py                       # everything
    .venv/bin/python bench-scripts/block_bench.py --models krea2,zimage
    .venv/bin/python bench-scripts/block_bench.py --weights bf16     # skip int8
    .venv/bin/python bench-scripts/block_bench.py --tokens 4096 --refs 0
    .venv/bin/python bench-scripts/block_bench.py --out bench-scripts/snapshots/head.json
    .venv/bin/python bench-scripts/diff_bench.py before.json after.json   # what moved
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import nn

SCHEMA = 3                     # 3: the weights axis, which is part of every case key
DEFAULT_TOKENS = "4096,9216,16384"
CACHE_SCENARIOS = ("plain", "fill", "read")
WEIGHT_MODES = ("bf16", "int8")
CONVROT_GROUP = 256            # the ConvRot group the int8 exports are quantized at

# Environment that silently changes which kernels get measured. Recorded so two
# snapshots that disagree can still be told apart from a real change.
BENCH_VARS = ("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "MIOPEN_FIND_MODE",
              "TORCH_BLAS_PREFER_HIPBLASLT", "HSA_OVERRIDE_GFX_VERSION",
              "TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "TRITON_DEFAULT_FP_FUSION")
PLAIN = ("plain",)


# ------------------------------------------------------------------------ cases
@dataclass
class Case:
    """One block's production forward at one shape, plus the FLOPs it should cost."""

    run: Callable[[], object]
    flops: float
    seq: int                 # tokens the block actually processes
    detail: str = ""         # free-form: cache capacity, stream layout, ...


@dataclass(frozen=True)
class Fixture:
    model: str
    block: str
    scenarios: tuple[str, ...]
    build: Callable[["Ctx", int, str], Case]
    fixed_seq: bool = False          # its sequence never depends on --tokens


FIXTURES: list[Fixture] = []


def register(model: str, block: str, build, scenarios: tuple[str, ...] = PLAIN,
             fixed_seq: bool = False) -> None:
    FIXTURES.append(Fixture(model, block, scenarios, build, fixed_seq))


def fixture(model: str, block: str, scenarios: tuple[str, ...] = PLAIN,
            fixed_seq: bool = False):
    def deco(fn):
        register(model, block, fn, scenarios, fixed_seq)
        return fn
    return deco


@dataclass
class Ctx:
    device: str
    txt: int = 512
    refs: int = 1
    warmup: int = 3
    iters: int = 5
    repeats: int = 3
    dtype: torch.dtype = torch.bfloat16
    weights: str = "bf16"
    quant_note: str = ""       # what ``new_block`` did to the current case's weights
    relay_note: str = ""       # and to their stores

    @property
    def tdev(self) -> torch.device:
        return torch.device(self.device)


# ---------------------------------------------------------------------- helpers
def seed_of(key: str) -> int:
    return zlib.crc32(key.encode()) & 0x7FFF_FFFF


def relay_loaded_stores(blk: nn.Module, relay: bool = True, pad: bool = False) -> str:
    """Put ``blk``'s projections in the store a load would leave them in, and say how many.

    ``weight_relayed`` and ``weight_padded`` are the loader's own predicates and its own
    copies, so the width bounds, the backend the penalty was measured on, and the rule that a
    quantized weight is someone else's tensor are not restated here.
    """
    from thenoise.utils.layout import weight_padded, weight_relayed

    moved = widened = total = 0
    for mod in blk.modules():
        weight = getattr(mod, "weight", None)
        if not isinstance(weight, nn.Parameter) or weight.dim() != 2:
            continue
        total += 1
        detached = weight.detach()
        stored = weight_relayed(detached) if relay else detached
        moved += stored is not detached
        if pad:
            relayed = stored
            stored = weight_padded(stored)
            widened += stored is not relayed
        if stored is not detached:
            weight.data = stored
    notes = [f"relayed {moved}/{total}" if moved else "",
             f"padded {widened}/{total}" if widened else ""]
    return ", ".join(n for n in notes if n)


def new_block(ctx: Ctx, name: str, cls, *args, relay_stores: bool, pad_stores: bool = False,
              **kwargs):
    """Seeded random weights, on device, compute dtype, eval — as a loaded block is.

    ``relay_stores`` and ``pad_stores`` are the model's own answers, its adapter module's
    ``RELAY_STORES`` and ``PAD_STORES``, so a block is measured in the store its checkpoint
    lands in rather than the one a constructor gives it.

    ``--weights int8`` swaps those weights for INT8 + ConvRot ones on the way out, so
    no fixture has to know a format exists: each one captures ``blk`` in its ``run``
    closure, and the swap happens inside ``blk``. A quantized load is never relayed, so
    that format leaves the store alone.
    """
    torch.manual_seed(seed_of(name))
    with torch.device(ctx.device):
        blk = cls(*args, **kwargs).to(ctx.dtype).eval()
    blk.requires_grad_(False)
    if ctx.weights != "bf16":
        ctx.quant_note = to_int8_convrot(blk)
    elif relay_stores or pad_stores:
        ctx.relay_note = relay_loaded_stores(blk, relay=relay_stores, pad=pad_stores)
    return blk


def _swappable(module: nn.Module) -> bool:
    """Is this a projection still holding full-precision weights?

    Every shipped block builds its projections as ``QuantizedLinear``, which waits for
    a quantized checkpoint to fill it; a bare ``nn.Linear`` is what a block not yet
    converted holds, and gets the same treatment.
    """
    from thenoise.dit.quantized import QuantizedLinear

    if isinstance(module, QuantizedLinear):
        return not module._quantized
    return module.__class__ is nn.Linear


def to_int8_convrot(blk: nn.Module, group: int = CONVROT_GROUP) -> str:
    """Turn a built block into the one an int8-convrot checkpoint loads.

    The codes are quantized here, from the block's own seeded weights, instead of read
    from a file; ``load_quantized`` is the loader's own call, with the profile a
    checkpoint's ``comfy_quant`` marker carries — per-row scale, ConvRot rotating
    ``group``-wide groups. A layer whose input features are not a multiple of ``group``
    is stored unrotated, exactly as the exporter marks it, and one that is not even a
    multiple of 16 cannot run the INT8 GEMM at all and keeps its bf16 weight.

    Returns the split as a note for the snapshot's ``detail``: an ``int8`` row whose
    layers had nowhere to go and stayed bf16 would otherwise measure bf16 in silence.
    """
    from comfy_kitchen.tensor import QuantizedTensor
    from thenoise.dit.quantized import QuantizedLinear

    rotated = unrotated = bf16 = 0
    for name, module in list(blk.named_modules()):
        if not _swappable(module):
            continue
        k = module.in_features
        if k % 16 or (not name and module.__class__ is nn.Linear):
            # A row the INT8 GEMM cannot read (it goes 16 bytes at a time), or a bare
            # Linear as the root, which has no parent to swap into. Both keep their
            # bf16 weight and land in the note, so neither is silently "int8".
            bf16 += 1
            continue
        qt = QuantizedTensor.from_float(
            module.weight.detach(), "TensorWiseINT8Layout", is_weight=True,
            per_channel=True, convrot=k % group == 0, convrot_groupsize=group)
        target = module
        if target.__class__ is nn.Linear:       # a block not built on QuantizedLinear
            parent_path, _, attr = name.rpartition(".")
            with torch.device("meta"):          # its bf16 weight is about to be dropped
                target = QuantizedLinear(k, module.out_features, bias=module.bias is not None)
            if module.bias is not None:
                target.bias = nn.Parameter(module.bias.detach())
            setattr(blk.get_submodule(parent_path) if parent_path else blk, attr, target)
        target.load_quantized(qt)
        rotated += int(qt.params.convrot)
        unrotated += int(not qt.params.convrot)
    note = f"int8 g={group} rot={rotated}"
    if unrotated:
        note += f" unrotated={unrotated}"
    if bf16:
        note += f" bf16={bf16}"
    return note


def seed_inputs(name: str, scenario: str, tokens: int) -> None:
    torch.manual_seed(seed_of(f"{name}/{scenario}@{tokens}"))


def randn(ctx: Ctx, *shape) -> torch.Tensor:
    """Seeded activations drawn in fp32 then cast, so values are dtype-independent."""
    return torch.randn(*shape, device=ctx.tdev, dtype=torch.float32).to(ctx.dtype)


def n_refs(ctx: Ctx, scenario: str) -> int:
    """Reference images this scenario runs with (each at the target's resolution)."""
    return ctx.refs if scenario != "plain" else 0


def grid_side(tokens: int) -> int:
    """Square latent side for a token count (snapped, since grids are square)."""
    return int(round(math.sqrt(max(tokens, 1))))


def gemm_params(module: nn.Module) -> int:
    """Weights of the projections under ``module`` — 2 FLOPs per token per weight."""
    from thenoise.dit.quantized import QuantizedLinear

    return sum(m.weight.numel() + (0 if m.bias is None else m.bias.numel())
               for m in module.modules() if isinstance(m, (nn.Linear, QuantizedLinear)))


def gemm_flops(*pairs: tuple[int, int]) -> float:
    """``(projection weights, tokens fed to them)`` pairs -> FLOPs."""
    return sum(2 * weights * tokens for weights, tokens in pairs)


def attn_flops(heads: int, head_dim: int, pairs: tuple[tuple[int, int], ...]) -> float:
    """``(query tokens, key tokens)`` per attention call -> FLOPs (QK^T + AV, forward)."""
    return sum(4 * heads * head_dim * lq * lk for lq, lk in pairs)


def rope_cache(ctx: Ctx, axes: list[int], theta: float):
    from thenoise.utils.rope import RopeCache, matrix_rope

    return RopeCache(matrix_rope(list(axes), theta))


def pe_one(ctx: Ctx, axes: list[int], theta: float, ids: torch.Tensor) -> torch.Tensor:
    """The model's own RoPE path for a single frequency table."""
    return rope_cache(ctx, axes, theta).store("bench", ids, dtype=ctx.dtype)


def new_cache(cached_slice: str):
    from thenoise.dit.kvcache import KVCache

    return KVCache("bench", cached_slice)


def cache_buffers(cache, key, mode: str, shape, ctx: Ctx, prime: bool = False):
    """``KVCache.buffers`` exactly as a model calls it (it marks the token axis too).

    ``prime`` fills the buffers: the frozen slice a ``read`` attends over holds
    reference K/V in production, and uninitialized memory would hand the attention
    denormals and silently lie about its speed.
    """
    bufs = cache.buffers(key, mode, shape, ctx.dtype, ctx.tdev)
    if prime:
        with torch.no_grad():
            bufs.k.normal_()
            bufs.v.normal_()
    return bufs


def causal_prefix_mask(rows: int, cols: int, ctx: Ctx) -> torch.Tensor:
    """``[1, 1, rows, cols]`` bool (True = attend): row i reads keys ``0..i + (cols-rows)``.

    The shape Qwen-Image 2.1 gives a text segment that joins ``cols - rows`` tokens it
    can already see (``torch.ones(n, length + n).tril(length)`` in ``build_sequence``).
    """
    mask = torch.ones(rows, cols, dtype=torch.bool, device=ctx.tdev).tril(cols - rows)
    return mask[None, None]


# --------------------------------------------------------------------- fixtures
@fixture("qwen_image21", "block", CACHE_SCENARIOS)
def qwen_image21_block(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """Qwen-Image 2.1: single-stream block over a block-causal [text, refs, target]."""
    from thenoise.dit.qwen_image21.models import (
        AttentionPlan,
        QwenImage21TransformerBlock,
        modulation_rows,
    )
    from thenoise.dit.qwen_image21.utils import PAD_STORES, RELAY_STORES
    from thenoise.utils.positions import broadcast_positions, grid_from_axes

    name = "qwen_image21/block"
    heads, head_dim = 32, 128                       # QwenImage21Params defaults
    dim = heads * head_dim
    side = grid_side(tokens)
    tokens = side * side
    txt = ctx.txt
    refs = n_refs(ctx, scenario)
    read = scenario == "read"

    blk = new_block(ctx, name, QwenImage21TransformerBlock, dim, heads, head_dim,
                    mlp_ratio=3, relay_stores=RELAY_STORES, pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)

    # Positions as build_sequence lays them out: text first, then one centred grid
    # per reference, then the target grid, each image advancing the t axis by max(h,w).
    def image_ids(pos: int) -> torch.Tensor:
        axis = torch.arange(side, device=ctx.tdev, dtype=torch.float32) - (side - side // 2)
        return grid_from_axes([torch.full((1,), float(pos), device=ctx.tdev), axis, axis])

    pos, ids = txt, [broadcast_positions(txt, 3, device=ctx.tdev)]
    for _ in range(refs):
        ids.append(image_ids(pos))
        pos += side
    ids.append(image_ids(pos))
    pe_full = pe_one(ctx, [16, 56, 56], 10000.0, torch.cat(ids, dim=0)[None])

    ref_tokens = refs * tokens
    full = txt + ref_tokens + tokens
    prefix = txt + ref_tokens if refs else 0
    n = tokens if read else full
    x = randn(ctx, 1, n, dim)
    pe = pe_full[:, prefix:] if read else pe_full

    # Block-causal segments: the text reads causally, each image segment reads
    # everything up to its own end (so no mask is needed).
    segments: list[tuple[int, int, Optional[torch.Tensor]]] = [
        (0, txt, causal_prefix_mask(txt, txt, ctx))]
    cursor = txt
    for _ in range(refs):
        segments.append((cursor, cursor + tokens, None))
        cursor += tokens
    segments.append((cursor, full, None))
    keys = [(end - start, end) for start, end, _ in segments]

    rows = randn(ctx, 2, dim)
    mods = tuple(modulation_rows(r, 0 if read else prefix, n)
                 for r in (rows, rows.tanh(), rows, rows.tanh()))

    plan_args: dict = {"mode": scenario, "segments": () if read else tuple(segments)}
    if scenario != "plain":
        cache = new_cache("prefix")                 # the cached slice is the text+ref prefix
        cache_buffers(cache, ("block", 0), "fill", (1, heads, full, head_dim), ctx)
        if read:
            cache.set_filled()
        plan_args["bufs"] = cache_buffers(cache, ("block", 0), scenario,
                                          (1, heads, n, head_dim), ctx, prime=read)
    plan = AttentionPlan(**plan_args)

    def run():
        return blk(x, *mods, pe, plan)

    # The read pass asks the target's questions of the cached prefix instead of the
    # live tokens, and skips the text segment (its K/V is what was cached).
    if read:
        keys = [(tokens, full)]
    flops = gemm_flops((gemm_params(blk), n)) + attn_flops(heads, head_dim, tuple(keys))
    return Case(run, flops, n, detail=f"prefix={prefix} cache={full if refs else 0}")


@fixture("qwen_image", "block", CACHE_SCENARIOS)
def qwen_image_block(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """Qwen-Image dual-stream block: joint attention over [text, target, refs]."""
    from thenoise.dit.qwen_image.models import (
        PAD_STORES,
        QwenImageTransformerBlock,
        build_txt_positions,
        build_video_positions,
    )
    from thenoise.utils.dynamo import mark_token_axis

    name = "qwen_image/block"
    heads, head_dim = 24, 128                       # create_model(): 24 x 128 = 3072
    dim = heads * head_dim
    side = grid_side(tokens)
    tokens = side * side
    txt = ctx.txt
    nref = n_refs(ctx, scenario)
    refs = nref * tokens
    read = scenario == "read"

    blk = new_block(ctx, name, QwenImageTransformerBlock, dim=dim, heads=heads,
                    attention_head_dim=head_dim, eps=1e-5, relay_stores=False, pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)

    # Target and reference positions are stored apart, which is what lets ``read``
    # drop the references from the sequence while their cached K/V stays put.
    shapes = [(1, side, side)] * (1 + nref)
    img_pos = build_video_positions(shapes, device=ctx.tdev)
    max_vid_index = max(max(h // 2, w // 2) for _, h, w in shapes)
    rope = rope_cache(ctx, [16, 56, 56], 10000.0)
    img_pe = rope.store("img", img_pos[:, :tokens], dtype=ctx.dtype)
    if refs and not read:
        img_pe = torch.cat([img_pe, rope.store("ref", img_pos[:, tokens:], dtype=ctx.dtype)],
                           dim=1)
    txt_pe = rope.store("txt", build_txt_positions(max_vid_index, txt, device=ctx.tdev),
                        dtype=ctx.dtype)

    img_tokens = tokens if read else tokens + refs
    x = randn(ctx, 1, img_tokens, dim)
    txt_x = randn(ctx, 1, txt, dim)
    if refs and not read:
        # Timestep-zero conditioning: temb carries the t row then the t=0 row, and the
        # token mask picks which one each image token modulates from.
        temb = randn(ctx, 2, dim)
        token_mask = (torch.arange(img_tokens, device=ctx.tdev) < tokens)[None, :, None]
    else:
        temb, token_mask = randn(ctx, 1, dim), None

    bufs = None
    if scenario != "plain":
        cache = new_cache("suffix")                 # layout is text, target, references
        cache_buffers(cache, 0, "fill", (1, heads, txt + tokens + refs, head_dim), ctx)
        if read:
            cache.set_filled()
        bufs = cache_buffers(cache, 0, scenario, (1, heads, txt + img_tokens, head_dim),
                             ctx, prime=read)

    def run():
        mark_token_axis(x, txt_x, img_pe, txt_pe, token_mask)
        return blk(x, txt_x, temb, img_pe, txt_pe, token_mask, bufs)

    img_side = gemm_params(blk.img_mlp) + sum(gemm_params(getattr(blk.attn, p))
                                              for p in ("to_q", "to_k", "to_v", "to_out"))
    txt_side = gemm_params(blk.txt_mlp) + sum(gemm_params(getattr(blk.attn, p))
                                              for p in ("add_q_proj", "add_k_proj",
                                                        "add_v_proj", "to_add_out"))
    joint = txt + tokens + refs                     # ``read`` attends the cached refs too
    flops = gemm_flops((img_side, img_tokens), (txt_side, txt),
                       (gemm_params(blk.img_mod), temb.shape[0]),
                       (gemm_params(blk.txt_mod), 1)) + attn_flops(
        heads, head_dim, ((txt + img_tokens, joint),))   # keys outlast queries on ``read``
    return Case(run, flops, img_tokens + txt,
                detail=f"img={img_tokens} txt={txt} refs={refs}")


def _flux2_pe(ctx: Ctx, params, side: int, nref: int, read: bool):
    """Target(+reference) and text frequencies through the model's own ``prc_*`` ids."""
    from thenoise.dit.flux2.sampling import prc_img, prc_txt

    latent = torch.zeros(1, 4, side, side, device=ctx.tdev)
    x_ids = prc_img(latent)[1]
    pe_ctx = pe_one(ctx, params.axes_dim, params.theta,
                    prc_txt(torch.zeros(1, ctx.txt, 4, device=ctx.tdev))[1])
    if nref and not read:
        ref_ids = torch.cat([
            prc_img(latent, t_coord=torch.tensor([i + 1], device=ctx.tdev))[1]
            for i in range(nref)
        ], dim=1)
        x_ids = torch.cat([x_ids, ref_ids], dim=1)
    return pe_one(ctx, params.axes_dim, params.theta, x_ids), pe_ctx


def _flux2_mod(groups: int, dim: int, ctx: Ctx, tokens: int = 0, refs: int = 0,
               zero: bool = False):
    """``groups`` ``(shift, scale, gate)`` triples: broadcast rows, or per-token ones.

    ``zero`` is ``zero_cond_t``: the reference slice modulates from the ``t = 0`` row,
    which the model materialises as per-token rows over the image stream. Without it
    one broadcast row covers every token, so ``tokens``/``refs`` are unused.
    """
    out = []
    for _ in range(groups):
        if not zero:
            out.append(tuple(randn(ctx, 1, 1, dim) for _ in range(3)))
            continue
        out.append(tuple(
            torch.cat([randn(ctx, 1, 1, dim).expand(1, tokens, -1),
                       randn(ctx, 1, 1, dim).expand(1, refs, -1)], dim=1)
            for _ in range(3)))
    return tuple(out)


def _flux2_double(ctx: Ctx, tokens: int, scenario: str, params, model: str) -> Case:
    from thenoise.dit.flux2.models import DoubleStreamBlock
    from thenoise.dit.flux2.utils import PAD_STORES, RELAY_STORES
    from thenoise.utils.dynamo import mark_token_axis

    name = f"{model}/double"
    heads, dim = params.num_heads, params.hidden_size
    head_dim = dim // heads
    side = grid_side(tokens)
    tokens = side * side
    txt = ctx.txt
    nref = n_refs(ctx, scenario)
    refs = nref * tokens
    read = scenario == "read"

    blk = new_block(ctx, name, DoubleStreamBlock, dim, heads,
                    mlp_ratio=params.mlp_ratio, relay_stores=RELAY_STORES, pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)
    pe_x, pe_ctx = _flux2_pe(ctx, params, side, nref, read)

    img_tokens = tokens if read else tokens + refs
    img, txt_x = randn(ctx, 1, img_tokens, dim), randn(ctx, 1, txt, dim)
    zero = bool(refs) and not read
    mod_img = _flux2_mod(2, dim, ctx, tokens, refs, zero)
    mod_txt = _flux2_mod(2, dim, ctx)                 # the text stream has no ref slice

    bufs = None
    if scenario != "plain":
        cache = new_cache("suffix")
        cache_buffers(cache, ("double", 0), "fill",
                      (1, heads, txt + tokens + refs, head_dim), ctx)
        if read:
            cache.set_filled()
        bufs = cache_buffers(cache, ("double", 0), scenario,
                             (1, heads, txt + img_tokens, head_dim), ctx, prime=read)

    def run():
        mark_token_axis(img, txt_x, pe_x, pe_ctx)
        return blk(img, txt_x, pe_x, pe_ctx, mod_img, mod_txt, bufs)

    joint = txt + tokens + refs                     # ``read`` attends the cached refs too
    flops = gemm_flops(
        (gemm_params(blk.img_attn) + gemm_params(blk.img_mlp), img_tokens),
        (gemm_params(blk.txt_attn) + gemm_params(blk.txt_mlp), txt),
    ) + attn_flops(heads, head_dim, ((txt + img_tokens, joint),))
    return Case(run, flops, img_tokens + txt,
                detail=f"img={img_tokens} txt={txt} refs={refs}")


def _flux2_single(ctx: Ctx, tokens: int, scenario: str, params, model: str) -> Case:
    from thenoise.dit.flux2.models import SingleStreamBlock
    from thenoise.dit.flux2.utils import PAD_STORES, RELAY_STORES
    from thenoise.utils.dynamo import mark_token_axis

    name = f"{model}/single"
    heads, dim = params.num_heads, params.hidden_size
    head_dim = dim // heads
    side = grid_side(tokens)
    tokens = side * side
    txt = ctx.txt
    nref = n_refs(ctx, scenario)
    refs = nref * tokens
    read = scenario == "read"

    blk = new_block(ctx, name, SingleStreamBlock, dim, heads,
                    mlp_ratio=params.mlp_ratio, relay_stores=RELAY_STORES, pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)
    pe_x, pe_ctx = _flux2_pe(ctx, params, side, nref, read)
    pe = torch.cat([pe_ctx, pe_x], dim=1)          # the single stream runs on [txt, img]

    img_tokens = tokens if read else tokens + refs
    x = randn(ctx, 1, txt + img_tokens, dim)
    mod = _flux2_mod(1, dim, ctx, txt + tokens, refs, bool(refs) and not read)[0]

    bufs = None
    if scenario != "plain":
        cache = new_cache("suffix")
        cache_buffers(cache, ("single", 0), "fill",
                      (1, heads, txt + tokens + refs, head_dim), ctx)
        if read:
            cache.set_filled()
        bufs = cache_buffers(cache, ("single", 0), scenario,
                             (1, heads, txt + img_tokens, head_dim), ctx, prime=read)

    def run():
        mark_token_axis(x, pe)
        return blk(x, pe, mod, bufs)

    joint = txt + tokens + refs
    flops = gemm_flops((gemm_params(blk), txt + img_tokens)) + attn_flops(
        heads, head_dim, ((txt + img_tokens, joint),))
    return Case(run, flops, txt + img_tokens, detail=f"txt+img={txt + img_tokens}")


@fixture("krea2", "block")
def krea2_block(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """Krea 2 single-stream block: GQA attention, gated output, [image, text] stream."""
    import torch.nn.functional as F
    from thenoise.dit.krea2.mmdit import SingleStreamBlock
    from thenoise.dit.krea2.sampling import prepare
    from thenoise.dit.krea2.utils import PAD_STORES, single_mmdit_large_wide as cfg
    from thenoise.utils.attention import AttentionParams

    name = "krea2/block"
    heads, kv_heads = cfg.heads, cfg.kvheads or cfg.heads
    features, head_dim = cfg.features, cfg.features // cfg.heads
    side = grid_side(tokens)
    tokens = side * side
    txt = ctx.txt

    blk = new_block(ctx, name, SingleStreamBlock, features, heads, cfg.multiplier,
                    cfg.bias, cfg.kvheads, relay_stores=False, pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)

    # Positions and key-padding mask from ``prepare`` (image tokens first), then the
    # same pad-to-256 the DiT applies around its block loop.
    txtmask = torch.ones(1, txt, dtype=torch.bool, device=ctx.tdev)
    _, pos, full_mask = prepare(
        torch.zeros(1, cfg.channels, 2 * side, 2 * side, device=ctx.tdev), txt, cfg.patch,
        txtmask)
    axes = [head_dim - 12 * (head_dim // 16), 6 * (head_dim // 16), 6 * (head_dim // 16)]
    freqs = pe_one(ctx, axes, cfg.theta, pos)

    x = torch.cat([randn(ctx, 1, tokens, features), randn(ctx, 1, txt, features)], dim=1)
    txt_mask = full_mask[:, tokens:]                # the text tail, as the DiT slices it
    padlen = (-x.shape[1]) % 256
    if padlen:
        x = F.pad(x, (0, 0, 0, padlen))
        txt_mask = F.pad(txt_mask, (0, padlen), value=False)
        freqs = F.pad(freqs, (0, 0, 0, 0, 0, 0, 0, padlen, 0, 0))
    vec = randn(ctx, 1, 6 * features)
    params = AttentionParams.create_attention_params_from_mask(tokens, txt_mask)

    def run():
        return blk(x, vec, freqs, params)

    seq = x.shape[1]
    flops = gemm_flops((gemm_params(blk.attn) + gemm_params(blk.mlp), seq)) + attn_flops(
        heads, head_dim, ((seq, seq),))            # k/v are expanded to q's head count
    return Case(run, flops, seq,
                detail=f"img={tokens} txt={txt} pad={padlen} kv_heads={kv_heads}")


@fixture("krea2", "text_fusion", ("nomask", "masked"), fixed_seq=True)
def krea2_text_fusion(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """Krea 2's text-fusion block: the layerwise ones run unmasked, the refiners masked."""
    from thenoise.dit.krea2.mmdit import TextFusionBlock
    from thenoise.dit.krea2.utils import PAD_STORES, single_mmdit_large_wide as cfg
    from thenoise.utils.attention import AttentionParams

    name = "krea2/text_fusion"
    heads, features = cfg.txtheads, cfg.txtdim
    head_dim = features // heads
    blk = new_block(ctx, name, TextFusionBlock, features, heads, cfg.multiplier,
                    cfg.bias, cfg.txtkvheads, relay_stores=False, pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)
    x = randn(ctx, 1, ctx.txt, features)
    if scenario == "nomask":
        params = AttentionParams.create_attention_params()
    else:
        mask = torch.ones(1, ctx.txt, dtype=torch.bool, device=ctx.tdev)
        mask[:, -64:] = False                      # the prompt's padded tail
        params = AttentionParams.create_attention_params_from_mask(0, mask)

    def run():
        return blk(x, params)

    seq = ctx.txt
    flops = gemm_flops((gemm_params(blk.attn) + gemm_params(blk.mlp), seq)) + attn_flops(
        heads, head_dim, ((seq, seq),))
    return Case(run, flops, seq, detail=f"txt={ctx.txt}")


@fixture("anima", "block")
def anima_block(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """Anima (Cosmos-Predict2) block: self-attn + cross-attn + MLP, AdaLN-LoRA, 3D rope."""
    from thenoise.dit.anima.models import Block
    from thenoise.dit.anima.utils import PAD_STORES, RELAY_STORES
    from thenoise.utils.attention import AttentionParams
    from thenoise.utils.rope import split_half_rope_3d

    name = "anima/block"
    x_dim, heads, context_dim = 2048, 16, 1024     # the config anima/utils.py pins
    head_dim = x_dim // heads
    side = grid_side(tokens)
    tokens = side * side

    blk = new_block(ctx, name, Block, x_dim=x_dim, context_dim=context_dim,
                    num_heads=heads, mlp_ratio=4.0, use_adaln_lora=True,
                    adaln_lora_dim=256, relay_stores=RELAY_STORES, pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)

    x = randn(ctx, 1, 1, side, side, x_dim)        # B, T, H, W, D with T = 1 for images
    emb = randn(ctx, 1, 1, x_dim)
    adaln_lora = randn(ctx, 1, 1, 3 * x_dim)
    cross = randn(ctx, 1, ctx.txt, context_dim)
    # ``pos_embedder.store("emb", latents.shape, device)``: the raw latent grid, which
    # the rope builder divides by the patch size to land on side * side tokens.
    cos, sin = (t.to(ctx.dtype) for t in split_half_rope_3d(head_dim, 2, 1, 4.0, 4.0, 1.0)(
        (1, 16, 1, 2 * side, 2 * side), ctx.tdev))
    params = AttentionParams.create_attention_params()

    def run():
        return blk(x, emb, cross, params, (cos, sin), adaln_lora, None)

    adaln = sum(gemm_params(getattr(blk, f"adaln_modulation_{n}"))
                for n in ("self_attn", "cross_attn", "mlp"))
    flops = gemm_flops(
        (gemm_params(blk.self_attn) + gemm_params(blk.mlp), tokens),
        (gemm_params(blk.cross_attn.q_proj) + gemm_params(blk.cross_attn.output_proj), tokens),
        (gemm_params(blk.cross_attn.k_proj) + gemm_params(blk.cross_attn.v_proj), ctx.txt),
        (adaln, 1),                                 # one modulation row per batch item
    ) + attn_flops(heads, head_dim, ((tokens, tokens), (tokens, ctx.txt)))
    return Case(run, flops, tokens, detail=f"ctx={ctx.txt}")


def _zimage_ids(ctx: Ctx, sizes: list[int], start: int) -> torch.Tensor:
    """Z-Image position ids for one stream, including the padding's zero positions.

    Mirrors ``_pad_with_ids``: the real grid first, then the (0,0,0) position repeated
    out to ``SEQ_MULTI_OF``, and the image grid starts after the padded caption.
    """
    from thenoise.dit.lumina.models import SEQ_MULTI_OF
    from thenoise.utils.positions import grid_positions

    ids = grid_positions(sizes, start=[start, 0, 0], dtype=torch.int32, device=ctx.tdev)
    pad = (-ids.shape[0]) % SEQ_MULTI_OF
    return torch.cat([ids, ids[:1].repeat(pad, 1)], dim=0)


def _zimage_case(ctx: Ctx, tokens: int, block: str, modulation: bool) -> Case:
    from thenoise.dit.lumina.models import LuminaTransformerBlock as ZImageTransformerBlock
    from thenoise.dit.zimage.utils import PAD_STORES

    name = f"zimage/{block}"
    dim, heads, head_dim = 3840, 30, 128           # the config zimage/utils.py pins
    axes, theta = (32, 48, 48), 256.0
    side = grid_side(tokens)
    tokens = side * side

    blk = new_block(ctx, name, ZImageTransformerBlock, 0, dim, heads, heads, 1e-5,
                    modulation=modulation, relay_stores=False, pad_stores=PAD_STORES)
    seed_inputs(name, block, tokens)

    # Each stream pads to a multiple of 32; a batch of one needs no key-padding mask
    # (``make_key_padding_mask`` returns None when all sequences are the batch max).
    cap_ids = _zimage_ids(ctx, [ctx.txt, 1, 1], 1)
    img_ids = _zimage_ids(ctx, [1, side, side], cap_ids.shape[0] + 1)
    if block == "context_refiner":
        ids = cap_ids
    elif block == "noise_refiner":
        ids = img_ids
    else:                                          # the unified [image, caption] stream
        ids = torch.cat([img_ids, cap_ids], dim=0)
    freqs = pe_one(ctx, axes, theta, ids[None])
    n = ids.shape[0]
    x = randn(ctx, 1, n, dim)
    adaln = randn(ctx, 1, min(dim, 256)) if modulation else None

    def run():
        return blk(x, None, freqs, adaln)

    flops = gemm_flops(
        (gemm_params(blk.attention) + gemm_params(blk.feed_forward), n),
        (gemm_params(blk.adaLN_modulation) if modulation else 0, 1),
    ) + attn_flops(heads, head_dim, ((n, n),))
    return Case(run, flops, n, detail=f"stream={block} modulation={modulation}")


@fixture("zimage", "layer")
def zimage_layer(ctx: Ctx, tokens: int, scenario: str) -> Case:
    return _zimage_case(ctx, tokens, "layer", modulation=True)


@fixture("zimage", "noise_refiner")
def zimage_noise_refiner(ctx: Ctx, tokens: int, scenario: str) -> Case:
    return _zimage_case(ctx, tokens, "noise_refiner", modulation=True)


@fixture("zimage", "context_refiner", fixed_seq=True)
def zimage_context_refiner(ctx: Ctx, tokens: int, scenario: str) -> Case:
    return _zimage_case(ctx, tokens, "context_refiner", modulation=False)


def register_flux2() -> None:
    """One pair of fixtures per shipped Flux.2 width (``detect_klein_params`` picks these)."""
    from thenoise.dit.flux2.models import Klein4BParams, Klein9BParams

    for model, params in (("flux2_klein9b", Klein9BParams()), ("flux2_klein4b", Klein4BParams())):
        register(model, "double",
                 lambda ctx, tokens, scenario, p=params, m=model:
                 _flux2_double(ctx, tokens, scenario, p, m), CACHE_SCENARIOS)
        register(model, "single",
                 lambda ctx, tokens, scenario, p=params, m=model:
                 _flux2_single(ctx, tokens, scenario, p, m), CACHE_SCENARIOS)


register_flux2()

def _flux3_pe(ctx: Ctx, params, mode: str, side: int, nref: int) -> torch.Tensor:
    """The block's rotary frequencies, from the model's own id builders."""
    from thenoise.dit.flux3.models import image_ids, ref_ids, text_ids

    if mode == "txt":
        ids = text_ids(ctx.txt, device=ctx.tdev)
    else:
        ids = image_ids(side, side, device=ctx.tdev)
        if mode == "joint":
            if nref:
                ids = torch.cat([ids, ref_ids([(side, side)] * nref, device=ctx.tdev)], dim=1)
            ids = torch.cat([ids, text_ids(ctx.txt, device=ctx.tdev)], dim=1)
    return pe_one(ctx, params.axes_dim, params.theta, ids)


def _flux3_case(ctx: Ctx, mode: str, tokens: int, scenario: str) -> Case:
    """One Flux.3 block, at the released ``f3-image-small`` width, over ``mode``.

    The three modes are the three shapes that block is ever called with:

      * ``joint`` — ``[target, references, text]``, the 28 blocks of every step. Each
        mode is modulated and gated by its own row, so this is also the case that pays
        for the per-span slicing of ``_modulate``/``_gated``: ``plain`` gives it two
        spans, ``edit`` three;
      * ``image`` — a target-mode *early* block, the target alone under one span (5 per
        mode, and the reference early block is this same class at ``refs`` times the
        length, so its per-token cost is this row's);
      * ``txt`` — a text-mode early block, whose length follows ``--txt`` and not the
        ladder.
    """
    from thenoise.dit.flux3.models import Block, Flux3Params, ModOut, Span
    from thenoise.dit.flux3.utils import PAD_STORES, RELAY_STORES
    from thenoise.utils.dynamo import mark_token_axis

    params = Flux3Params()
    name = f"flux3/{mode}"
    heads, dim = params.num_heads, params.hidden_size
    side = grid_side(tokens)
    tokens = side * side

    nref = n_refs(ctx, scenario) if mode == "joint" else 0
    if mode == "joint":
        segments = [("img", tokens), ("refs", nref * tokens), ("txt", ctx.txt)]
    elif mode == "image":
        segments = [("img", tokens)]
    else:
        segments = [("txt", ctx.txt)]
    seq = sum(length for _, length in segments)

    blk = new_block(ctx, name, Block, dim, heads,
                    mlp_ratio=params.mlp_ratio, relay_stores=RELAY_STORES, pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)
    x = randn(ctx, 1, seq, dim)
    pe = _flux3_pe(ctx, params, mode, side, nref)

    spans, start = [], 0
    for _, length in segments:
        if not length:
            continue
        triplet = ModOut(*tuple(randn(ctx, 1, 1, dim) for _ in range(3)))
        spans.append(Span(start, start + length, triplet))
        start += length

    def run():
        mark_token_axis(x, pe)
        return blk(x, spans, pe)

    flops = gemm_flops((gemm_params(blk), seq)) + attn_flops(heads, dim // heads, ((seq, seq),))
    detail = " ".join(f"{label}={length}" for label, length in segments if length)
    return Case(run, flops, seq, detail=f"{detail} spans={len(spans)}")


@fixture("flux3", "joint", ("plain", "edit"))
def flux3_joint(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """The joint block over ``[target, references, text]``: full attention, one row per mode."""
    return _flux3_case(ctx, "joint", tokens, scenario)


@fixture("flux3", "early_image")
def flux3_early_image(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """A target-mode early block: the mode's own tokens, one span."""
    return _flux3_case(ctx, "image", tokens, scenario)


@fixture("flux3", "early_txt", fixed_seq=True)
def flux3_early_txt(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """A text-mode early block at ``--txt`` tokens, including the prompt's padding."""
    return _flux3_case(ctx, "txt", tokens, scenario)


def _moss_pe(ctx: Ctx, side: int, txt: int):
    """Rotary tables for the joint ``[image, prompt]`` run and the text-only one."""
    from thenoise.dit.moss_image.models import joint_positions
    from thenoise.utils.rope import split_half_rope_4d

    build = split_half_rope_4d(128, 10000.0)      # MossImageParams defaults
    ids = joint_positions(side, side, txt, device=ctx.tdev)
    joint = tuple(t.to(ctx.dtype) for t in build(ids))
    text = tuple(t.to(ctx.dtype) for t in build(ids[side * side:]))
    return joint, text


@fixture("moss_image", "joint")
def moss_image_joint(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """The MOSS-Image joint block: prompt and image tokens in one attention."""
    from thenoise.dit.moss_image.models import Block, MossImageParams
    from thenoise.dit.moss_image.utils import PAD_STORES
    from thenoise.utils.dynamo import mark_token_axis

    params = MossImageParams()
    name = "moss_image/joint"
    heads, dim = params.num_heads, params.dim
    side = grid_side(tokens)
    tokens = side * side
    seq = tokens + ctx.txt

    blk = new_block(ctx, name, Block, dim, params.ffn_dim, heads, relay_stores=False,
                    pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)
    x = randn(ctx, 1, seq, dim)
    # The rows are computed once per step from the timestep and shared by all blocks.
    mod = tuple(randn(ctx, 1, 1, dim) for _ in range(6))
    pe, _ = _moss_pe(ctx, side, ctx.txt)

    def run():
        mark_token_axis(x, *pe)
        return blk(x, mod, pe)

    flops = gemm_flops((gemm_params(blk), seq)) + attn_flops(heads, dim // heads, ((seq, seq),))
    return Case(run, flops, seq, detail=f"img={tokens} txt={ctx.txt}")


@fixture("moss_image", "text_block", fixed_seq=True)
def moss_image_text_block(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """A MOSS-Image front-end block: the prompt alone, once per run rather than per step."""
    from thenoise.dit.moss_image.models import MossImageParams, TextBlock
    from thenoise.dit.moss_image.utils import PAD_STORES

    params = MossImageParams()
    name = "moss_image/text_block"
    heads, dim = params.num_heads, params.dim

    blk = new_block(ctx, name, TextBlock, dim, params.ffn_dim, heads, relay_stores=False,
                    pad_stores=PAD_STORES)
    seed_inputs(name, scenario, ctx.txt)
    x = randn(ctx, 1, ctx.txt, dim)
    _, pe = _moss_pe(ctx, 1, ctx.txt)              # its own positions, no image tokens

    def run():
        return blk(x, pe)

    flops = gemm_flops((gemm_params(blk), ctx.txt))
    flops += attn_flops(heads, dim // heads, ((ctx.txt, ctx.txt),))
    return Case(run, flops, ctx.txt, detail=f"txt={ctx.txt}")


def _fibo2_pe(ctx: Ctx, params, num_gist: int, side: int, refs: int):
    """Rotary table for ``[gist, target, references]``, through the model's own builder.

    ``store`` without a ``dtype``, as ``Fibo2Model`` stores it: the table stays fp32 and
    the rope kernel casts the activations to match.
    """
    from thenoise.dit.fibo2.models import sequence_positions

    ids = sequence_positions(num_gist, side, side, [(side, side)] * refs,
                             params.max_gist_tokens, device=ctx.tdev)
    return rope_cache(ctx, list(params.axes_dims), params.rope_theta).store("bench", ids)


def _fibo2_case(ctx: Ctx, tokens: int, scenario: str, role: str) -> Case:
    """One Fibo 2.0 ``Block``, at the released width, over the stream it is called with.

    Fibo 2.0 runs a single stream and reaches the prompt only by cross-attention, so the
    roles are the shapes that one class is called with: ``block`` (39 of 44, the stream
    alone), ``injection`` (the 5 that also read a text bundle) and ``noise_refiner``
    (the 2 that run before the gist joins).

    ``fill`` runs the references and writes their K/V, ``read`` leaves them out of the
    sequence and attends to the stored ones instead, so only the sequence and the rotary
    table shorten: the references still hold the clean AdaLN row, which is exactly what
    makes them cacheable.
    """
    from thenoise.dit.fibo2.models import Block, Fibo2Params, gist_count
    from thenoise.dit.fibo2.utils import PAD_STORES, RELAY_STORES
    from thenoise.utils.dynamo import mark_token_axis

    params = Fibo2Params()
    name = f"fibo2/{role}"
    heads, dim, head_dim = params.num_heads, params.dim, params.head_dim
    refiner, injection = role == "noise_refiner", role == "injection"
    side = grid_side(tokens)
    tokens = side * side
    nref = n_refs(ctx, scenario)
    refs = nref * tokens
    read = scenario == "read"

    blk = new_block(ctx, name, Block, params,
                    params.cap_dim if injection else None, relay_stores=RELAY_STORES,
                    pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)

    num_gist = gist_count(ctx.txt, params.max_gist_tokens)
    if refiner:
        # Production passes ``pe[:, num_gist:]``. The image rides the plane past every
        # gist count the model can emit, so a table built without the gist is that slice
        # exactly rather than an approximation of it.
        pe_full = _fibo2_pe(ctx, params, 0, side, nref)
        live = tokens if read else tokens + refs
    else:
        pe_full = _fibo2_pe(ctx, params, num_gist, side, nref)
        live = num_gist + tokens if read else num_gist + tokens + refs
    x = randn(ctx, 1, live, dim)
    pe = pe_full[:, :live]
    full = pe_full.shape[1]     # the sequence the filling pass ran, cached length too

    # Clean and noisy timestep rows stacked on the batch axis: the gist and the
    # references modulate from the first, the target from the second. A read pass carries
    # no reference tokens and still takes both rows, because the cached ones were
    # modulated at timestep zero.
    if not refs:
        adaln, span = randn(ctx, 1, params.adaln_dim), None
    elif refiner:
        adaln, span = randn(ctx, 2, params.adaln_dim), (0, tokens)
    else:
        adaln, span = randn(ctx, 2, params.adaln_dim), (num_gist, num_gist + tokens)

    bufs = None
    if scenario != "plain":
        cache = new_cache("suffix")                 # the references are the tail
        key = ("noise_refiner", 0) if refiner else ("layer", 0)
        cache_buffers(cache, key, "fill", (1, heads, full, head_dim), ctx)
        if read:
            cache.set_filled()
        bufs = cache_buffers(cache, key, scenario, (1, heads, live, head_dim), ctx,
                             prime=read)

    context = randn(ctx, 1, ctx.txt, params.cap_dim) if injection else None

    def run():
        mark_token_axis(x, pe)
        return blk(x, pe, adaln, span, context, bufs=bufs)

    n = x.shape[1]
    parts = [(gemm_params(blk.attention) + gemm_params(blk.feed_forward), n),
             (gemm_params(blk.adaLN_modulation), adaln.shape[0])]
    # A read pass asks the live tokens' questions of the whole cached sequence.
    pairs: list[tuple[int, int]] = [(n, full)]
    if injection:
        # Only ``to_kv`` reads the bundle; the gate is a scalar, and it is zero in a
        # block that never loaded one, which costs a multiply but no FLOPs.
        ca = blk.cross_attention
        parts.append((gemm_params(ca.to_q) + gemm_params(ca.to_out), n))
        parts.append((gemm_params(ca.to_kv), ctx.txt))
        pairs.append((n, ctx.txt))

    bits = ([] if refiner else [("gist", num_gist)]) + [("img", tokens), ("refs", refs)]
    if injection:
        bits.append(("txt", ctx.txt))
    bits.append(("rows", adaln.shape[0]))
    if scenario != "plain":
        bits.append(("cache", full))
    if refiner:
        bits.append(("span", "none" if span is None else f"{span[0]}-{span[1]}"))
    flops = gemm_flops(*parts) + attn_flops(heads, head_dim, tuple(pairs))
    return Case(run, flops, n, detail=" ".join(f"{k}={v}" for k, v in bits))


@fixture("fibo2", "block", CACHE_SCENARIOS)
def fibo2_block(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """A main block over ``[gist, target, references]``: rotated self-attention, no text."""
    return _fibo2_case(ctx, tokens, scenario, "block")


@fixture("fibo2", "injection", CACHE_SCENARIOS)
def fibo2_injection(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """An injection block: that stream plus a cross-attention to one bundle of the prompt."""
    return _fibo2_case(ctx, tokens, scenario, "injection")


@fixture("fibo2", "noise_refiner", CACHE_SCENARIOS)
def fibo2_noise_refiner(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """A refiner block over ``[target, references]``, twice per step, before the gist joins."""
    return _fibo2_case(ctx, tokens, scenario, "noise_refiner")


@fixture("fibo2", "perceiver", fixed_seq=True)
def fibo2_perceiver(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """One Perceiver layer, twice per CFG branch: the gist queries reading the prompt."""
    from thenoise.dit.fibo2.models import Fibo2Params, PerceiverLayer, gist_count
    from thenoise.dit.fibo2.utils import PAD_STORES, RELAY_STORES

    params = Fibo2Params()
    name = "fibo2/perceiver"
    heads, dim, head_dim = params.num_heads, params.dim, params.head_dim

    blk = new_block(ctx, name, PerceiverLayer, params, relay_stores=RELAY_STORES,
                    pad_stores=PAD_STORES)
    seed_inputs(name, scenario, ctx.txt)
    num_gist = gist_count(ctx.txt, params.max_gist_tokens)
    x = randn(ctx, 1, num_gist, dim)
    context = randn(ctx, 1, ctx.txt, params.cap_dim)

    def run():
        return blk(x, context)

    cross = blk.cross_attention
    flops = gemm_flops(
        (gemm_params(cross.to_q) + gemm_params(cross.to_out)
         + gemm_params(blk.self_attention) + gemm_params(blk.ffn), num_gist),
        (gemm_params(cross.to_kv), ctx.txt),
    ) + attn_flops(heads, head_dim, ((num_gist, ctx.txt), (num_gist, num_gist)))
    return Case(run, flops, num_gist, detail=f"gist={num_gist} txt={ctx.txt}")


@fixture("ideogram46", "joint", ("plain", "edit"))
def ideogram46_joint(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """The whole model in one attention: prompt, references and target under one AdaLN row.

    A reference token is a 2x2 block of latent cells, so an edit adds a quarter of the
    target's tokens per reference.
    """
    from thenoise.dit.ideogram46.models import (
        IMAGE_POSITION_OFFSET,
        Ideogram46Params,
        TransformerBlock,
        interleaved_mrope,
    )
    from thenoise.dit.ideogram46.utils import PAD_STORES, RELAY_STORES
    from thenoise.utils.dynamo import mark_token_axis
    from thenoise.utils.positions import broadcast_positions, grid_positions

    params = Ideogram46Params()
    name = "ideogram46/joint"
    heads, dim, head_dim = params.num_heads, params.emb_dim, params.head_dim
    side = grid_side(tokens)
    tokens = side * side
    ref_side = max(side // 2, 1)

    nref = n_refs(ctx, scenario)
    segments = [("txt", ctx.txt), ("refs", nref * ref_side * ref_side), ("img", tokens)]
    seq = sum(length for _, length in segments)

    blk = new_block(ctx, name, TransformerBlock, dim, params.mlp_dim, heads,
                    params.adaln_dim, relay_stores=RELAY_STORES, pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)
    x = randn(ctx, 1, seq, dim)

    # One table for the run, from the layout, as the adapter builds it before the loop.
    positions = [broadcast_positions(ctx.txt, 3, device=ctx.tdev)]
    start = ctx.txt
    for _ in range(nref):
        positions.append(
            grid_positions([1, ref_side, ref_side], start=[start] * 3, device=ctx.tdev)
        )
        start += ref_side + 1
    positions.append(
        grid_positions([1, side, side], start=[IMAGE_POSITION_OFFSET] * 3, device=ctx.tdev)
    )
    build = interleaved_mrope(head_dim, params.rope_theta, params.mrope_section)
    pe = tuple(t.to(ctx.dtype) for t in build(torch.cat(positions)))

    # One row per run from the timestep, broadcast over the sequence by every block.
    adaln = randn(ctx, 1, 1, params.adaln_dim)

    def run():
        mark_token_axis(x, *pe)
        return blk(x, adaln, pe)

    flops = gemm_flops((gemm_params(blk), seq)) + attn_flops(heads, head_dim, ((seq, seq),))
    detail = " ".join(f"{label}={length}" for label, length in segments if length)
    return Case(run, flops, seq, detail=detail)


def h3_params():
    """The H3-Image geometry ``detect_params`` reads off the shipped checkpoint's header."""
    from thenoise.dit.h3.trunk import H3Params

    return H3Params(hidden_size=5376, num_layers=50, token_refiner_layers=2,
                    num_heads=56, head_dim=128, ffn_hidden_size=14336,
                    latents_dim=24, text_dim=5120, rope_inv_freq=16,
                    adaln_grid=1025, adaln_dim=8, pdd_steps=6, pdd_sigmas=())


@fixture("h3_image", "block", CACHE_SCENARIOS)
def h3_image_block(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """H3-Image: single-stream block over a packed ``[text | target | references]``.

    References are packed last so the cache can freeze them; the modulation is projected
    outside the compiled block, so ``run`` does both, as the model's block loop does.
    """
    from thenoise.dit.h3.layout import Layout
    from thenoise.dit.h3.trunk import DiTBlock, _spans
    from thenoise.dit.h3.checkpoint import PAD_STORES, RELAY_STORES
    from thenoise.utils.rope import split_half_rope_axes

    params = h3_params()
    name = "h3_image/block"
    cells = 2 * grid_side(tokens)          # one DiT row is a 2x2 latent patch
    refs = n_refs(ctx, scenario)
    read = scenario == "read"
    layout = Layout.image(ctx.txt, cells, cells, ((cells, cells),) * refs)
    n = layout.video_span[1] if read else layout.seq_len

    blk = new_block(ctx, name, DiTBlock, params, ctx.dtype, relay_stores=RELAY_STORES,
                    pad_stores=PAD_STORES)
    seed_inputs(name, scenario, tokens)
    x = randn(ctx, 1, n, params.hidden_size)
    t_emb = randn(ctx, 2, params.adaln_dim)     # the step's t, and the refs' pinned one

    # The frequencies themselves come from the checkpoint; only their count is a shape.
    inv_freq = 1.0 / 1000 ** (torch.arange(params.rope_inv_freq, device=ctx.tdev,
                                           dtype=torch.float32) / params.rope_inv_freq)
    pos = layout.position_ids.to(ctx.tdev, torch.float32)[:n]
    cos, sin = (t.to(ctx.dtype) for t in split_half_rope_axes(inv_freq)(pos))
    # Any step below the pinned condition timestep answers two rows, which is what
    # ``t_emb`` carries: the step's, and the one the references read.
    steps = layout.timesteps(video=0.5)
    rows = [row for row in layout.modulation_rows(steps) if row[0] < n]

    bufs = None
    kv_shape = (1, params.num_heads, layout.seq_len, params.head_dim)
    if scenario != "plain":
        cache = new_cache("suffix")
        cache_buffers(cache, ("attn", 0), "fill", kv_shape, ctx)
        if read:
            cache.set_filled()
        bufs = cache_buffers(cache, ("attn", 0), scenario, kv_shape, ctx, prime=read)

    def run():
        return blk(x, _spans(rows, blk.adaln_proj(t_emb)), (cos, sin), bufs)

    flops = gemm_flops((gemm_params(blk), n))
    flops += attn_flops(params.num_heads, params.head_dim, ((n, kv_shape[2]),))
    return Case(run, flops, n, detail=f"{len(rows)} spans of {kv_shape[2]}")


@fixture("h3_image", "refiner", fixed_seq=True)
def h3_image_refiner(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """H3-Image's prompt stream: two unmodulated, unrotated blocks over the text."""
    from thenoise.dit.h3.trunk import RefinerBlock
    from thenoise.dit.h3.checkpoint import PAD_STORES, RELAY_STORES

    params = h3_params()
    name = "h3_image/refiner"
    blk = new_block(ctx, name, RefinerBlock, params, relay_stores=RELAY_STORES,
                    pad_stores=PAD_STORES)
    seed_inputs(name, scenario, ctx.txt)
    x = randn(ctx, 1, ctx.txt, params.hidden_size)

    def run():
        return blk(x)

    flops = gemm_flops((gemm_params(blk), ctx.txt))
    flops += attn_flops(params.num_heads, params.head_dim, ((ctx.txt, ctx.txt),))
    return Case(run, flops, ctx.txt, detail=f"txt={ctx.txt}")


# ------------------------------------------------------------------ video blocks
#: The geometry the Wan 2.2 checkpoints' headers report: the two 14B experts share it,
#: and TI2V-5B is the narrower sibling. ``freq_dim``/``text_dim`` reach no block, but
#: they belong to the same header, so they ride along rather than being invented twice.
WAN_14B = {"in_channels": 16, "out_channels": 16, "dim": 5120, "num_layers": 40,
           "ffn_dim": 13824, "freq_dim": 256, "text_dim": 4096, "patch_size": (1, 2, 2)}
WAN_5B = {**WAN_14B, "in_channels": 48, "out_channels": 48, "dim": 3072,
          "num_layers": 30, "ffn_dim": 14336}
WAN_FRAMES = 21             # a 5-second Wan clip: 81 frames at 16 fps over the codec's
                            # temporal packing. How a rung is split across the three axes
                            # costs nothing — the FLOPs follow the token count — it only
                            # has to be the grid a block really attends over.


def _wan_case(ctx: Ctx, tokens: int, role: str, geometry: dict, token_temb: bool) -> Case:
    """One Wan 2.2 block over a video token stream, self-attention plus cross-attention."""
    from thenoise.dit.wan_video.checkpoint import PAD_STORES, RELAY_STORES
    from thenoise.dit.wan_video.model import Wan22Params, WanNativeBlock
    from thenoise.utils.dynamo import mark_token_axis
    from thenoise.utils.positions import grid_positions

    params = Wan22Params(**geometry)
    name = f"wan22/{role}"
    heads, head_dim = params.heads, params.head_dim
    frames = WAN_FRAMES
    side = int(round(math.sqrt(max(tokens, frames) / frames)))
    n = frames * side * side
    txt = ctx.txt

    blk = new_block(ctx, name, WanNativeBlock, params, relay_stores=RELAY_STORES,
                    pad_stores=PAD_STORES)
    # The table a checkpoint fills, which the class leaves empty.
    nn.init.normal_(blk.scale_shift_table, std=0.02)
    # ``WanNativeDiT.apply_precision`` keeps the norms and the modulation table in fp32
    # while the trunk stays at the checkpoint's dtype, and the block feeds them
    # ``x.float()``; ``new_block`` cast the whole block to the compute dtype.
    for norm in (blk.norm1, blk.norm2, blk.norm3):
        norm.float()
    blk.scale_shift_table.data = blk.scale_shift_table.data.float()
    seed_inputs(name, "plain", n)

    x = randn(ctx, 1, n, params.dim)
    context = randn(ctx, 1, txt, params.dim)
    # WanNativeRoPE's own axes — the head split three ways over the (t, h, w) grid — and
    # stored without a dtype as the model stores it, so the table stays fp32.
    hw = 2 * (head_dim // 6)
    rope = rope_cache(ctx, [head_dim - 2 * hw, hw, hw], 10000.0).store(
        "bench", grid_positions([frames, side, side], device=ctx.tdev).reshape(1, -1, 3))
    # The modulation the block is handed rather than the timestep: T2V runs one row for
    # the batch, I2V one row per token.
    temb = randn(ctx, 1, n, 6, params.dim) if token_temb else randn(ctx, 1, 6, params.dim)

    def run():
        mark_token_axis(x, context, rope)
        if temb.ndim == 4:
            mark_token_axis(temb)
        return blk(x, context, temb, rope)

    # Cross-attention feeds its K and V the prompt alone; every other projection the
    # whole clip.
    prompt = gemm_params(blk.attn2.to_k) + gemm_params(blk.attn2.to_v)
    flops = gemm_flops((gemm_params(blk) - prompt, n), (prompt, txt))
    flops += attn_flops(heads, head_dim, ((n, n), (n, txt)))
    return Case(run, flops, n, detail=f"{params.dim}w {frames}x{side}x{side} txt={txt}")


@fixture("wan22", "block")
def wan22_block(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """Wan 2.2's 14B block: the trunk both experts run, over a 5-second clip.

    Self-attention over the clip, cross-attention over the prompt, and the batch's one
    AdaLN row.
    """
    return _wan_case(ctx, tokens, "block", WAN_14B, token_temb=False)


@fixture("wan22", "block_i2v")
def wan22_block_i2v(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """The same 14B block with an I2V modulation: a row per token instead of per batch.

    Six copies of the token stream reach every layer, in fp32, next to the activations
    themselves.
    """
    return _wan_case(ctx, tokens, "block_i2v", WAN_14B, token_temb=True)


@fixture("wan22", "block_5b")
def wan22_block_5b(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """TI2V-5B's block: the same recipe at 24 heads and 14336-wide FFN."""
    return _wan_case(ctx, tokens, "block_5b", WAN_5B, token_temb=False)


# ------------------------------------------------------------------------------ ltx

#: As `ltx-2.3-22b-distilled-1.1.safetensors` states them, read out of its header by
#: ``detect_params``: video trunk 4096 over 32 heads of 128, audio trunk 2048 over 32
#: heads of 64, each stream's prompt width equal to its own trunk, prompt modulation on.
#: Both releases carry these numbers; 2.5 adds the keyframe embedding, which is outside
#: the block.
LTX_VDIM, LTX_ADIM = 4096, 2048
LTX_ACROSS = 2048           # the reciprocal attentions' width, which both sides share:
                            # they run on the audio heads, so a rotation of 64 channels
LTX_FRAMES = 16           # five seconds at 24 fps over the video codec's 8x folding,
                          # which makes the default ladder 16x16x16, 16x24x24, 16x32x32
LTX_FPS = 24
LTX_VIDEO_SCALE = 8         # the video codec's temporal folding, which turns the latent
                            # frame count back into the seconds a clip lasts
LTX_AUDIO_SCALE = 4       # the audio codec's temporal folding: 25 latent tokens a second
LTX_AUDIO_TPS = (16000 / 160) / LTX_AUDIO_SCALE


def _ltx_projections(attn) -> tuple[int, int]:
    """One attention's weights, split by the stream that feeds them: ``q``, ``o`` and
    the gate see the queries; ``k`` and ``v`` see the keys, which for the prompt and
    cross-modality attentions is a different stream at a different length."""
    query = gemm_params(attn.to_q) + gemm_params(attn.to_out)
    if attn.to_gate_logits is not None:
        query += gemm_params(attn.to_gate_logits)
    return query, gemm_params(attn.to_k) + gemm_params(attn.to_v)


def _ltx_case(ctx: Ctx, tokens: int, role: str, token_timestep: bool) -> Case:
    """One LTX AV block: both streams, both prompt attentions, and the two reciprocal
    cross-modal ones that make it one model rather than two.

    A rung is a *clip*, so the video grid keeps its temporal axis. The audio stream is
    however many tokens the same duration costs the audio codec, and so does not follow
    the resolution — exactly as in a render, where a step's two streams differ in length
    and only one of them moves between resolutions.

    The modulation tensors are the block's inputs rather than the timesteps: rows of
    ``dim`` per AdaLN slot, one row for the batch except where noted. Phases come from
    ``AVRope``, which is where the model gets them, in fp32 beside bf16 activations.
    """
    from thenoise.dit.ltx_video.checkpoint import PAD_STORES, RELAY_STORES
    from thenoise.dit.ltx_video.rope import AVRope
    from thenoise.dit.ltx_video.transformer import (AUDIO_HEAD_DIM, VIDEO_HEAD_DIM,
                                                    _AVBlock)
    from thenoise.utils.attention import AttentionParams
    from thenoise.utils.dynamo import mark_token_axis

    vdim, adim = LTX_VDIM, LTX_ADIM
    vheads, aheads = vdim // VIDEO_HEAD_DIM, adim // AUDIO_HEAD_DIM
    vctx, actx = vdim, adim           # a release ships each prompt width as its trunk
    frames = LTX_FRAMES
    side = int(round(math.sqrt(max(tokens, frames) / frames)))
    n = frames * side * side
    seconds = ((LTX_VIDEO_SCALE * (frames - 1) + 1) / LTX_FPS)
    audio_tokens = max(1, round(seconds * LTX_AUDIO_TPS))
    txt = ctx.txt
    name = f"ltx/{role}"

    blk = new_block(ctx, name, _AVBlock, vdim, adim, vheads, aheads, VIDEO_HEAD_DIM,
                    AUDIO_HEAD_DIM, vctx, actx, True, True, True, True, True, True,
                    relay_stores=("dit" in RELAY_STORES), pad_stores=("dit" in PAD_STORES))
    seed_inputs(name, "plain", n)

    v = randn(ctx, 1, n, vdim)
    a = randn(ctx, 1, audio_tokens, adim)
    vtext, atext = randn(ctx, 1, txt, vctx), randn(ctx, 1, txt, actx)
    # What the transformer decides once per step, outside the compiled block: an unpadded
    # prompt reaches the attentions as no operand at all.
    vtext_params = atext_params = AttentionParams.create_attention_params_from_mask(
        0, torch.ones(1, txt, dtype=torch.bool, device=ctx.tdev))
    # 9 AdaLN slots per stream once prompt modulation is wired in: 6 for the block's own
    # norms and gates, 3 more for the prompt attention's.
    vtime = randn(ctx, 1, n if token_timestep else 1, 9 * vdim)
    atime = randn(ctx, 1, 1, 9 * adim)
    v_cross, a_cross = randn(ctx, 1, 1, 4 * vdim), randn(ctx, 1, 1, 4 * adim)
    v_gate, a_gate = randn(ctx, 1, 1, vdim), randn(ctx, 1, 1, adim)
    v_prompt, a_prompt = randn(ctx, 1, 1, 2 * vdim), randn(ctx, 1, 1, 2 * adim)

    dev = ctx.tdev
    v_rope = AVRope(vdim, vheads, modality="video").video(1, frames, side, side,
                                                          float(LTX_FPS), dev)
    a_rope = AVRope(adim, aheads, modality="audio",
                    scale_factors=(LTX_AUDIO_SCALE,)).audio(1, audio_tokens, dev)
    # Cross-modality attention carries only each stream's time coordinate.
    v_ca_rope = AVRope(LTX_ACROSS, vheads, modality="video").video_time(
        1, frames, side, side, float(LTX_FPS), dev)
    a_ca_rope = AVRope(LTX_ACROSS, aheads, modality="audio",
                       scale_factors=(LTX_AUDIO_SCALE,)).audio(1, audio_tokens, dev)

    def run():
        mark_token_axis(v, a, vtext, atext, vtime, atime, v_cross, a_cross,
                        v_gate, a_gate, v_prompt, a_prompt)
        mark_token_axis(*v_rope, *a_rope, *v_ca_rope, *a_ca_rope, dim=-2)
        return blk(v, a, vtext, atext, vtime, atime, v_cross, a_cross, v_gate, a_gate,
                   v_prompt, a_prompt, v_rope, a_rope, v_ca_rope, a_ca_rope,
                   vtext_params, atext_params, None)

    video, audio = (vheads, VIDEO_HEAD_DIM), (aheads, AUDIO_HEAD_DIM)
    flops = 0.0
    for attn, shape, queries, keys in (
            (blk.attn1, video, n, n),
            (blk.audio_attn1, audio, audio_tokens, audio_tokens),
            (blk.attn2, video, n, txt),
            (blk.audio_attn2, audio, audio_tokens, txt),
            # The reciprocal attentions run on the audio heads on both sides.
            (blk.audio_to_video_attn, audio, n, audio_tokens),
            (blk.video_to_audio_attn, audio, audio_tokens, n)):
        query, key_values = _ltx_projections(attn)
        flops += gemm_flops((query, queries), (key_values, keys))
        flops += attn_flops(*shape, ((queries, keys),))
    flops += gemm_flops((gemm_params(blk.ff), n), (gemm_params(blk.audio_ff),
                                                   audio_tokens))
    return Case(run, flops, n + audio_tokens,
                detail=f"{vdim}+{adim}w {frames}x{side}x{side} a={audio_tokens} txt={txt}")


@fixture("ltx", "av")
def ltx_av(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """LTX 2.3/2.5's AV block at 22B, one timestep row for the batch."""
    return _ltx_case(ctx, tokens, "av", token_timestep=False)


@fixture("ltx", "av_i2v")
def ltx_av_i2v(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """The same block as an image-conditioned step runs it: a timestep row per video
    token, because the reference frame's tokens are pinned to a different one."""
    return _ltx_case(ctx, tokens, "av_i2v", token_timestep=True)


H3D = dict(hidden_size=2048, depth=21, num_heads=16, head_dim=128,
           in_channels=64, out_channels=64, context_dim=1024, mlp_ratio=4,
           num_experts=8)
H3D_MOE_LAYERS = 6
H3D_PICTURE = 1370


def _hunyuan3d21_case(ctx: Ctx, tokens: int, moe: bool, skip: bool) -> Case:
    """One shape block over latent tokens, led by the timestep token the model prepends."""
    from thenoise.dit.hunyuan3d21 import Hunyuan3D21ShapeParams
    from thenoise.dit.hunyuan3d21.models import PAD_STORES, ShapeBlock
    from thenoise.utils.dynamo import mark_token_axis

    params = Hunyuan3D21ShapeParams(moe_layers=H3D_MOE_LAYERS if moe else 0, **H3D)
    role = "block_moe" if moe else ("block_skip" if skip else "block")
    blk = new_block(ctx, f"hunyuan3d21/{role}", ShapeBlock, params,
                    moe=moe, skip=skip, relay_stores=False, pad_stores=PAD_STORES)
    seq = tokens + 1
    seed_inputs(f"hunyuan3d21/{role}", "plain", seq)

    x = randn(ctx, 1, seq, params.hidden_size)
    context = randn(ctx, 1, H3D_PICTURE, params.context_dim)
    skip_value = randn(ctx, 1, seq, params.hidden_size) if skip else None

    def run():
        mark_token_axis(x, context, skip_value)
        return blk(x, context, skip_value)

    picture = gemm_params(blk.attn2.to_k) + gemm_params(blk.attn2.to_v)
    weights = gemm_params(blk) - picture
    if moe:
        weights += params.top_k * gemm_params(blk.moe.experts[0]) - gemm_params(blk.moe.experts)
    flops = gemm_flops((weights, seq), (picture, H3D_PICTURE))
    flops += attn_flops(params.num_heads, params.head_dim, ((seq, seq), (seq, H3D_PICTURE)))
    return Case(run, flops, seq,
                detail=f"{params.hidden_size}w {params.num_heads}x{params.head_dim} "
                       f"pic={H3D_PICTURE}" + " +skip" * skip)


@fixture("hunyuan3d21", "block")
def hunyuan3d21_block(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """Blocks 0-10: self-attention, the picture, one FFN."""
    return _hunyuan3d21_case(ctx, tokens, moe=False, skip=False)


@fixture("hunyuan3d21", "block_skip")
def hunyuan3d21_block_skip(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """Blocks 11-14: the same, with a LIFO skip folded in first at twice the width."""
    return _hunyuan3d21_case(ctx, tokens, moe=False, skip=True)


@fixture("hunyuan3d21", "block_moe")
def hunyuan3d21_block_moe(ctx: Ctx, tokens: int, scenario: str) -> Case:
    """Blocks 15-20: skip plus the mixture of experts, whose routing stays eager."""
    return _hunyuan3d21_case(ctx, tokens, moe=True, skip=True)


# ------------------------------------------------------------------ measurement
@dataclass
class Timing:
    """What one case cost. ``groups`` is the raw evidence behind ``ms`` and ``cov_pct``."""

    ms: float
    cov_pct: float
    groups: list[float]
    peak_gib: float
    compile_s: float


def measure(run, ctx: Ctx) -> Timing:
    """One call to compile, ``ctx.warmup`` warmups, then ``repeats`` x ``iters`` timed."""
    sync = torch.cuda.synchronize if ctx.device == "cuda" else (lambda: None)
    with torch.no_grad():
        t0 = time.perf_counter()
        run()                                      # compiles
        sync()
        compile_s = time.perf_counter() - t0
        for _ in range(ctx.warmup):
            run()
        sync()
        if ctx.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        groups = []
        for _ in range(ctx.repeats):
            t0 = time.perf_counter()
            for _ in range(ctx.iters):
                run()
            sync()
            groups.append((time.perf_counter() - t0) * 1000 / ctx.iters)
    groups.sort()
    mean = sum(groups) / len(groups)
    var = sum((g - mean) ** 2 for g in groups) / len(groups)
    peak = torch.cuda.max_memory_allocated() / 2**30 if ctx.device == "cuda" else 0.0
    return Timing(groups[len(groups) // 2], 100 * math.sqrt(var) / mean,
                  [round(g, 4) for g in groups], peak, compile_s)


#: The attention servers a case can reach, keyed by the profiler name of the op each one
#: dispatches (a prefix, so ``_out`` and ``_masked`` variants count with their kernel).
#: First match wins, which is what puts SDPA's math fallback apart from its fused kernels.
ATTENTION_SERVERS = (("comfy_kitchen::bf16_attention", "bf16"),
                     ("comfy_kitchen::int8_attention", "int8"),
                     ("comfy_kitchen::sol_attn", "sol"),
                     ("thenoise::wide_head_attention", "triton"),
                     ("aten::_scaled_dot_product_attention_math", "math"),
                     ("aten::_scaled_dot_product_", "sdpa"))
# A Python custom op called from a compiled graph leaves no CPU event, only its kernel;
# so the wide-head op is also counted by its Triton kernel, when its op went unseen.
ATTENTION_KERNELS = (("_attention_kernel", "triton"),)


def attention_census(run) -> str:
    """The attention kernels one call of ``run`` executed, e.g. ``bf16x2 sdpa``.

    The dispatch picks a server per call, from the shape, the run's permissions and the
    hardware, and a compiled block hides that choice from Python, so a label written
    from the fixture would be a guess. This asks the profiler which ops ran. It is one
    extra call after the timing and is never part of it.
    """
    from torch.profiler import ProfilerActivity, profile

    gpu = torch.cuda.is_available()
    sync = torch.cuda.synchronize if gpu else (lambda: None)
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if gpu else [])
    saved = os.dup(2)                      # Kineto logs every start and stop on stderr
    try:
        quiet = os.open(os.devnull, os.O_WRONLY)
        os.dup2(quiet, 2)
        os.close(quiet)
        with torch.no_grad(), profile(activities=activities) as prof:
            run()
            sync()
    finally:
        os.dup2(saved, 2)
        os.close(saved)
    counts = dict.fromkeys(server for _, server in ATTENTION_SERVERS)
    launched = dict.fromkeys((server for _, server in ATTENTION_KERNELS), 0)
    for event in prof.key_averages():
        server = next((s for prefix, s in ATTENTION_SERVERS if event.key.startswith(prefix)),
                      None)
        if server:
            counts[server] = (counts[server] or 0) + event.count
        kernel = event.key.removesuffix(".kd")
        server = next((s for name, s in ATTENTION_KERNELS if kernel == name), None)
        if server:
            launched[server] += event.count
    for server, n in launched.items():
        counts[server] = counts[server] or n or None
    return " ".join(s if n == 1 else f"{s}x{n}" for s, n in counts.items() if n) or "none"


def watchlist(results: list[dict], cov_warn: float = 1.0, decay_pct: float = 25.0,
              int8_gain: float = 2.0, show: int = 5) -> None:
    """Rows worth a second look inside *this* snapshot, printed as they are found.

    Three cheap rules, no judgement: a case that was not stable (``±%`` over
    ``cov_warn``), a block that ends the ladder costing more per FLOP than it started
    it, and an int8 case that did not beat the bf16 one timed next to it by at least
    ``int8_gain`` percent. Blocks that get *better* along the ladder are only counted,
    never listed — that is normal, since attention's share of the FLOPs grows with
    length — so what is left is decay, the one thing a single snapshot cannot show
    otherwise. A quantized GEMM that finds no kernel for its shape dequantizes and
    carries on in bf16, and the third rule is the only trace that leaves: an int8 row
    costing what its bf16 twin costs, reported by nothing else in the run.
    """
    ok = [r for r in results if r["status"] == "ok"]
    noisy = sorted((r for r in ok if r["cov_pct"] > cov_warn), key=lambda r: -r["cov_pct"])
    twin_ms = {(r["model"], r["block"], r["scenario"], r["image_tokens"]): r["ms"]
               for r in ok if r["weights"] == "bf16"}
    flat = []
    for r in ok:
        if r["weights"] == "bf16":
            continue
        twin = twin_ms.get((r["model"], r["block"], r["scenario"], r["image_tokens"]))
        if twin and r["ms"] >= twin * (1 - int8_gain / 100):
            flat.append((100 * (1 - r["ms"] / twin), r, twin))
    series: dict[tuple[str, str, str, str], list[dict]] = {}
    for r in ok:
        series.setdefault((r["model"], r["block"], r["scenario"], r["weights"]), []).append(r)
    decaying, gaining = [], 0
    for key, rows in series.items():
        if len(rows) < 2:
            continue
        rows.sort(key=lambda r: r["image_tokens"])
        lost = 100 * (1 - rows[-1]["tflops"] / max(r["tflops"] for r in rows))
        if lost > decay_pct:
            decaying.append((lost, key, rows))
        elif 100 * (rows[-1]["tflops"] / rows[0]["tflops"] - 1) > decay_pct:
            gaining += 1
    if not (decaying or noisy or flat):
        print(f"\nwatchlist: clean (no block losing {decay_pct:.0f}% of its TFLOPS along "
              f"the ladder, every int8 case at least {int8_gain:.0f}% under its bf16 "
              f"twin, every case under ±{cov_warn}%)")
        return
    print("\nwatchlist")
    for lost, key, rows in sorted(decaying, key=lambda d: -d[0]):
        track = "  ".join(f"{r['image_tokens']}:{r['tflops']:.1f}" for r in rows)
        print(f"  {'/'.join(key):38s} loses {lost:3.0f}% of its TFLOPS  {track}")
    if gaining:
        print(f"  {'':38s} ({gaining} block(s) gain {decay_pct:.0f}% along the ladder "
              f"instead — normal, attention's share grows)")
    for gain, r, twin in sorted(flat, key=lambda t: t[0])[:show]:
        verdict = f"saves only {gain:.1f}%" if gain > 0 else f"costs {-gain:.0f}% MORE"
        print(f"  {'/'.join((r['model'], r['block'], r['scenario'], 'int8')):38s} "
              f"{verdict:>16s}  {r['ms']:.2f} vs {twin:.2f} ms at "
              f"{r['image_tokens']} tokens")
    if len(flat) > show:
        print(f"  {'':38s} (+{len(flat) - show} more int8 rows under {int8_gain:.0f}% of "
              f"their bf16 twin)")
    for r in noisy[:show]:
        print(f"  {'/'.join((r['model'], r['block'], r['scenario'], r['weights'])):38s} "
              f"unstable: ±{r['cov_pct']:.1f}% at {r['image_tokens']} tokens")
    if len(noisy) > show:
        print(f"  {'':38s} (+{len(noisy) - show} more over ±{cov_warn}%)")


def git_info() -> dict:
    def git(*cmd) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True,
                                  timeout=10).stdout.strip()
        except Exception:                                       # noqa: BLE001
            return ""

    return {"sha": git("git", "rev-parse", "HEAD"),
            "describe": git("git", "describe", "--always", "--dirty"),
            "dirty": bool(git("git", "status", "--porcelain"))}


def env_info(device: str) -> dict:
    info = {"python": sys.version.split()[0],
            "torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
            "device": device}
    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["arch"] = getattr(props, "gcnArchName", "") or ""
        info["total_gib"] = round(props.total_memory / 2**30, 1)
    info["vars"] = {k: os.environ[k] for k in BENCH_VARS if k in os.environ}
    return info


def device_slug(info: dict) -> str:
    slug = (info.get("arch") or info.get("gpu") or info["device"]).split("(")[0].strip()
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", slug) or "device"


# -------------------------------------------------------------------------- CLI
def select(models: str) -> list[Fixture]:
    """The fixtures the comma-separated filter names exactly: a ``model/block`` key, a
    whole model, or a block name — always the whole name, since a prefix silently changes
    how many rows a comparison has."""
    wanted = {w.strip() for w in models.split(",") if w.strip()}
    keep = [f for f in FIXTURES
            if f"{f.model}/{f.block}" in wanted or f.model in wanted or f.block in wanted]
    if not keep:
        raise SystemExit(f"no block matches {models}\nknown: "
                         f"{', '.join(f.model + '/' + f.block for f in FIXTURES)}")
    return keep


def case_list(fixtures: list[Fixture], tokens: list[int], refs: int,
              weight_modes: tuple[str, ...]):
    """Canonical order: every block at one token count, then the next count.

    A block whose sequence does not depend on the ladder is text-only, so the other
    rungs would repeat the same measurement under a different key: it runs once. The
    two formats of one block/scenario/count stay adjacent: they are read as a ratio,
    so they should share a thermal moment.
    """
    return [(f, t, s, w) for t in tokens for f in fixtures
            if t == tokens[0] or not f.fixed_seq
            for s in (f.scenarios if refs else ("plain",)) for w in weight_modes]


def main() -> None:
    torch._dynamo.config.recompile_limit = 256
    from thenoise.utils.attention import resolve_attention_kernels
    from thenoise.utils.device_patches import apply_device_patches
    from thenoise.utils.optimizations import INT8_ATTENTION, set_run

    ap = argparse.ArgumentParser(
        description="Snapshot the cost of every DiT transformer block.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="blocks: " + ", ".join(f"{f.model}/{f.block}" for f in FIXTURES))
    ap.add_argument("--models", help="comma-separated model, block or model/block filter, "
                                    "matched exactly, e.g. krea2,zimage/noise")
    ap.add_argument("--tokens", default=DEFAULT_TOKENS,
                    help="image-token ladder (default %(default)s)")
    ap.add_argument("--txt", type=int, default=512, help="text / context tokens")
    ap.add_argument("--refs", type=int, default=1,
                    help="reference images per editing case; 0 drops the reference "
                         "scenarios (fill, read, edit)")
    ap.add_argument("--weights", default=",".join(WEIGHT_MODES),
                    help="weight formats to photograph, comma separated: bf16, and "
                         "int8 (INT8 + ConvRot, what an int8-convrot checkpoint "
                         "loads); default %(default)s")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iters", type=int, default=3, help="timed calls per group")
    ap.add_argument("--repeats", type=int, default=3, help="groups per case (median reported)")
    ap.add_argument("--warmup", type=int, default=1, help="calls after the compiling one")
    ap.add_argument("--out", help="JSON snapshot path (default bench-scripts/snapshots/"
                                  "<device>-<timestamp>.json)")
    ap.add_argument("--list", action="store_true", help="print the case matrix and exit")
    args = ap.parse_args()

    tokens = sorted(int(t) for t in args.tokens.split(",") if t.strip())
    if args.refs < 0 or not tokens:
        raise SystemExit("--refs must be >= 0 and --tokens must not be empty")
    weight_modes = tuple(dict.fromkeys(w.strip() for w in args.weights.split(",")
                                       if w.strip()))
    unknown = [w for w in weight_modes if w not in WEIGHT_MODES]
    if unknown:
        raise SystemExit(f"unknown --weights {', '.join(unknown)}: known are "
                         f"{', '.join(WEIGHT_MODES)}")
    fixtures = select(args.models) if args.models else list(FIXTURES)
    cases = case_list(fixtures, tokens, args.refs, weight_modes)
    if args.list:
        print("\n".join(f"{f.model}/{f.block}/{s}/{w}@{t}" for f, t, s, w in cases))
        print(f"\n{len(cases)} cases: {len(fixtures)} blocks x {len(weight_modes)} "
              f"weight formats over {len(tokens)} ladder rungs")
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no cuda/rocm device visible — run this on the GPU box")
    ctx = Ctx(device=args.device, txt=args.txt, refs=args.refs, warmup=args.warmup,
              iters=args.iters, repeats=args.repeats)   # ctx.weights: set per case

    env = env_info(args.device)
    print(f"{env.get('gpu', args.device)} | torch {torch.__version__} | hip {env.get('hip')}")
    print(f"{'/'.join(weight_modes)} | batch 1 | ladder {','.join(map(str, tokens))} "
          f"| txt {ctx.txt} | refs {ctx.refs} | warmup {ctx.warmup} + "
          f"{ctx.repeats}x{ctx.iters} timed | {len(cases)} cases")

    apply_device_patches(args.device)
    # The snapshot policy, pinned so no drift in the engine's default list can move
    # these numbers: quantized attention on, nothing else.
    set_run((INT8_ATTENTION,))
    resolve_attention_kernels(args.device)      # what a model load resolves, before any trace
    results, failed, last_tokens, case = [], 0, None, None
    stored: set[str] = set()             # fixtures whose bf16 rows carry a relayed store
    started = time.perf_counter()
    for f, t, scenario, weights in cases:
        if t != last_tokens:
            print(f"\n=== {t} image tokens ===")
            print(f"  {'block/scenario weights':34s} {'seq':>7s} {'ms':>8s} "
                  f"{'±%':>5s} {'TFLOPS':>7s} {'GiB':>6s} {'comp':>6s}  attention ran")
            last_tokens = t
        label = f"{f.model}/{f.block}/{scenario}"
        key = f"{label}/{weights}@{t}"
        entry = {"key": key, "model": f.model, "block": f.block, "scenario": scenario,
                 "weights": weights, "image_tokens": t}
        # The first call of a case compiles it, which can take a minute: print the row
        # label first so a long compile is visibly progress rather than a hang.
        print(f"  {label + ' ' + weights:34s}", end="", flush=True)
        try:
            ctx.weights, ctx.quant_note, ctx.relay_note = weights, "", ""  # new_block reads these
            case = f.build(ctx, t, scenario)
            tim = measure(case.run, ctx)
            served = attention_census(case.run)
            tflops = case.flops / (tim.ms / 1000) / 1e12
            print(f" {case.seq:7d} {tim.ms:8.2f} {tim.cov_pct:5.1f} {tflops:7.1f} "
                  f"{tim.peak_gib:6.2f} {tim.compile_s:6.1f}  {served}", flush=True)
            entry.update({"status": "ok", "seq": case.seq, "ms": round(tim.ms, 4),
                          "attention": served,
                          "cov_pct": round(tim.cov_pct, 3), "groups": tim.groups,
                          "compile_s": round(tim.compile_s, 2),
                          "tflop": round(case.flops / 1e12, 4),
                          "tflops": round(tflops, 2), "peak_gib": round(tim.peak_gib, 3),
                          "detail": " ".join(s for s in (case.detail, ctx.quant_note,
                                                         ctx.relay_note) if s)})
            if ctx.relay_note:
                stored.add(f.model)
        except Exception as exc:                                # noqa: BLE001
            print(f" {'FAILED':>7s}  {type(exc).__name__}: {str(exc)[:110]}", flush=True)
            entry.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            failed += 1
        if f.fixed_seq:
            entry["fixed_seq"] = True                             # run at one rung only
        entry["t_s"] = round(time.perf_counter() - started, 1)     # drift is not a shape
        results.append(entry)
        case = None
        gc.collect()
        if ctx.device == "cuda":
            torch.cuda.empty_cache()

    watchlist(results)

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots",
                                   f"{device_slug(env)}-{time.strftime('%Y%m%d-%H%M')}.json")
    from thenoise.utils.layout import LAYOUT_PENALTY
    snapshot = {
        "tool": "block_bench",
        "schema": SCHEMA,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - started, 1),
        "git": git_info(),
        "env": env,
        "protocol": {"dtype": "bfloat16", "batch": 1, "grad": False,
                     "compile": "as-shipped", "weights": list(weight_modes),
                     "convrot_group": CONVROT_GROUP, "tokens": tokens,
                     "txt_tokens": ctx.txt, "refs": ctx.refs, "warmup": ctx.warmup,
                     "iters": ctx.iters, "repeats": ctx.repeats,
                     "order": "token count ascending, fixtures in registry order, "
                             "bf16 then int8 for each case",
                     # Which rows were built in the store their model's loader leaves, and
                     # whether this backend is one where that store exists at all.
                     "store": {"penalty": LAYOUT_PENALTY, "relayed": sorted(stored)}},
        "cases": results,
    }
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(snapshot, fh, indent=2)
        fh.write("\n")
    print(f"\nwrote {out}  ({len(results) - failed}/{len(results)} cases ok, "
          f"{time.perf_counter() - started:.0f} s)")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Score block-sparse arms against captured activations: quality first, then cost.

Reads the repository ``attn_capture.py`` writes (``manifest-<mode>.json`` + one safetensors per
call), recomputes the reference offline, and runs every arm through the real kernel. Two error
columns because they answer different questions: against the fp32 reference is the arm's absolute
quality; against the fp16 dense path is the change a viewer would see, which is the one that
decides. Both are needed to read the floor: this kernel stages Q and K as int8, so an arm that
keeps every block exact still lands a few percent out, and anything near that is staging rather
than routing.

Density and recall come from a fp32 port of the reference's routing rules, because the kernel
reports nothing about its decisions. ``--selfcheck`` shows the port and the eager reference agree
on which blocks are exact, so those columns describe the kernel's routing modulo the int8 staging;
the kernel's own output is what the error columns measure.

    .venv/bin/python bench-scripts/sparse/sol_sweep.py --selfcheck
    .venv/bin/python bench-scripts/sparse/sol_sweep.py --repo ~/noise-buffers/h3 --mode dense --time \
        --json sweep.json

No weights, no checkpoint, no server. Run it on the box the buffers came from: the ms column is
kernel-only, operands already arranged, one call — a cost ordering, not an end-to-end prediction.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import json
import statistics
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from comfy_kitchen import sol_attn
from comfy_kitchen.backends.hip import sol_attn as sol_attn_hip, sol_key_order

from thenoise.utils.attention import attention as engine_attention
from thenoise.utils.sol_attention import BLOCK

#: The configuration budget routing replaced: threshold and per-row augmentation, no grouping.
#: Written here rather than read from production, so that changing what ships cannot silently
#: move the reference an arm is measured against.
REF_TAU, REF_AUG = 1.3, 256


# ------------------------------------------------------------------ operands

def token_major(x: torch.Tensor, axes: str) -> torch.Tensor:
    """Whatever the recorder stored, in the ``(B, T, H, D)`` order the kernel reads."""
    key = axes.replace(",", "").replace(" ", "").upper()
    if key == "BTHD":
        return x
    if key == "BHLD":
        return x.transpose(1, 2)
    raise ValueError(f"{axes!r}: a patch says B,T,H,D or B,H,L,D")


def token_count(shape: list[int], axes: str) -> int:
    key = axes.replace(",", "").replace(" ", "").upper()
    return shape[1] if key == "BTHD" else shape[2]


def load_record(repo: Path, rec: dict):
    from safetensors import safe_open
    with safe_open(repo / f"{rec['name']}.safetensors", framework="pt") as fh:
        tensors = [fh.get_tensor(name) for name in ("q", "k", "v")]
    scale = rec.get("scale") or ""
    return tensors, (float(scale) if scale else None)


def blocks_of(t: int) -> int:
    return (t + BLOCK - 1) // BLOCK


# ------------------------------------------------- the reference, and its mass

@torch.no_grad()
def reference_and_mass(q, k, v, scale, rows, orders=()):
    """fp32 dense attention, and where each query block's softmax weight lands.

    The mass is what turns a block mask into recall without a second pass over the T² scores,
    which are the most expensive thing here: one chunked pass yields the reference output and the
    per-row weight per key block, and the block groupings are taken from that afterwards.

    ``orders`` are the ``sol_key_order`` permutations the sweep will run arms under. A reordered
    block holds a different token set — and ``order`` permutes queries as well as keys and values,
    so both axes of the mass have to be regrouped per order, which is why they are collected in the
    same pass rather than derived from the plain one later.

    The two axes may differ in length: qwen-image-2.1's image-segment call attends a subset of
    the key rows as its queries, and its mass strip is rectangular — query blocks by key blocks.
    """
    b, t, h, d = q.shape
    tk = k.shape[1]
    if b != 1:
        raise SystemExit("the mass pass is written for batch 1, which is what a capture is")
    scale = scale if scale is not None else d ** -0.5
    n = blocks_of(t)
    pad = n * BLOCK
    nk = blocks_of(tk)
    padk = nk * BLOCK
    out = torch.empty((b, t, h, d), dtype=torch.float32, device=q.device)
    # one (query row, key block) strip reused per head, per grouping: the block groupings that
    # matter are taken from it after the chunk loop, when the whole query axis is in hand.
    strips = {"plain": torch.empty((t, nk), dtype=torch.float32, device=q.device)}
    for start in orders:
        strips[start] = torch.empty((t, nk), dtype=torch.float32, device=q.device)

    def grouped(strip):
        """Rows grouped into query blocks. The last block is ragged — a captured T is the clip's
        tokens plus the prompt's, so it is rarely a whole number of blocks — and its mean is over
        the rows that exist, or that block's mass would be diluted by the padding."""
        padded = F.pad(strip, (0, 0, 0, pad - t)).view(n, BLOCK, nk)
        return padded.sum(1) / live.view(-1, 1)

    live = torch.full((n,), float(BLOCK), device=q.device)
    live[-1] = float(t - (n - 1) * BLOCK)
    masses = {key: torch.zeros((b, h, n, nk), device=q.device) for key in strips}
    qt, kt, vt = (x.permute(0, 2, 1, 3) for x in (q, k, v))
    for head in range(h):
        qh, kh, vh = (x[0, head].float() for x in (qt, kt, vt))
        keyed = {start: order[0, head].long() for start, order in orders.items()}
        rows_of = dict(keyed)
        for r0 in range(0, t, rows):
            r1 = min(r0 + rows, t)
            p = torch.softmax(qh[r0:r1] @ kh.transpose(0, 1) * scale, dim=-1)
            out[0, r0:r1, head] = p @ vh
            strips["plain"][r0:r1] = F.pad(p, (0, padk - tk)).view(r1 - r0, nk, BLOCK).sum(-1)
            for start, order in keyed.items():
                po = p.index_select(1, order)
                strips[start][r0:r1] = F.pad(po, (0, padk - tk)).view(r1 - r0, nk, BLOCK).sum(-1)
            del p
        masses["plain"][0, head] = grouped(strips["plain"])
        for start in keyed:
            masses[start][0, head] = grouped(strips[start].index_select(0, rows_of[start]))
        del qh, kh, vh
    return out, masses


def reference_cached(repo, rec, q, k, v, scale, rows, orders, cache_dir):
    """:func:`reference_and_mass` with the result kept on disk, per permutation.

    Worth its bytes: the pass is the most expensive thing the sweep does, it runs per buffer, and every
    arm decision after the first only re-asks the same ground truth. Re-running a candidate against
    fifteen buffers otherwise spends the hour on a reference that has not moved.

    Two keys, because they change on different clocks. The file is keyed on the buffer alone, so
    changing the arm list does not orphan it; the block masses inside are keyed on the permutation they
    were taken under, since a reordered block holds a different token set and a stale grouping is
    identified by nothing but its own bytes. A run that needs no grouping therefore hits, and a run
    that adds one grouping pays one pass and keeps what it already had.

    The reference itself is permutation independent — reordering q, k and v alike permutes the output
    and nothing else — but it shares the pass with the masses, so it is stored alongside them.

    Written through a temporary name: a run interrupted mid-save must not read as a hit.
    """
    if cache_dir is None:
        return reference_and_mass(q, k, v, scale, rows, orders)
    fingerprint = lambda x: hashlib.sha1(  # noqa: E731
        x.view(torch.uint8).reshape(-1).cpu().numpy().tobytes()).hexdigest()[:12]
    digest = hashlib.sha256()
    digest.update(f"{rec['name']}|{rows}|".encode())
    for x in (q, k, v):
        digest.update(x.view(torch.uint8).reshape(-1).cpu().numpy().tobytes())
    path = cache_dir / f"{rec['name']}-{digest.hexdigest()[:16]}.pt"

    ref, stored = None, {}
    if path.exists():
        blob = torch.load(path, map_location=q.device, weights_only=True)
        if blob.get("format") == 2:
            ref, stored = blob["ref"], blob["masses"]
        else:
            print(f"  reference: {path.name} is an older format, recomputing")
    # "plain" is a key of its own: the ungrouped arms need those masses whether or not any arm
    # regroups, and it is the same tensor every time
    under = {name: fingerprint(orders[name]) for name in orders}
    under["plain"] = "plain"
    missing = sorted({fp for fp in under.values() if fp not in stored})
    if ref is None or missing:
        want = {name: orders[name] for name in orders if under[name] in missing}
        got, masses = reference_and_mass(q, k, v, scale, rows, want)
        if ref is None:
            ref = got
        for name in masses:
            stored[under.get(name, name)] = masses[name]
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".writing")
        torch.save({"format": 2, "name": rec["name"], "rows": rows, "ref": ref.cpu(),
                    "masses": {fp: m.cpu() for fp, m in stored.items()}}, tmp)
        os.replace(tmp, path)
        print(f"  reference: {'computed' if got is not None and ref is got else 'reused'}, "
              f"{len(missing)} grouping(s) added "
              f"({sum(m.numel() * 4 for m in stored.values()) / 2**20:.0f} MiB of masses cached)")
    else:
        print(f"  reference: cache hit, the fp32 pass skipped")
    return ref, {name: stored[under[name]] for name in under}


def dense_fp16(q, k, v, scale):
    """What the deployed dense path computes on these tensors: fp16 SDPA, nothing routed."""
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                         scale=scale)
    return out.transpose(1, 2).float()


# ------------------------------------------------------- the routing, in fp32

def _pool_mean(x, n):
    b, t, h, d = x.shape
    lengths = torch.full((n,), float(BLOCK), device=x.device)
    lengths[-1] = float(t - (n - 1) * BLOCK)
    x = F.pad(x, (0, 0, 0, 0, 0, n * BLOCK - t))
    return x.reshape(b, n, BLOCK, h, d).sum(2) / lengths.view(1, -1, 1, 1)


def _topk_count(n, ratio):
    return max(0, min(n - 1, max(1, round(ratio * n))))


def _reorder(x, order):
    """``(B,T,H,D)`` rows gathered by ``order`` (B,H,T), back to token-major."""
    b, t, h, d = x.shape
    x = x.permute(0, 2, 1, 3)
    return torch.gather(x, 2, order.long().unsqueeze(-1).expand(b, h, t, d)).permute(0, 2, 1, 3)


def routing(q, k, *, tau, topk_ratio=0.0, sink_blocks=(0, 0), sink_q=(0, 0),
            scale=None, order=None):
    """Which key blocks each query block keeps exact, following the reference's rules.

    Key centroids centred on their own mean, the query-block score being the centroid score, the
    always-exact ±1 band, and sinks that neither count against nor consume a top-k budget. With an
    ``order`` both operands are regrouped first, so the band and the sinks count reordered blocks —
    which is how the kernel counts them.
    """
    b, t, h, d = q.shape
    n = blocks_of(t)
    scale = scale if scale is not None else d ** -0.5
    log2s = scale * 1.4426950408889634
    kv0, kv1 = sink_blocks
    q0, q1 = sink_q
    fk, fq = k.float(), q.float()
    if order is not None:
        fk, fq = _reorder(fk, order), _reorder(fq, order)
    kc = _pool_mean(fk, n)
    centroid = _pool_mean(fq, n)
    kcc = kc - kc.mean(1, keepdim=True)
    kc_var = kcc.pow(2).mean(1)
    s_blk = centroid.permute(0, 2, 1, 3) @ kcc.permute(0, 2, 1, 3).transpose(-1, -2) * log2s
    if topk_ratio:
        ranked = s_blk.clone()
        ranked[..., kv0:kv1] = float("-inf")
        kk = _topk_count(n - max(0, min(kv1, n) - min(kv0, n)), topk_ratio)
        exact = (ranked >= ranked.topk(kk, dim=-1).values[..., -1:]) if kk else torch.zeros_like(
            ranked, dtype=torch.bool)
    else:
        var = (centroid.pow(2) * kc_var.unsqueeze(1)).sum(-1).permute(0, 2, 1)
        exact = s_blk > (tau * torch.sqrt(var * log2s * log2s + 1e-6)).unsqueeze(-1)
    i = torch.arange(n, device=q.device)
    band = i.view(1, -1) - i.view(-1, 1) + 1
    exact |= ((band >= 0) & (band <= 2)).view(1, 1, n, n)
    exact |= ((i >= kv0) & (i < kv1)).view(1, 1, 1, n)
    exact |= ((i >= q0) & (i < q1)).view(1, 1, n, 1)
    return exact


def score_mask(mass, exact):
    """Kept fraction of key blocks, and the reference mass inside what is kept."""
    total = mass.sum(-1)
    live = total > 0
    kept = (mass * exact).sum(-1)
    recall = float((kept[live] / total[live]).mean()) if bool(live.any()) else float("nan")
    return float(exact.float().mean()), recall


@torch.no_grad()
def restricted_output(q, k, v, exact, scale, rows=256):
    """fp32 attention over the exact blocks only: the reference's ``tail=False`` branch.

    This is the oracle for :func:`routing` — two softmaxes over the same kept set agree, so a
    match against the eager reference means the mask that built this one is the reference's.
    Single batch, small T: it materialises one ``T x T`` keep mask.
    """
    b, t, h, d = q.shape
    if b != 1:
        raise SystemExit("the oracle pass is written for batch 1")
    scale = scale if scale is not None else d ** -0.5
    n = exact.shape[-1]
    qb = torch.arange(t, device=q.device) // BLOCK
    keep = exact.gather(2, qb.view(1, 1, t, 1).expand(b, h, t, n).contiguous()) \
        .repeat_interleave(BLOCK, dim=-1)[..., :t]
    neg = torch.finfo(torch.float32).min
    out = torch.empty((b, t, h, d), dtype=torch.float32, device=q.device)
    for head in range(h):
        qh, kh, vh = (x[0, :, head].float() for x in (q, k, v))
        keep_h = keep[0, head]
        for r0 in range(0, t, rows):
            r1 = min(r0 + rows, t)
            s = ((qh[r0:r1] @ kh.transpose(0, 1)) * scale).masked_fill(~keep_h[r0:r1], neg)
            out[0, r0:r1, head] = torch.softmax(s, dim=-1) @ vh
            del s
    return out


# ---------------------------------------------------------------------- arms

@dataclass
class Arm:
    """One kernel invocation. ``order`` is filled in per buffer for the reblocked arms."""

    name: str
    tau: float = REF_TAU
    topk_ratio: float = 0.0
    token_aug: int = REF_AUG
    sink_blocks: tuple = (0, 0)
    sink_q: tuple = (0, 0)
    tail: bool = True
    reblock: bool = False
    order_start: int = 0
    order_ref: str = ""
    order: torch.Tensor | None = None
    cached: bool = False
    notes: str = ""


def default_arms(n: int, frame_blocks: int, full: bool = False) -> list[Arm]:
    """The questions still open, each as one arm; ``full`` restores the H3 sweep's arm list.

    Only two arms are default, because two questions are open: what the shipped configuration scores on
    a given buffer, and what the kernel's int8 staging costs there — the latter varies from 0.26 % to
    3.2 % and no routing choice can go below it, so it is measured rather than assumed. Everything else
    on the older list answered its question on the H3 buffers and costs kernel time to re-ask.

    ``frame_blocks`` is how many 64-token blocks one latent frame spans, which the sink arms protect.
    """
    core = [
        Arm("tau_ref", notes=f"pre-budget configuration: tau {REF_TAU}, aug {REF_AUG}"),
        Arm("all_exact", sink_blocks=(0, n), notes="the staging floor: every block exact"),
    ]
    if not full:
        return core
    return core + [
        Arm("tau0.9", tau=0.9),
        Arm("tau1.8", tau=1.8),
        Arm("tau1.3_noaug", token_aug=0, notes="does the per-row augmentation pay?"),
        Arm("topk0.05", topk_ratio=0.05),
        Arm("topk0.10", topk_ratio=0.10),
        Arm("topk0.20", topk_ratio=0.20),
        Arm("topk0.10_noaug", topk_ratio=0.10, token_aug=0),
        Arm("prod_no_tail", token_aug=0, tail=False, notes="what the pooled branch contributes"),
        Arm("topk0.10_no_tail", topk_ratio=0.10, token_aug=0, tail=False),
        Arm("prod_sink1f", sink_blocks=(0, frame_blocks)),
        Arm("prod_sinkq1f", sink_q=(0, frame_blocks)),
        Arm("reblock_topk0.10", topk_ratio=0.10, token_aug=0, reblock=True,
            notes="order= is refused together with token_aug"),
        Arm("reblock_topk0.20", topk_ratio=0.20, token_aug=0, reblock=True),
        Arm("reblock_prod", reblock=True, token_aug=0),
        Arm("reblock_sink1f", topk_ratio=0.10, token_aug=0, reblock=True, tail=True,
            order_start=frame_blocks * BLOCK, sink_blocks=(0, frame_blocks),
            notes="first frame left in place, the rest regrouped"),
    ]


def parse_arm(spec: str, spans: dict | None = None) -> Arm:
    """``name:tau=1.3,topk_ratio=0.1,token_aug=0,sink_blocks=0:17,tail=0,reblock=1``."""
    name, _, rest = spec.partition(":")

    def resolve(value: str) -> int:
        """A number, or one of the packing's own positions.

        ``video`` is the row the picture starts at, ``vprefix`` the block count that covers
        everything before it (what ``sink_blocks`` wants), ``aprefix`` the block the audio
        starts in (what ``sink_q`` wants). Named because the alternative is arithmetic over a
        captured T that is clip rows plus conditioning rows, and a wrong one of those silently
        points a sink at the middle of the clip.
        """
        value = value.strip()
        if value not in ("video", "vprefix", "aprefix"):
            return int(value)
        if spans is None or spans.get(value) is None:
            raise SystemExit(f"--arm {spec!r}: {value!r} needs --video-start"
                             + ("" if value != "aprefix" else " and --audio-start"))
        return spans[value]

    kwargs: dict = {}
    for part in rest.split(","):
        if not part.strip():
            continue
        key, _, value = part.partition("=")
        key, value = key.strip(), value.strip()
        if key in ("sink_blocks", "sink_q"):
            kwargs[key] = tuple(resolve(x) for x in value.split(":"))
        elif key in ("tau", "topk_ratio"):
            kwargs[key] = float(value)
        elif key == "order_start":
            kwargs[key] = resolve(value)
        elif key in ("tail", "reblock", "cached"):
            kwargs[key] = value not in ("0", "false", "no")
        elif key == "token_aug":
            kwargs[key] = int(value)
        else:
            raise SystemExit(f"--arm {spec!r}: unknown key {key!r}")
    return Arm(name, **kwargs)


def run_arm(arm: Arm, q, k, v, scale):
    """The arm as production would ask for it: the public entry point, reordered by row index.

    ``key_order_from`` makes the backend plan the grouping itself, which is what a deployment pays.
    ``cached=True`` hands the HIP entry point an order planned here instead, which is both the
    cached-planner cost and the check that the grouping used for density and recall is the one the
    kernel used.
    """
    if q.shape[1] != k.shape[1]:
        # Observed, not hypothetical: on a rectangular call the kernel runs, validates nothing and
        # returns wrong results — an all-exact arm scored 16 % against dense on qwen-image-2.1's
        # image-segment buffers. Silence at that address is a bug to report upstream; until then
        # the refusal belongs here, so a sweep says "unsupported shape" rather than quoting junk.
        raise ValueError(f"sol arms need q and kv of one length (got {q.shape[1]} and "
                         f"{k.shape[1]}); the kernel answers rectangular calls with wrong "
                         "results, so this is a refusal, not a guess")
    if arm.cached:
        return sol_attn_hip(q, k, v, tau=arm.tau, scale=scale, topk_ratio=arm.topk_ratio,
                            sink_blocks=list(arm.sink_blocks), sink_q=list(arm.sink_q),
                            tail=arm.tail, order=arm.order)
    return sol_attn(q, k, v, tau=arm.tau, scale=scale, topk_ratio=arm.topk_ratio,
                    sink_blocks=list(arm.sink_blocks), sink_q=list(arm.sink_q),
                    tail=arm.tail, token_aug=arm.token_aug,
                    key_order_from=arm.order_start if arm.reblock else None)


def rel_err(x, ref, rows=None):
    if rows is not None:
        x, ref = x[0, rows], ref[0, rows]
    return float((x.float() - ref).square().sum().sqrt() / ref.square().sum().sqrt())


def engine_dense(q, k, v):
    """The deployed dense path itself, on these operands.

    Not ``F.scaled_dot_product_attention``: the engine's wrapper also settles the dtype, the layout
    and whether a fused INT8 kernel answers, and any of those moves both the error and the cost, so
    the speedup column is only worth reading against this. It reads ``[B, H, L, D]`` — the opposite
    of the sparse kernel — and clears the list it is handed, so it gets a fresh one. It takes no
    scale, which is faithful only while the capture's scale is the SDPA default.
    """
    b, t, h, d = q.shape
    out = engine_attention([q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)])
    return out.view(b, t, h, d).float()


@torch.no_grad()
def timed(fn, warmup=1, reps=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    marks = []
    for _ in range(reps):
        t0, t1 = torch.cuda.Event(True), torch.cuda.Event(True)
        t0.record()
        fn()
        t1.record()
        torch.cuda.synchronize()
        marks.append(t0.elapsed_time(t1))
    return statistics.median(marks)


# --------------------------------------------------------------------- sweep

@torch.no_grad()
def sweep_one(repo, rec, arms, rows, want_time, frame_blocks=0, stale=None, cache_dir=None,
            want_ref=True, split_start=0, want_sdpa=False, reps=3):
    raw, scale = load_record(repo, rec)
    q, k, v = (token_major(x.cuda(), rec["axes"]).contiguous() for x in raw)
    del raw
    b, t, h, d = q.shape
    # The kernel takes bf16/fp16 only, and a trunk may feed its attention helper wider than that
    # (ideogram reaches SDPA in fp32). The dense columns score exactly what was captured — that is
    # what production hands the wrapper — while the routing arms, their planning and the mask
    # replica run on one bf16 copy, which is the downcast a deployed router would have to make.
    qa, ka, va = ((x.to(torch.bfloat16).contiguous() for x in (q, k, v))
                  if q.dtype == torch.float32 else (q, k, v))
    starts = sorted({a.order_start for a in arms if a.reblock})
    orders, plan_error = {}, ""
    try:
        orders = {f"{s}:fresh": sol_key_order(qa, ka, s) for s in starts}
        if stale is not None:
            # A grouping planned on an earlier step's activations, applied here. If most of reblock's
            # win survives, the planner stops being a per-call cost: the sweep prices that without a
            # production change, which is all `key_order_from`'s replanning actually is.
            sq, sk = (token_major(x.cuda(), stale["axes"]).to(torch.bfloat16).contiguous()
                      for x in load_record(repo, stale)[0][:2])
            for s0 in starts:
                orders[f"{s0}:stale"] = sol_key_order(sq, sk, s0)
            del sq, sk
    except ValueError as exc:
        # Rectangular operands — q rows a subset of the kv rows, the image-segment shape of
        # qwen-image-2.1 — have no grouping to plan and no kernel that will run them. That is the
        # finding about this stream, not tooling friction: it can only be routed as the whole joint
        # sequence, which the engine's segmented call never forms. The reblock arms say so; the
        # others still reach their own verdict.
        orders, plan_error = {}, str(exc)
    for arm in arms:
        if arm.reblock:
            asked = "stale" if stale is not None and arm.order_ref == "stale" else "fresh"
            arm.order_ref = f"{arm.order_start}:{asked}"
    ref, masses = (reference_cached(repo, rec, q, k, v, scale, rows, orders, cache_dir)
                   if want_ref else (None, None))
    # the rows a first-frame sink protects, kept apart because a global error cannot see them: 17 of
    # 516 query blocks exact is 3 % of the norm, so a sink arm looks inert in the mean however
    # badly those rows needed it
    split_rows = (range(split_start, min(split_start + frame_blocks * BLOCK, t))
                  if frame_blocks else None)
    body_rows = range(split_rows.stop, t) if split_rows is not None else None

    print(f"\n{rec['name']}   step {rec['step']}  {rec.get('who', '')[:56]}")
    print(f"  T={t}  H={h}  D={d}  blocks={blocks_of(t)}  captured as {rec['axes']}")
    if qa is not q:
        print("  operands are fp32 as captured: kernel arms score bf16 copies, dense columns "
              "score the capture")
    print(f"  {'arm':<22} {'density':>8} {'recall':>8} {'err/dense32':>12} {'err/dense16':>12}"
          + f" {'ms':>8} {'x dense':>8}")

    def line(label, row):
        notes = []
        if "error" in row:
            notes.append(row["error"])
        if "order_agree" in row:
            notes.append(f"grouping agrees {row['order_agree'] * 100:.4f}%, "
                         f"order passed in: {row.get('ms_cached', float('nan')):.2f} ms")
        if "err_head_rows" in row:
            notes.append(f"first-frame rows {row['err_head_rows'] * 100:.2f}%, "
                         f"rest {row['err_body_rows'] * 100:.2f}%")
        tail = ("   " + "; ".join(notes)) if notes else ""
        print(f"  {label:<22} {row.get('density', float('nan')):>8.3f} "
              f"{row.get('recall', float('nan')):>8.4f} "
              f"{row.get('err_vs_fp32', float('nan')) * 100:>11.2f}% "
              f"{row.get('err_vs_dense16', float('nan')) * 100:>11.2f}% "
              f"{row.get('ms', float('nan')):>8.1f} "
              f"{(base / row['ms'] if want_time and base and 'ms' in row else float('nan')):>7.2f}x"
              + tail)

    base = timed(lambda: engine_dense(q, k, v), reps=reps) if want_time else 0.0
    edense = engine_dense(q, k, v)
    # bare fp16 SDPA beside it: where the two disagree, the engine's wrapper — its dtype policy, its
    # layout pass, a fused kernel it selects — is what a speedup or an error is really measured against
    sdp = dense_fp16(q, k, v, scale) if want_sdpa else None
    # the deployed dense path's own distance from fp32, so the two error columns can never be
    # read as if fp16 dense were exact
    head = {"arm": "engine_dense", "density": 1.0, "recall": 1.0,
            "err_vs_dense16": 0.0}
    if ref is not None:
        head["err_vs_fp32"] = rel_err(edense, ref)
    if want_time:
        head["ms"] = round(base, 2)
    line("engine_dense", head)
    sdp_row = None
    if want_sdpa:
        sdp_row = {"arm": "bare_sdpa16", "density": 1.0, "recall": 1.0,
                   "err_vs_dense16": rel_err(sdp, edense)}
        if ref is not None:
            sdp_row["err_vs_fp32"] = rel_err(sdp, ref)
        if want_time:
            sdp_row["ms"] = round(timed(lambda: dense_fp16(q, k, v, scale), reps=reps), 2)
        line("bare_sdpa16", sdp_row)

    results = []
    for arm in arms:
        row = {"arm": arm.name, "tau": arm.tau, "topk_ratio": arm.topk_ratio,
               "token_aug": arm.token_aug, "sink_blocks": list(arm.sink_blocks),
               "sink_q": list(arm.sink_q), "tail": arm.tail, "reblock": arm.reblock,
               "order_start": arm.order_start}
        try:
            if arm.reblock and arm.order_ref not in orders:
                raise ValueError(plan_error or "no grouping available")
            arm = replace(arm, order=orders[arm.order_ref] if arm.reblock else None,
                          cached=arm.reblock and arm.order_ref.endswith(":stale"))
            out = run_arm(arm, qa, ka, va, scale)
            if ref is not None:
                row["err_vs_fp32"] = rel_err(out, ref)
            row["err_vs_dense16"] = rel_err(out, edense)
            if split_rows is not None:
                row["err_head_rows"] = rel_err(out, edense, rows=split_rows)
                row["err_body_rows"] = rel_err(out, edense, rows=body_rows)
            exact = routing(qa, ka, tau=arm.tau, topk_ratio=arm.topk_ratio,
                            sink_blocks=arm.sink_blocks, sink_q=arm.sink_q, scale=scale,
                            order=arm.order)
            if masses is None:
                row["density"] = float(exact.float().mean())
            else:
                row["density"], row["recall"] = score_mask(
                    masses[arm.order_ref if arm.reblock else "plain"], exact)
            del exact
            if arm.reblock and not arm.order_ref.endswith(":stale"):
                # Does the grouping planned here match the one the public entry point derived?
                # If it does not, this arm's density and recall describe the wrong blocks, so the
                # check is not decoration: the two paths must agree to rounding.
                cached = sol_attn_hip(qa, ka, va, tau=arm.tau, scale=scale,
                                      topk_ratio=arm.topk_ratio,
                                      sink_blocks=list(arm.sink_blocks), sink_q=list(arm.sink_q),
                                      tail=arm.tail, order=arm.order)
                row["order_agree"] = rel_err(cached, out)
                if ref is not None:
                    row["cached_err_vs_fp32"] = rel_err(cached, ref)
                del cached
            del out
            if want_time:
                row["ms"] = round(timed(lambda a=arm: run_arm(a, qa, ka, va, scale), reps=reps), 2)
                if arm.reblock and not arm.cached:
                    row["ms_cached"] = round(timed(
                        lambda a=arm: run_arm(replace(a, cached=True), qa, ka, va, scale)), 2)
                if arm.reblock and arm.order_ref not in [r.get("planned") for r in results]:
                        row["planned"] = arm.order_ref
                        row["planner_ms"] = round(
                            timed(lambda s=arm.order_start: sol_key_order(qa, ka, s), reps=2), 2)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:150]
        results.append(row)
        line(arm.name, row)
    del q, k, v, qa, ka, va, ref, masses, edense, orders, sdp
    torch.cuda.empty_cache()
    return {"name": rec["name"], "step": rec["step"], "who": rec.get("who", ""),
            "t": t, "heads": h, "blocks": blocks_of(t),
            "arms": [head, *([sdp_row] if sdp_row is not None else []), *results]}


# ------------------------------------------------------------------ selfcheck

@torch.no_grad()
def selfcheck(t=1536, heads=4, dim=128, seed=0) -> int:
    """The port's mask against the eager reference, on CPU, with no kernel involved.

    ``tail=False`` leaves only the exact branch, so reference and port are computing a softmax over
    the same kept set and must agree. A disagreement is a wrong model of the routing, which is what
    every density and recall number in the sweep rests on.
    """
    from comfy_kitchen.backends.eager.sol_attn import sol_attn as eager
    torch.manual_seed(seed)
    q, k, v = (torch.randn(1, t, heads, dim) for _ in range(3))
    n = blocks_of(t)
    print(f"selfcheck: eager reference vs the fp32 routing port, T={t} H={heads} D={dim}")
    worst = 0.0
    for arm in [Arm("tau0.5", tau=0.5, token_aug=0, tail=False),
                Arm("tau1.3", tau=REF_TAU, token_aug=0, tail=False),
                Arm("tau2.5", tau=2.5, token_aug=0, tail=False),
                Arm("topk0.10", topk_ratio=0.10, token_aug=0, tail=False),
                Arm("topk0.30", topk_ratio=0.30, token_aug=0, tail=False),
                Arm("topk0.10_sink", topk_ratio=0.10, token_aug=0, tail=False,
                    sink_blocks=(0, n // 4)),
                Arm("tau1.3_sinkq", tau=REF_TAU, token_aug=0, tail=False, sink_q=(0, n // 8)),
                Arm("tau1.3_both", tau=REF_TAU, token_aug=0, tail=False, sink_blocks=(0, 2),
                    sink_q=(n // 2, n // 2 + 3))]:
        want = eager(q, k, v, tau=arm.tau, topk_ratio=arm.topk_ratio, tail=False,
                     sink_blocks=list(arm.sink_blocks), sink_q=list(arm.sink_q))
        exact = routing(q, k, tau=arm.tau, topk_ratio=arm.topk_ratio,
                        sink_blocks=arm.sink_blocks, sink_q=arm.sink_q)
        err = rel_err(restricted_output(q, k, v, exact, None), want)
        worst = max(worst, err)
        print(f"  {arm.name:<16} rel err vs reference {err * 100:9.5f}%   "
              f"kept blocks {float(exact.float().mean()) * 100:5.1f}%")
    good = worst < 1e-3
    print(f"selfcheck: worst {worst * 100:.5f}% — "
          + ("the port reproduces the reference's routing, so density and recall mean what they say"
             if good else "MISMATCH: do not trust the density or recall columns"))
    return 0 if good else 1


# ---------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="", help="the directory attn_capture wrote")
    ap.add_argument("--mode", default="dense", help="which pass of it to score")
    ap.add_argument("--only", default="", help="substring filter on buffer names")
    ap.add_argument("--arm", action="append", default=[], help="add an arm, NAME:key=value,...")
    ap.add_argument("--no-default-arms", action="store_true")
    ap.add_argument("--full-arms", action="store_true",
                    help="the H3 sweep's whole arm list as well: tau sweeps, the no-augmentation and "
                         "no-tail variants and the sink pairs. Their questions are answered in the "
                         "doc, so they are no longer default — re-asking costs a kernel call each")
    ap.add_argument("--frame-blocks", type=int, default=0,
                    help="64-token blocks per latent frame, which the sink arms protect; 0 derives "
                         "it as blocks / latent-frames. Approximate by construction: the captured "
                         "T also holds the prompt and any audio rows, so this places the arm near "
                         "a first frame rather than exactly on one")
    ap.add_argument("--latent-frames", type=int, default=31,
                    help="latent frames in the clip, used only to place the sink arms")
    ap.add_argument("--rows", type=int, default=1024, help="query rows per chunk in the reference")
    ap.add_argument("--time", action="store_true",
                    help="median of --reps kernel calls per arm (3 by default)")
    ap.add_argument("--reps", type=int, default=3,
                    help="timed calls per arm, after one warm-up. 1 is enough to compare arms that "
                         "differ by more than a few percent and halves the timing cost")
    ap.add_argument("--sdpa-control", action="store_true",
                    help="also time F.scaled_dot_product_attention on the captured operands. Off by "
                         "default: it costs ten seconds a call, and it has already answered the only "
                         "question it was added for -- the deployed dense path is ten times "
                         "faster than it")
    ap.add_argument("--ref-cache", default="",
                    help="where to keep the fp32 reference and block masses (default: <repo>/refcache). "
                         "About 1 GiB per buffer at this length; a run after the first skips the "
                         "expensive pass entirely")
    ap.add_argument("--no-ref-cache", action="store_true",
                    help="recompute the fp32 reference every run, writing nothing")
    ap.add_argument("--stale-order-from", default="",
                    help="also run every reblock arm under a grouping planned on another buffer "
                         "(name substring, same T and heads) — what a run that reuses an order "
                         "across steps would do, and the only way to price the planner away")
    ap.add_argument("--video-start", type=int, default=-1,
                    help="the row the picture starts at, from the packing: [text | conditions | "
                         "references | audio | video]. Arms can then say order_start=video and "
                         "sink_blocks=0:vprefix instead of a hand-computed number")
    ap.add_argument("--audio-start", type=int, default=-1,
                    help="the row the audio stream starts at, for sink_q=aprefix:vprefix")
    ap.add_argument("--timing-only", action="store_true",
                    help="skip the fp32 reference pass: density, error against the deployed dense "
                         "path, and the timings. What a cost question needs, at a fraction of the time")
    ap.add_argument("--no-split-errors", action="store_true",
                    help="score every row together, hiding what the sink arms do to the rows they "
                         "protect; the split is against the engine's own dense output")
    ap.add_argument("--json", default="", help="write the per-buffer detail here")
    ap.add_argument("--selfcheck", action="store_true", help="validate the routing port and exit")
    a = ap.parse_args()

    if a.selfcheck:
        return selfcheck()

    repo = Path(a.repo).expanduser()
    cache_dir = (None if (a.no_ref_cache or a.timing_only)
                 else Path(a.ref_cache).expanduser() if a.ref_cache else repo / "refcache")
    manifest = json.loads((repo / f"manifest-{a.mode}.json").read_text())
    records = [r for r in manifest["records"]
               if r["kind"] == "attention" and (not a.only or a.only in r["name"])]
    if not records:
        raise SystemExit(f"no attention buffers in {repo}/manifest-{a.mode}.json")
    print(f"sol_sweep: {len(records)} buffers from {repo} (mode {a.mode})")
    print(f"  fp32 reference: {'skipped (--timing-only)' if a.timing_only else
                              'recomputed every buffer, nothing written' if cache_dir is None else
                              f'cached under {cache_dir} (~1 GiB per buffer); a second run skips it'}")

    spans = None
    if a.video_start >= 0:
        # Rounds UP, deliberately: order_start must be a multiple of 64, and rounding down would
        # regroup the block straddling the prefix and let conditioning rows be pooled into a
        # video block -- the one thing sinks are there to prevent. The cost is a few video rows
        # kept in place, which is the harmless direction.
        spans = {"video": -(-a.video_start // BLOCK) * BLOCK,
                 "vprefix": -(-a.video_start // BLOCK),
                 "aprefix": (a.audio_start // BLOCK) if a.audio_start >= 0 else None}
        print(f"  packing: prefix of {a.video_start} rows, so a grouping starts at row "
              f"{spans['video']} ({spans['vprefix']} blocks kept in place, exact)"
              + ("  (--audio-start not given, so sink_q has no symbol)"
                 if spans["aprefix"] is None else f", audio query rows dense from block {spans['aprefix']}"))
        if any(a.video_start >= token_count(json.loads(r["shape"]), r["axes"]) / 2
               for r in records[:1]):
            raise SystemExit(
                f"--video-start {a.video_start}: the packing puts the picture LAST, so this is the "
                f"row the video begins at (T minus its rows), not its row count. A "
                f"{records[0]['shape']} buffer has its first video row near "
                f"{token_count(json.loads(records[0]['shape']), records[0]['axes']) - a.video_start}"
                f" if {a.video_start} was meant as the picture's length")
        if a.audio_start >= 0 and a.audio_start > a.video_start:
            raise SystemExit(f"--audio-start {a.audio_start} is after --video-start "
                             f"{a.video_start}: the order is [text | conditions | refs | audio | video]")

    summary, detail = {}, []
    for rec in records:
        t = token_count(json.loads(rec["shape"]), rec["axes"])
        frame_blocks = a.frame_blocks or max(1, round(blocks_of(t) / a.latent_frames))
        arms = ([] if a.no_default_arms else default_arms(blocks_of(t), frame_blocks, a.full_arms))
        arms += [parse_arm(s, spans) for s in a.arm]
        if a.stale_order_from:
            arms += [replace(arm, name=arm.name + "~stale", order_ref="stale")
                     for arm in arms if arm.reblock]
        # looked up in every recorded buffer, not the ones --only kept: the point of a stale
        # grouping is that it comes from somewhere else
        stale = next((r for r in manifest["records"] if a.stale_order_from in r["name"]),
                     None) if a.stale_order_from else None
        if a.stale_order_from and stale is None:
            raise SystemExit(f"--stale-order-from {a.stale_order_from!r}: no such buffer")
        if stale is not None and json.loads(stale["shape"]) != json.loads(rec["shape"]):
            raise SystemExit(f"--stale-order-from: {stale['name']} is {stale['shape']}, "
                             f"not this buffer's {rec['shape']}")
        out = sweep_one(repo, rec, arms, a.rows, a.time,
                        0 if a.no_split_errors else frame_blocks, stale=stale,
                        cache_dir=cache_dir, want_ref=not a.timing_only,
                        split_start=max(0, a.video_start), want_sdpa=a.sdpa_control,
                        reps=a.reps)
        out["frame_blocks"] = frame_blocks if not a.no_split_errors else 0
        detail.append(out)
        for row in out["arms"]:
            summary.setdefault(row["arm"], []).append(row)

    print(f"\n=== mean over {len(records)} buffers ===")
    print(f"{'arm':<22} {'density':>8} {'recall':>8} {'err/dense32':>12} {'err/dense16':>12}"
          f" {'ms':>8} {'x dense':>8}")
    dense_ms = None
    for name, rows in summary.items():
        # a row counts if it scored anything at all: --timing-only leaves the fp32 column out, and
        # an arm the kernel refused leaves only an error string
        ok = [r for r in rows if any(k in r for k in ("err_vs_fp32", "err_vs_dense16", "ms"))]
        if not ok:
            print(f"{name:<22} refused: {rows[0].get('error', '')[:120]}")
            continue

        def mean(key):
            values = [r[key] for r in ok if key in r]
            return sum(values) / len(values) if values else float("nan")

        if name == "engine_dense":
            dense_ms = mean("ms")
        speed = dense_ms / mean("ms") if dense_ms == dense_ms and mean("ms") else float("nan")
        print(f"{name:<22} {mean('density'):>8.3f} {mean('recall'):>8.4f} "
              f"{mean('err_vs_fp32') * 100:>11.2f}% {mean('err_vs_dense16') * 100:>11.2f}% "
              f"{mean('ms'):>8.1f} {speed:>7.2f}x")
    agree = [(r["arm"], r["order_agree"]) for _, rows in summary.items() for r in rows
             if "order_agree" in r]
    if agree:
        worst = max(agree, key=lambda x: x[1])
        print(f"grouping check: planned order == the kernel's, worst arm {worst[0]} at "
              f"{worst[1] * 100:.4f}%"
              + ("  (so the reblocked density and recall are the kernel's)"
                 if worst[1] < 2e-3 else "  MISMATCH: reblocked density and recall are not"))
        cached = {}
        for _, rows in summary.items():
            for r in rows:
                if "ms_cached" in r and "ms" in r:
                    cached.setdefault(r["arm"], []).append((r["ms"], r["ms_cached"]))
        if cached:
            print("reblock timing, planned per call -> order passed in (a run plans once per "
                  "layer per step otherwise):")
            for name, pairs in cached.items():
                ms = sum(x for x, _ in pairs) / len(pairs)
                mc = sum(y for _, y in pairs) / len(pairs)
                print(f"  {name:<22} {ms:7.2f} -> {mc:6.2f} ms   ({ms / mc:.1f}x)")
    if a.json:
        Path(a.json).write_text(json.dumps({"repo": str(repo), "mode": a.mode,
                                            "buffers": detail}, indent=1))
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

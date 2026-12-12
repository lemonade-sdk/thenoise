#!/usr/bin/env python
"""Where routing starts paying: the deployed dense path against the budget arms, over a
token ladder, per (heads, head width).

``MIN_TOKENS`` was inherited from the upstream sol_attn surface and never measured on
this hardware. The crossover is a family, not a number: indexed by **arm** — a budget
pins the kept mass, so a sparser arm crosses earlier and an all-exact run never crosses
at all — and by **device**, because both curves' coefficients (the kernel's int8 staging
against whatever dense kernel the engine actually deploys, plus the launch and planner
intercepts) belong to the hardware.

The operands are synthetic, which is legitimate for these arms: what a budget keeps is a
count, not a content decision, so the kernel walks the same shapes here as on real
activations. Threshold arms are the exception — their cost follows the content — and are
not probed; a captured repository prices those in ``sol_sweep``.

No sinks are passed, and a sink only adds exact work, so every crossing here is the
earliest an arm could pay: production arms, which pass sinks, cross at or after these.
The grouped arm is timed twice — replanned per call, which is what ships, and with the
grouping supplied, which is the ceiling a cached grouping would buy.

    MIOPEN_FIND_MODE=FAST TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
        .venv/bin/python bench-scripts/sparse/floor_probe.py --reps 5

Run it on the target box. A ratio read off a dev machine is a plumbing check, not a
number to quote.
"""
from __future__ import annotations

import argparse
import math

import torch

from comfy_kitchen import sol_attn_is_available
from sol_sweep import Arm, engine_dense, run_arm, sol_key_order, timed

#: Rides along at the shipped value: beside a budget it keeps at most a few extra exact
#: blocks, which is what production asks for anyway.
TAU = 1.3

DEFAULT_PAIRS = "56x128,40x128,32x128,30x128,18x256"
DEFAULT_LADDER = "1024,2048,3072,4096,6144,8192,12288,16384"


def probe(dev, heads, width, ladder, reps, warmup):
    """``{T: {"dense": ms, arm_name: ms}}`` for one (heads, width) across the ladder."""
    bare = [Arm(f"topk{b:.2f}", tau=TAU, topk_ratio=b, token_aug=0)
            for b in (0.05, 0.10, 0.20)]
    grouped = Arm("grouped", tau=TAU, topk_ratio=0.10, token_aug=0, reblock=True)
    reused = Arm("g+reuse", tau=TAU, topk_ratio=0.10, token_aug=0, reblock=True, cached=True)
    arms = bare + [grouped, reused]
    out = {}
    for t in ladder:
        q, k, v = (torch.randn(1, t, heads, width, device=dev, dtype=torch.bfloat16)
                   for _ in range(3))
        scale = width ** -0.5
        reused.order = sol_key_order(q, k, 0)
        row = {"dense": timed(lambda: engine_dense(q, k, v), warmup, reps)}
        for arm in arms:
            row[arm.name] = timed(lambda arm=arm: run_arm(arm, q, k, v, scale), warmup, reps)
        out[t] = row
        del q, k, v, reused.order
        torch.cuda.empty_cache()
    return out, [a.name for a in arms]


def crossing(ts, dense, arm_ms):
    """Where the arm's ms first goes under dense's, interpolated between the ladder rungs."""
    gaps = [d - m for d, m in zip(dense, arm_ms)]
    for i, g in enumerate(gaps):
        if g > 0:
            if i == 0:
                return "< bottom"
            g0 = gaps[i - 1]
            frac = g0 / (g0 - g)
            t = math.exp(math.log(ts[i - 1]) + frac * (math.log(ts[i]) - math.log(ts[i - 1])))
            return f"~{round(t / 64) * 64:,}"
    return "> top"


def main(a):
    dev = torch.device("cuda")
    ladder = sorted({int(t) for t in a.tokens.split(",") if t.strip()})
    bad = [t for t in ladder if t % 64]
    if bad:
        raise SystemExit(f"token counts must be whole blocks of 64: {bad}")
    print(f"device {dev}; the dense column is the engine's own deployed path at each "
          f"shape (dtype {a.dtype}); synthetic operands, no sinks")
    for pair in a.pairs.split(","):
        heads, _, width = pair.partition("x")
        heads, width = int(heads), int(width)
        if not sol_attn_is_available(dev, width):
            print(f"\n# {heads} x {width}: no sol kernel at this width — skipped")
            continue
        steps, names = probe(dev, heads, width, ladder, a.reps, a.warmup)
        ts = list(steps)
        print(f"\n# {heads} heads x {width}   (ms per attention call, median of {a.reps})")
        print(f"{'tokens':>8}" + "".join(f"{n:>11}" for n in ["dense"] + names))
        for t in ts:
            row = steps[t]
            print(f"{t:>8}" + "".join(f"{row[n]:>11.1f}" for n in ["dense"] + names))
        dense = [steps[t]["dense"] for t in ts]
        print(f"{'crosses':>8}" + " " * 11
              + "".join(f"{crossing(ts, dense, [steps[t][n] for t in ts]):>11}"
                        for n in names))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=DEFAULT_PAIRS,
                    help="heads x width pairs, comma separated (default: the shipping "
                         "trunks' — h3 56x128, wan14b 40x128, qwen-image-2.1 32x128, "
                         "ming 30x128, ideogram-4.6 18x256)")
    ap.add_argument("--tokens", default=DEFAULT_LADDER, help="token ladder, whole blocks of 64")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--dtype", default="bfloat16", help="label only: what the dense "
                    "engine settles for this trunk is the wrapper's own answer")
    main(ap.parse_args())

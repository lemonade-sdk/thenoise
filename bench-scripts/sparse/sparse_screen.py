#!/usr/bin/env python
"""Price sparse attention per model and stream, at the workload each one actually runs.

Three things decide whether Sol-Attn or Spark-Attn is worth wiring into a stream, and only one of
them is a kernel:

  1. **Width.** The backend builds Sol-Attn for particular head widths; a stream outside that set is
     not slow, it is refused. Read live from ``SOL_ATTN_HEAD_DIMS`` rather than restated here.
  2. **Share.** Sparsifying attention can only remove the time attention is already taking. That
     share is measured, not modelled: ``block_bench`` snapshots carry a token ladder per block, and
     ``split_ladder`` turns a ladder into a rate for the token-linear term and a rate for the
     quadratic one. Evaluated at the stream's own token count, those two rates are the share.
  3. **Shape.** One unmasked stream, no grouped-query mismatch, long enough that a 64-token block is
     a fine-grained enough unit to route on.

The ceiling column is what a 2.5x faster attention does to the *DiT*, at that share:
``1 / ((1 - s) + s / 2.5)``. 2.5 is Spark-Attn's reported H3 figure — a good kernel, not a miracle.
It is a DiT ceiling and not a whole-run one: the codec and the text encoder are outside it, so the
saving a user sees is smaller again.

    .venv/bin/python bench-scripts/sparse/sparse_screen.py  # or: sparse_screen.py <snapshot.json>
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

# split_ladder and the snapshots live at the bench-scripts top level, beside block_bench.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from comfy_kitchen import sol_attn_is_available
from split_ladder import WIDTH
from thenoise.utils.sol_attention import MIN_TOKENS

#: Spark-Attn's reported MiniMax-H3 DiT speedup, used as the attention speedup in the ceiling.
SIGMA = 2.5

#: One row per attention *stream*, with where each number comes from.
#:
#:  - ``block`` is the ``(model, block)`` key whose measured rates price the stream; where a stream
#:    has no fixture of its own the nearest relative's rates are used and ``proxy`` says so.
#:  - ``tokens`` is the count the stream attends at the resolution the row names. Video rows are
#:    the model's own default request, from the defaults in ``thenoise/models/*.py`` over the
#:    codec's folding and the DiT's patch (H3 video at 32 px per token and 4x in time, Wan 5b at
#:    32 and 4x, Wan 14b at 16 and 4x, LTX at 32 and 8x). The image models are screened across
#:    the resolutions they are actually asked for, not the 1024² default: H3-Image 4-20 MP and
#:    Ideogram 4.6 2-16 MP at 32 px per token, Qwen-Image 2.1 2-4 MP and Ming-Image at 2 MP at
#:    16 px; the rest at 1024² and 16 px.
#:  - ``single`` is whether the stream is one unmasked self-attention over everything it attends.
STREAMS = [
    dict(name="h3_video trunk", block=("h3_image", "block"), heads=56, head_dim=128,
         tokens=32_256, single=True, content="video",
         proxy="h3_image's rates: same trunk family, no fixture of its own",
         note="packed one-stream trunk (no cross-attention anywhere); audio and keyframe rows are "
              "in the same sequence and want sinks"),
    dict(name="h3_video trunk @720p", block=("h3_image", "block"), heads=56, head_dim=128,
         tokens=86_016, single=True, content="video", proxy="h3_image's rates",
         note="1280x720x124f: the regime the trunk was trained for"),
    dict(name="h3_image trunk @4MP", block=("h3_image", "block"), heads=56, head_dim=128,
         tokens=3_906, single=True, proxy=None,
         note="useful range 4-20 MP; 2048x2048 is 4.2 MP, 4 096 tokens at 32 px per token. "
              "A still: budget routing only, never tau"),
    dict(name="h3_image trunk @20MP", block=("h3_image", "block"), heads=56, head_dim=128,
         tokens=19_531, single=True, proxy=None,
         note="past the floor by token count alone; the h3_image refusal was measured on a "
              "threshold arm, so a budget arm here is unmeasured, not refused"),
    dict(name="wan22 ti2v_5b self", block=("wan22", "block_5b"), heads=30, head_dim=128,
         tokens=7_920, single=True, content="video", proxy=None,
         note="self-attention only; its cross-attention carries the prompt and is a separate stream"),
    dict(name="wan22 14b self", block=("wan22", "block"), heads=40, head_dim=128,
         tokens=14_040, single=True, content="video", proxy=None, note="t2v/i2v 14b, 832x480x33f"),
    dict(name="ltx video stream", block=("ltx", "av"), heads=32, head_dim=128,
         tokens=1_920, single=True, content="video", proxy=None,
         note="768x512x33f; the block holds three attentions, so the measured split is a blend"),
    dict(name="ltx video stream @5s", block=("ltx", "av"), heads=32, head_dim=128,
         tokens=12_288, single=True, content="video", proxy=None,
         note="16 latent frames at 16x24 spatial"),
    dict(name="ltx audio stream", block=("ltx", "av"), heads=32, head_dim=64,
         tokens=34, single=True, content="video", proxy=None,
         note="25 latent tokens a second: too short to route"),
    dict(name="flux3 joint", block=("flux3", "joint"), heads=24, head_dim=128,
         tokens=4_608, single=True, proxy=None, note="joint image+text at 1024²"),
    dict(name="flux2_klein9b single", block=("flux2_klein9b", "single"), heads=24, head_dim=128,
         tokens=4_096, single=True, proxy=None),
    dict(name="flux2_klein9b double", block=("flux2_klein9b", "double"), heads=48, head_dim=64,
         tokens=4_096, single=False, proxy=None,
         note="64-wide: newly routable at 0.2.43, but a double-stream block splits its sequence"),
    dict(name="fibo2 block", block=("fibo2", "block"), heads=28, head_dim=128,
         tokens=4_096, single=True, proxy=None),
    dict(name="qwen_image21 @2MP", block=("qwen_image21", "block"), heads=32, head_dim=128,
         tokens=7_812, single=True, proxy=None,
         note="useful range 2-4 MP; 8x VAE, 2x patch, so 16 px per token"),
    dict(name="qwen_image21 @4MP", block=("qwen_image21", "block"), heads=32, head_dim=128,
         tokens=15_625, single=True, proxy=None, note="a still: budget routing only, never tau"),
    dict(name="ideogram46 @2MP", block=("zimage", "layer"), heads=18, head_dim=256,
         tokens=1_953, single=True, proxy="zimage's rates: the same Lumina core",
         note="useful range 2-16 MP; 16x packed latent and a 2x patch: 32 px per token. The "
              "256-wide head is in the built set, but no crossover was ever read at that width"),
    dict(name="ideogram46 @16MP", block=("zimage", "layer"), heads=18, head_dim=256,
         tokens=15_625, single=True, proxy="zimage's rates",
         note="block_bench has an ideogram46/joint fixture — regenerate the snapshot to price "
              "this row with its own rates"),
    dict(name="ming_image @2MP", block=("zimage", "layer"), heads=30, head_dim=128,
         tokens=7_812, single=True, proxy="zimage's rates: Ming's S3-DiT is the Lumina core",
         note="the request is 2 MP; 8x Wan-family VAE, 2x patch. Zero-masked padding joins the "
              "sequence, and the sparse kernel reads no mask"),
    dict(name="qwen_image block", block=("qwen_image", "block"), heads=24, head_dim=128,
         tokens=4_096, single=True, proxy=None),
    dict(name="krea2 block", block=("krea2", "block"), heads=36, head_dim=128,
         tokens=4_096, single=True, proxy=None),
    dict(name="moss_image joint", block=("moss_image", "joint"), heads=24, head_dim=128,
         tokens=4_096, single=True, proxy=None),
    dict(name="zimage layer", block=("zimage", "layer"), heads=30, head_dim=128,
         tokens=4_096, single=True, proxy=None),
    dict(name="anima block", block=("anima", "block"), heads=16, head_dim=128,
         tokens=4_096, single=True, proxy=None,
         note="conditioning arrives through cross-attention in a separate block"),
    dict(name="hunyuan3d21 block", block=("hunyuan3d21", "block"), heads=16, head_dim=80,
         tokens=3_072, single=True, proxy=None, note="octree tokens; head width is not in the set"),
]


def rates(path):
    """``(model, block, scenario, weights) -> (ms per TFLOP linear, ms per TFLOP attention, L0)``."""
    with open(path) as fh:
        snap = json.load(fh)
    ladder = snap["protocol"]["tokens"]
    by = collections.defaultdict(dict)
    for case in snap["cases"]:
        if case["status"] == "ok":
            by[(case["model"], case["block"], case["scenario"], case["weights"])][case["image_tokens"]] = case
    out = {}
    for key, rung in by.items():
        width = WIDTH.get(key[:2])
        if width is None or not all(t in rung for t in ladder):
            continue
        seq = [rung[t]["seq"] for t in ladder]
        ms = [rung[t]["ms"] for t in ladder]
        tf = [rung[t]["tflop"] for t in ladder]
        sq = [4 * width * s * s / 1e12 for s in seq]
        lin = [t - q for t, q in zip(tf, sq)]
        det = lin[0] * sq[-1] - lin[-1] * sq[0]
        if abs(det) < 1e-9 or lin[0] <= 0 or lin[-1] <= 0:
            continue
        ms_lin = (ms[0] * sq[-1] - ms[-1] * sq[0]) / det
        ms_sq = (lin[0] * ms[-1] - lin[-1] * ms[0]) / det
        if ms_lin <= 0 or ms_sq <= 0:
            continue
        out[key] = (ms_lin, ms_sq, lin[0], seq[0])
    return out, snap["env"]["gpu"]


def share(rates, block, tokens, width):
    """Time share of the quadratic term at ``tokens``, over every measured scenario of a block.

    The linear term is token-linear, so it scales by ``tokens / L0``; the quadratic one is
    recomputed outright. Returns the best (lowest) and worst (highest) share across scenarios,
    because a KV-cache scenario and a plain one are different streams of work, not noise.
    """
    found = []
    for (model, blk, scenario, weights), (ms_lin, ms_sq, lin0, l0) in rates.items():
        if (model, blk) != block:
            continue
        lin = lin0 * (tokens / l0)
        sq = 4 * width * tokens * tokens / 1e12
        t_lin, t_sq = lin * ms_lin, sq * ms_sq
        found.append((t_sq / (t_lin + t_sq), scenario, weights))
    if not found:
        return None
    found.sort()
    return found


def built_widths(needed):
    """Which of the head widths the catalog actually uses have a kernel here.

    Asked per width of the device in front of it rather than from a list, because the set is the
    backend's answer and differs by build: a source-built wheel has been seen to report no widths at
    all, which would read as "nothing is routable".
    """
    try:
        import torch
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            return {w: sol_attn_is_available(dev, w) for w in needed}, str(dev)
    except Exception:
        pass
    try:
        from comfy_kitchen.backends.hip import SOL_ATTN_HEAD_DIMS
        return {w: w in set(SOL_ATTN_HEAD_DIMS) for w in needed}, "hip build, no device"
    except Exception:
        return {}, "unknown"


def main(paths):
    rates_by_gpu = [(p, *rates(p)) for p in paths]
    have, where = built_widths(sorted({s["head_dim"] for s in STREAMS}))
    print("head widths the catalog needs, kernel here: "
          + ", ".join(f"{w} {'yes' if ok else 'no'}" for w, ok in have.items()) + f"  ({where})")
    for path, r, gpu in rates_by_gpu:
        print(f"\n# {gpu}  {path}")
        print(f"# dense-vs-sparse gate, the end-to-end crossing (the kernel-only one sits at "
              f"~7-8 k, floor_probe.py): {MIN_TOKENS:,} tokens\n")
        print(f"{'stream':<24}{'width':>6}{'tokens':>8}{'head':>6}{'attn share':>12}"
              f"{'ceiling':>9}  verdict")
        rows = []
        for s in STREAMS:
            width = s["heads"] * s["head_dim"]
            got = share(r, s["block"], s["tokens"], width)
            est = share(r, ("h3_image", "block"), s["tokens"], width) if got is None else got
            best = est[0][0] if est else None
            worst = est[-1][0] if est else None
            ceil = 1 / ((1 - best) + best / SIGMA) if best else None
            if have and not have.get(s["head_dim"], True):
                verdict = f"refused: {s['head_dim']}-wide head"
            elif s["tokens"] < MIN_TOKENS:
                verdict = (f"below the measured floor of {MIN_TOKENS:,} — and a still would need a "
                           "budget, not a threshold" if s.get("content") != "video"
                           else f"below the measured floor of {MIN_TOKENS:,}")
            elif not s["single"]:
                verdict = "split sequence: route only after a layout answer"
            elif best is not None and best < 0.08:
                verdict = "share too small to matter"
            else:
                verdict = ("candidate" if s.get("content") == "video" else
                           "candidate for a budget arm — a still defeats a threshold")
            rows.append((worst if worst is not None else -1, s, best, worst, ceil, verdict))
        for _k, s, best, worst, ceil, verdict in sorted(rows, reverse=True):
            span = "-" if best is None else (f"{best:.0%}" if abs(worst - best) < 0.01
                                             else f"{best:.0%}-{worst:.0%}")
            print(f"{s['name']:<24}{s['heads'] * s['head_dim']:>6}{s['tokens']:>8}"
                  f"{s['head_dim']:>6}{span:>12}"
                  f"{'-' if ceil is None else f'{ceil:.2f}x':>9}  {verdict}")
            if s.get("note"):
                print(f"{'':24}{s['note']}")
            if s.get("proxy"):
                print(f"{'':24}(priced with {s['proxy']})")


if __name__ == "__main__":
    main(sys.argv[1:] or
         [str(Path(__file__).resolve().parents[1] / "snapshots" / "gfx1151-baseline-linux.json")])

#!/usr/bin/env python
"""Split a block's token ladder into a linear term and a quadratic one.

A block's work at ``L`` tokens is a term that grows with ``L`` (the projections and the
elementwise chain) and one that grows with ``L^2`` (attention). Two rungs fix both rates
and the third becomes a prediction: where the prediction misses, the two-term model is
not that block's story.

Reads block_bench snapshots, which carry ``seq``, ``ms`` and ``tflop`` per case. The
quadratic share is ``4 * (heads * head_dim) * Lq * Lk`` for one self-attention over the
whole sequence, which is ``block_bench.attn_flops`` with that geometry, so a block whose
sequence is not one square attention (a KV cache, a cross-attention, two streams) gets a
rate that is only an upper bound on its attention term.

The row that matters is ``attn``: the FLOPs per second the attention term is being paid
at, on that machine. Blocks of one head width that land far below their neighbours are
not doing more work, they are doing it through a slower kernel.
"""
import collections
import json
import sys

#: Total attention width (``heads * head_dim``) per block, as block_bench's fixtures
#: declare them. A block missing here is skipped rather than guessed at.
WIDTH = {
    ("ideogram46", "joint"): 18 * 256,
    ("qwen_image21", "block"): 32 * 128,
    ("qwen_image", "block"): 24 * 128,
    ("moss_image", "joint"): 24 * 128,
    ("flux3", "joint"): 24 * 128,
    ("flux3", "early_image"): 24 * 128,
    ("zimage", "layer"): 30 * 128,
    ("zimage", "noise_refiner"): 30 * 128,
    ("fibo2", "block"): 28 * 128,
    ("fibo2", "noise_refiner"): 28 * 128,
    ("fibo2", "injection"): 28 * 128,
    ("krea2", "block"): 36 * 128,
    ("anima", "block"): 16 * 128,
    ("hunyuan3d21", "block"): 16 * 80,
    ("flux2_klein9b", "single"): 24 * 128,
    ("flux2_klein9b", "double"): 48 * 64,
    ("flux2_klein4b", "single"): 24 * 64,
    ("flux2_klein4b", "double"): 48 * 64,
    ("h3_image", "block"): 56 * 128,
    ("wan22", "block"): 40 * 128,
    ("wan22", "block_i2v"): 40 * 128,
    ("wan22", "block_5b"): 30 * 128,
}


def main(paths):
    for path in paths:
        with open(path) as fh:
            snap = json.load(fh)
        ladder = snap["protocol"]["tokens"]
        print(f"\n{snap['env']['gpu']} ({snap['env']['arch']})  {path}")
        print(f"{'block/scenario/weights':38s} {'width':>6s} {'linear':>7s} "
              f"{'attn':>7s} {'attn%':>6s} {'pred':>7s}")
        by = collections.defaultdict(dict)
        for case in snap["cases"]:
            if case["status"] == "ok":
                by[(case["model"], case["block"], case["scenario"],
                    case["weights"])][case["image_tokens"]] = case
        rows = []
        for key, rung in by.items():
            width = WIDTH.get((key[0], key[1]))
            if width is None or not all(t in rung for t in ladder):
                continue
            seq = [rung[t]["seq"] for t in ladder]
            ms = [rung[t]["ms"] for t in ladder]
            tf = [rung[t]["tflop"] for t in ladder]   # the snapshot stores TFLOP
            sq = [4 * width * s * s / 1e12 for s in seq]
            lin = [t - q for t, q in zip(tf, sq)]
            det = lin[0] * sq[-1] - lin[-1] * sq[0]
            if abs(det) < 1e-9 or lin[0] <= 0 or lin[-1] <= 0:
                continue
            ms_lin = (ms[0] * sq[-1] - ms[-1] * sq[0]) / det      # ms per TFLOP
            ms_sq = (lin[0] * ms[-1] - lin[-1] * ms[0]) / det
            if ms_lin <= 0 or ms_sq <= 0:
                continue
            mid = len(ladder) // 2
            pred = lin[mid] * ms_lin + sq[mid] * ms_sq
            rows.append((1e3 / ms_sq, key, width, 1e3 / ms_lin,
                         100 * sq[mid] / tf[mid],
                         100 * (pred - ms[mid]) / ms[mid]))
        rows.sort()
        for attn, key, width, lin, share, err in rows:
            print(f"{chr(47).join(key):38s} {width:6d} {lin:7.1f} {attn:7.2f} "
                  f"{share:5.1f}% {err:+6.1f}%")


if __name__ == "__main__":
    main(sys.argv[1:])

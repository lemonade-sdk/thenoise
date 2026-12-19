"""The parts of sparse attention, timed apart at a trunk's real shape.

A routed attention call is two costs the dense path does not pay: the kernel's
own block selection, and Spark's eager regrouping -- an fp32 eigendecomposition
per attention module on the recipe's cadence. The regrouping costs roughly the
same whatever the sequence; the kernel's win grows with it. A short image
sequence can therefore route slower than it dense-runs while the kernel itself
is a win, and only the parts tell you which of the two you are looking at.

Prints per-call milliseconds for four arms and the per-step sum a trunk pays
at the cadence given, so the decision -- fewer replans, no regrouping at all,
or dense -- is arithmetic rather than a hunch.

    .venv/bin/python scripts/sol_attn_bench.py            # ideogram at 2 MP
    .venv/bin/python scripts/sol_attn_bench.py --tokens 15616   # ... at 4 MP
    .venv/bin/python scripts/sol_attn_bench.py \
        --tokens 30720 --prefix 2 --heads 40 --head-dim 128 \
        --layers 30 --passes 2 --topk 0.10                 # a wan-sized clip
"""
from __future__ import annotations

import argparse
import math
import statistics

import torch

from thenoise.utils.attention import attention
from thenoise.utils.sol_attention import BLOCK, grouped_backend


def _time(fn, repeat: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    marks = []
    for _ in range(repeat):
        start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        fn()
        stop.record()
        torch.cuda.synchronize()
        marks.append(start.elapsed_time(stop))
    return statistics.median(marks)


def main() -> None:
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--batch", type=int, default=1, help="CFG branches in the call")
    ap.add_argument("--tokens", type=int, default=7808,
                    help="target tokens; a token covers 16x16 pixels, so 2 MP is 7808")
    ap.add_argument("--prefix", type=int, default=256,
                    help="exact rows (prompt, refs)")
    ap.add_argument("--heads", type=int, default=18)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--topk", type=float, default=0.062)
    ap.add_argument("--layers", type=int, default=34, help="attention modules per pass")
    ap.add_argument("--passes", type=int, default=1,
                    help="trunk calls per step: 1 for a guidance-distilled run, 2 under CFG")
    ap.add_argument("--refresh", type=int, default=2,
                    help="OrderCache cadence: one regroup per N calls per module")
    ap.add_argument("--repeat", type=int, default=10)
    args = ap.parse_args()

    entry = grouped_backend()
    if entry is None:
        raise SystemExit("no backend with an order-taking sol_attn; the fork wheel is "
                         "the thing under test")
    kernel, key_order = entry

    B = args.batch
    L = args.prefix + args.tokens
    H, D = args.heads, args.head_dim
    prefix_blocks = math.ceil(args.prefix / BLOCK)

    torch.manual_seed(0)
    # The trunk's handoff: q, k as the norm and rope leave them, v still at the
    # fused projection's pitch of 3 heads.
    qkv = torch.randn(B, L, 3 * H * D, dtype=torch.bfloat16, device="cuda")
    q, k, v = (t.view(B, L, H, D) for t in qkv.chunk(3, dim=-1))
    # And the dense arm's, exactly as the trunk's Attention hands it: the
    # fused slices transposed to head-major, through the repo's entry —
    # which dispatches int8 at these head widths where it serves, and that
    # is the kernel to beat, not plain sdpa.
    dense = lambda: attention([t.transpose(1, 2) for t in (q, k, v)])  # noqa: E731
    lm = [t.transpose(1, 2).contiguous() for t in (q, k, v)]
    sdpa = lambda: torch.nn.functional.scaled_dot_product_attention(*lm)  # noqa: E731  # noqa: E731
    routed = lambda: kernel(q, k, v, tau=args.tau,  # noqa: E731
                            sink_blocks=[0, prefix_blocks],
                            sink_q=[0, prefix_blocks], token_aug=0,
                            topk_ratio=args.topk)
    order = [None]

    def plan():
        order[0] = key_order(q, k, prefix_blocks * BLOCK)

    def with_order():
        kernel(q, k, v, tau=args.tau, sink_blocks=[0, prefix_blocks],
               sink_q=[0, prefix_blocks], token_aug=0, topk_ratio=args.topk,
               order=order[0])

    dense_ms = _time(dense, args.repeat, 3)
    sdpa_ms = _time(sdpa, args.repeat, 3)
    sol_ms = _time(routed, args.repeat, 3)
    plan_ms = _time(plan, max(3, args.repeat // 2), 2)
    order_ms = _time(with_order, args.repeat, 3)

    # One replan serves the module's next `refresh` calls; a trunk that calls
    # the module `passes` times per step replans passes/refresh times per step.
    replans = args.passes / max(args.refresh, 1)
    step_dense = args.layers * args.passes * dense_ms
    step_natural = args.layers * args.passes * sol_ms
    step_grouped = step_natural + args.layers * replans * plan_ms

    print(f"B {B}  L {L} ({args.prefix} prefix + {args.tokens})  H {H}  D {D}  "
          f"bf16  topk {args.topk}  tau {args.tau}")
    print(f"  dense, trunk entry     {dense_ms:8.2f} ms/call")
    print(f"  (plain sdpa, for scale)  {sdpa_ms:8.0f} ms/call")
    print(f"  sol, natural rows      {sol_ms:8.2f} ms/call")
    print(f"  sol, regrouped rows    {order_ms:8.2f} ms/call")
    print(f"  sol_key_order alone    {plan_ms:8.2f} ms/replan")
    print(f"per step at {args.layers} layers, {args.passes} passes:")
    print(f"  dense                  {step_dense:8.1f} ms")
    print(f"  sparse, natural rows   {step_natural:8.1f} ms")
    print(f"  sparse, regrouped      {step_grouped:8.1f} ms "
          f"(cadence {args.refresh}: {replans:.2f} replans/layer)")
    print("(kernel arms are one module's call; the step lines sum the trunk's. "
          "The compiled trunk fuses what this eager loop copies per call — the "
          "arms rank mechanisms, wall clocks adjudicate.)")


if __name__ == "__main__":
    main()

"""The parts of sparse attention, timed apart at a trunk's real shape.

A routed attention call is two costs the dense path does not pay: the kernel's
own block selection, and Spark's regrouping — planning the key order from a
principal-subspace of q·k. Since the fork's HIP port of the ordering kernels
(sol_key_order, 2026-12-19) the plan is a compiled kernel on ROCm; before it,
planning cost a full dense attention call. The two decisions that cost drove:
images run natural rows (ideogram: key_order_from=None) and video replans on a
cadence behind an OrderCache (wan/h3: order_refresh=2). Both are re-opened once
the plan is cheap, so this prints:

  * per-call ms for dense (the trunk entry, int8 where it dispatches), sol with
    natural rows, sol with a grouped order, and the planner alone;
  * the per-step sum a trunk pays, per replan cadence — the OrderCache line;
  * the grouped order's selection accuracy against plain SDPA and against the
    natural rows at the same topk — the quality side of natural-vs-grouped,
    which no timing answers.

    .venv/bin/python bench-scripts/sol_attn_bench.py             # ideogram 2 MP
    .venv/bin/python bench-scripts/sol_attn_bench.py --tokens 15616   # ... 4 MP
    .venv/bin/python bench-scripts/sol_attn_bench.py \
        --tokens 30720 --heads 40 --head-dim 128 --layers 40 \
        --prefix 2 --passes 2 --topk 0.10 --tau 1.3                # wan 14B clip
    # h3: wan's head width; pass the loaded trunk's heads/layers/token count.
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
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--structured", action="store_true",
                    help="correlate keys in 64-row clusters — the structure Spark "
                         "grouping hunts. Plain Gaussian q/k give it nothing to "
                         "exploit, so the error arms are directional only with "
                         "this set (the timing arms are unaffected).")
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
    if args.structured:
        c = (L + 63) // 64
        centers = torch.randn(B, c, H, D, dtype=torch.bfloat16, device="cuda")
        kk = centers.repeat_interleave(64, dim=1)[:, :L]
        kk += 0.25 * torch.randn_like(kk)
        qkv.narrow(-1, H * D, H * D).copy_(kk.reshape(B, L, H * D))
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
        return kernel(q, k, v, tau=args.tau, sink_blocks=[0, prefix_blocks],
                      sink_q=[0, prefix_blocks], token_aug=0, topk_ratio=args.topk,
                      order=order[0])

    dense_ms = _time(dense, args.repeat, 3)
    sdpa_ms = _time(sdpa, args.repeat, 3)
    sol_ms = _time(routed, args.repeat, 3)
    plan_ms = _time(plan, max(3, args.repeat // 2), 2)
    order_ms = _time(with_order, args.repeat, 3)

    # Selection quality: how far each arm's output sits from plain SDPA at
    # the same topk. Grouped keys only earn their plan if this drops.
    with torch.no_grad():
        ref = sdpa().float()
        def rel(out):
            return (out.float().transpose(1, 2).reshape(ref.shape) - ref).norm() \
                / ref.norm()
        err_natural = rel(routed()).item()
        err_grouped = rel(with_order()).item()

    # The cadences above price the OrderCache question: r=1 is no cache at
    # all (every call replans on fresh q,k), larger r is the cache's staleness
    # trade. One replan serves the module's next `refresh` calls; a trunk that
    # calls the module `passes` times per step replans passes/refresh times
    # per step. Whichever grouped line is under natural AND under dense wins
    # the recipe outright.
    step_dense = args.layers * args.passes * dense_ms
    step_natural = args.layers * args.passes * sol_ms

    print(f"B {B}  L {L} ({args.prefix} prefix + {args.tokens})  H {H}  D {D}  "
          f"bf16  topk {args.topk}  tau {args.tau}")
    print(f"  dense, trunk entry     {dense_ms:8.2f} ms/call")
    print(f"  (plain sdpa, for scale)  {sdpa_ms:8.0f} ms/call")
    print(f"  sol, natural rows      {sol_ms:8.2f} ms/call")
    print(f"  sol, regrouped rows    {order_ms:8.2f} ms/call")
    print(f"  sol_key_order alone    {plan_ms:8.2f} ms/replan "
          f"({100 * plan_ms / sol_ms:.0f}% of one sol call)")
    print(f"  |sol-sdpa|/|sdpa|      natural {err_natural:.4f}  grouped {err_grouped:.4f}")
    print(f"per step at {args.layers} layers, {args.passes} passes:")
    print(f"  dense                  {step_dense:8.1f} ms")
    print(f"  sparse, natural rows   {step_natural:8.1f} ms")
    for refresh in (1, 2, 4):
        r = args.passes / refresh
        print(f"  sparse, grouped r={refresh:<2}     {step_natural + args.layers * r * plan_ms:8.1f} ms "
              f"({r:.2f} replans/layer/step)")
    print("(kernel arms are one module's call; the step lines sum the trunk's. "
          "The compiled trunk fuses what this eager loop copies per call — the "
          "arms rank mechanisms, wall clocks adjudicate.)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""What a budget buys and what a threshold does, on synthesised score distributions.

Two of the questions in front of us do not need a real generation, because they are about the shape
of a score distribution rather than about what a picture looks like:

  * at a fixed exact-block budget, how much of the attention mass does the routing keep — Spark's own
    diagnostic, worth +4.5 dB in its paper (docs/research/sparse-attention-methods.md §2.1);
  * how far does a *threshold* router's density move when the content changes — the mechanism that
    makes `tau` inert on a still, and the reason a number tuned on clips cannot be inherited.

Both are answerable on synthetic Q/K in seconds. What this cannot say is anything about perceived
quality: that is the end-to-end measurement on the deployment device, per §9 of the survey.

The router below is a reimplementation for measurement, not kitchen's kernel: block proxies are
mean-pooled queries and keys, `tau` cuts at row mean + tau * row std, `topk_ratio` keeps that
fraction of the key blocks per query row, and the diagonal band is always exact.

The first row of every table, all-exact, is two things: the agreement check between the router here
and the routing in the kernel, and the **floor** every other row sits on. This kernel stages Q and K
as int8, so a routing that keeps every block still lands a couple of percent from a fp32 dense
attention — an error at or below that floor is not a win, and a comparison that ignores it will read
the floor as signal.

    .venv/bin/python bench-scripts/sol_mech_probe.py --tokens 4096 --heads 8

CUDA/HIP only: the Spark path has no eager reference.
"""
from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F
from comfy_kitchen import sol_attn
from comfy_kitchen.backends.hip import sol_key_order

BLOCK = 64


# --------------------------------------------------------------- distribution

def make(mode: str, tokens: int, heads: int, dim: int, peak: float, seed: int):
    """Q/K/V whose score matrix has the structure named by ``mode``.

    ``peak`` scales how much mass a row concentrates: it turns a diffuse attention into a sharp one
    at fixed structure, so a mode can be probed at either.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.arange(tokens)

    def rnd(*shape):
        return torch.randn(*shape, generator=g)

    if mode == "iid":
        feats = rnd(tokens, dim)
    elif mode == "cluster":
        groups = torch.randint(0, 64, (tokens,), generator=g)
        feats = rnd(64, dim)[groups] + 0.6 * rnd(tokens, dim)
    elif mode in ("video", "still"):
        # A raster with real locality: a token's features are its frame's embedding plus its
        # spatial tile's, so attention is strong within a frame and within a neighbourhood.
        frames = 1 if mode == "still" else max(2, min(32, tokens // 1024))
        side = max(2, int(math.isqrt(tokens // frames)))
        frame = rnd(frames, dim // 2)
        tile = rnd(side * side, dim - dim // 2)
        feats = torch.cat([frame.index_select(0, idx % frames),
                           tile.index_select(0, (idx // frames) % (side * side))], -1) \
            + 0.45 * rnd(tokens, dim)
    else:
        raise SystemExit(f"unknown mode {mode}")

    feats = F.normalize(feats.float(), dim=-1)
    q = F.normalize(feats + 0.5 * rnd(tokens, dim), dim=-1)
    k = F.normalize(feats + 0.5 * rnd(tokens, dim), dim=-1)
    sink = torch.zeros(tokens)
    sink[torch.randperm(tokens, generator=g)[:max(1, tokens // 256)]] = 1.0
    k = k + 3.0 * sink[:, None]
    q = q * peak * math.sqrt(dim)
    v = rnd(tokens, dim)
    # Per-head jitter so heads differ, then the (B, T, H, D) layout sol_attn takes.
    def spread(x):
        return (x[:, None, :] * (1 + 0.15 * rnd(tokens, heads, 1))).reshape(1, tokens, heads, dim)

    return spread(q), spread(k), spread(v)


# --------------------------------------------------------------------- router

def proxies(q, k):
    """Per-head block-proxy logits ``(H, nq, nk)`` from mean-pooled queries and keys.

    Takes the ``(B, T, H, D)`` layout ``sol_attn`` takes.
    """
    qh, kh = q[0].transpose(0, 1).contiguous(), k[0].transpose(0, 1).contiguous()
    h, t, d = qh.shape
    n, m = t // BLOCK, (t + BLOCK - 1) // BLOCK
    qb = qh.reshape(h, n, BLOCK, d).mean(2)
    kb = F.pad(kh, (0, 0, 0, m * BLOCK - t)).reshape(h, m, BLOCK, d).mean(2)
    return qb @ kb.transpose(-1, -2) * d ** -0.5


def kept(proxy, *, tau=None, topk_ratio=0.0, band=3):
    """Which key blocks each query block attends exactly, as ``(H, nq, nk)`` bools.

    A budget replaces a threshold, as it does in the kernel.
    """
    n, m = proxy.shape[-2], proxy.shape[-1]
    if topk_ratio > 0:
        j = min(m, max(1, round(topk_ratio * m)))
        keep = torch.zeros_like(proxy, dtype=torch.bool).scatter(-1, proxy.topk(j, dim=-1).indices, True)
    elif tau is not None:
        keep = proxy > proxy.mean(-1, keepdim=True) + tau * proxy.std(-1, keepdim=True)
    else:
        raise ValueError("give tau or topk_ratio")
    if band:
        # The blocks holding a query block's own tokens and the BLOCK on either side: always exact.
        rows = torch.arange(n, device=proxy.device)[:, None]
        cols = torch.arange(m, device=proxy.device)[None, :]
        keep = keep | ((cols >= rows - band // 2) & (cols <= rows + band // 2))
    return keep


def rows(x, index):
    """Row gather by advanced indexing faults on gfx1150 (``vectorized_gather_kernel`` takes an
    HSA exception) even with a valid ``randperm``; ``index_select`` with the same indices does not.
    """
    return torch.index_select(x, 0, index)


def mass_and_density(q, k, keep, perm=None):
    """Attention mass captured by ``keep`` and the density it cost, averaged over rows.

    ``perm`` is a key regrouping ``(H, T)`` of original row indices, so the blocks of ``keep`` are
    read against regrouped columns — which is what makes a grouping's recall comparable with an
    identity order's at the same density.
    """
    qh, kh = q[0].transpose(0, 1).contiguous(), k[0].transpose(0, 1).contiguous()
    h, t, d = qh.shape
    n, m = t // BLOCK, (t + BLOCK - 1) // BLOCK
    rec, den = [], []
    for i in range(h):
        keys = kh[i] if perm is None else rows(kh[i], perm[i])
        p = (qh[i].float() @ keys.float().T * d ** -0.5).softmax(-1)
        pad = m * BLOCK - t
        if pad:
            p = F.pad(p, (0, pad))
        pb = p.reshape(n, BLOCK, m, BLOCK).sum((1, 3))
        sel = keep[i][:n, :m]
        rec.append((pb * sel).sum(-1).div(pb.sum(-1).clamp_min(1e-9)).mean())
        den.append(sel.float().mean().item())
    return torch.stack(rec).mean().item(), sum(den) / len(den)


# ----------------------------------------------------------------------- arms

def probe(mode, tokens, heads, dim, peak, seed, taus, budgets):
    q, k, v = make(mode, tokens, heads, dim, peak, seed)
    dev = torch.device("cuda")
    q, k, v = (x.to(dev, torch.float16).contiguous() for x in (q, k, v))
    s = q.float().transpose(1, 2) @ k.float().transpose(1, 2).transpose(-1, -2) * dim ** -0.5
    ref = (s.softmax(-1) @ v.float().transpose(1, 2)).transpose(1, 2)
    proxy = proxies(q, k)
    print(f"\n=== {mode}  T={tokens} H={heads} D={dim} peak={peak}")
    print(f"{'arm':<26}{'rel err':>9}{'density':>9}{'recall':>9}")

    def row(label, arm, keep=None, perm=None):
        if keep is None:
            keep = torch.ones_like(proxy, dtype=torch.bool)
        err = ((sol_attn(q, k, v, **arm).float() - ref).norm() / ref.norm()).item()
        r, d = mass_and_density(q, k, keep, perm=perm)
        print(f"{label:<26}{err:>9.4f}{d:>9.1%}{r:>9.1%}")

    row("all exact (check)", {"tau": -1000.0})
    for tau in taus:
        row(f"tau={tau}", {"tau": tau}, kept(proxy, tau=tau))
    for b in budgets:
        row(f"topk={b}", {"topk_ratio": b}, kept(proxy, topk_ratio=b))
    perm = sol_key_order(q, k, 0).long()[0].contiguous()
    grouped = torch.stack([rows(k[0].transpose(0, 1)[i], perm[i]) for i in range(heads)])
    grouped = grouped.transpose(0, 1)[None].contiguous()
    for b in budgets:
        row(f"topk={b} + reblock", {"topk_ratio": b, "key_order_from": 0},
            kept(proxies(q, grouped), topk_ratio=b), perm=perm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--peak", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", default="iid,cluster,video,still")
    ap.add_argument("--taus", default="0.5,1.0,2.0")
    ap.add_argument("--budgets", default="0.1,0.2")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA/HIP device: the Spark path has no eager reference")
    for mode in a.modes.split(","):
        probe(mode, a.tokens, a.heads, a.dim, a.peak, a.seed,
              [float(x) for x in a.taus.split(",") if x],
              [float(x) for x in a.budgets.split(",") if x])


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Score one rendered clip against another: is a sparse attention's error visible?

The sweep measures how far an arm's attention output sits from dense, per call, at fifty calls a step.
That is not a statement about a frame, and nothing in it ranks 6 % against 12 % — only pixels do. This
compares two renders of the same seed (same prompt, same LoRA, `--attention full` versus whatever is
being considered) and says where they differ and by how much.

    .venv/bin/python bench-scripts/clip_diff.py dense.mp4 sparse.mp4
    .venv/bin/python bench-scripts/clip_diff.py dense.mp4 sparse.mp4 --ssim --mask-frames 0

PSNR is per frame and whole-clip, on luma and on all three channels. SSIM is a 11x11 gaussian window
over luma, which is the shape of the artefacts block sparse attention makes: structure and edges in
places, flat regions untouched. Both are computed from decoded pixels in float32, so an encoder's own
noise is included — two renders of the same dense run differ a little for that reason alone, and that
difference is the floor any comparison should be read against. LPIPS would be the better perceptual
distance and needs weights this does not have.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F


def frames(path: str, limit: int, device):
    """Decoded frames as float32 in ``[0, 1]``, ``(1, 3, H, W)``, in order."""
    container = av.open(path)
    stream = container.streams.video[0]
    out = []
    for frame in container.decode(stream):
        out.append(torch.from_numpy(frame.to_ndarray(format="rgb24"))
                   .permute(2, 0, 1).float().div_(255.0).to(device))
        if len(out) == limit:
            break
    container.close()
    if not out:
        raise SystemExit(f"{path}: no frames decoded")
    return out


def psnr(a, b, luma: bool):
    d = a - b
    if luma:
        w = torch.tensor([0.2126, 0.7152, 0.0722], device=a.device).view(1, 3, 1, 1)
        d = (d * w).sum(1, keepdim=True)
    mse = float(d.square().mean())
    return float("inf") if mse <= 0 else 10.0 * float(np.log10(1.0 / mse))


def ssim(a, b, window: int = 11, sigma: float = 1.5):
    """Gaussian-window SSIM on luma, C-constants for data in [0, 1]."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    luma = torch.tensor([0.2126, 0.7152, 0.0722], device=a.device).view(1, 3, 1, 1)
    x, y = (a * luma).sum(1, keepdim=True), (b * luma).sum(1, keepdim=True)
    g = torch.ones((1, 1, window, window), device=a.device)
    g = torch.exp(-((torch.arange(window, device=a.device) - window // 2) ** 2) / (2 * sigma ** 2))
    g = (g.view(1, 1, -1, 1) * g.view(1, 1, 1, -1)).view(1, 1, window, window)
    g = g / g.sum()
    pad = window // 2
    ux, uy = F.conv2d(x, g, padding=pad), F.conv2d(y, g, padding=pad)
    vx = F.conv2d(x * x, g, padding=pad) - ux * ux
    vy = F.conv2d(y * y, g, padding=pad) - uy * uy
    vxy = F.conv2d(x * y, g, padding=pad) - ux * uy
    num = (2 * ux * uy + c1) * (2 * vxy + c2)
    den = (ux ** 2 + uy ** 2 + c1) * (vx + vy + c2)
    return float((num / den).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="the reference render, normally the dense one")
    ap.add_argument("b", help="the render under test")
    ap.add_argument("--frames", type=int, default=10_000, help="cap, for a long clip")
    ap.add_argument("--ssim", action="store_true", help="also compute structural similarity")
    ap.add_argument("--mask-frames", default="", help="skip frame indices, e.g. 0 or 0,1")
    ap.add_argument("--json", default="", help="write the per-frame detail here")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    skip = {int(x) for x in a.mask_frames.split(",") if x.strip()}
    dev = torch.device(a.device)
    want = a.frames + (max(skip) + 1 if skip else 0)
    fa, fb = frames(a.a, want, dev), frames(a.b, want, dev)
    n = min(len(fa), len(fb))
    if len(fa) != len(fb):
        print(f"note: {a.a} has {len(fa)} frames, {a.b} has {len(fb)}; comparing the first {n}")
    if fa[0].shape != fb[0].shape:
        raise SystemExit(f"different frame geometry: {tuple(fa[0].shape)} vs {tuple(fb[0].shape)}")

    rows = []
    for i in range(n):
        if i in skip:
            continue
        x, y = fa[i][None], fb[i][None]
        row = {"frame": i, "psnr_luma": psnr(x, y, True), "psnr_rgb": psnr(x, y, False),
               "max_abs": float((x - y).abs().max())}
        if a.ssim:
            row["ssim"] = ssim(x, y)
        rows.append(row)

    def col(key):
        values = [r[key] for r in rows if r[key] != float("inf")]
        return (statistics.mean(values), min(values)) if values else (float("inf"), float("inf"))

    worst = min(rows, key=lambda r: r["psnr_luma"])
    best = max(rows, key=lambda r: r["psnr_luma"])
    print(f"{len(rows)} frames compared ({a.a} vs {a.b})")
    for key, label in (("psnr_luma", "PSNR luma"), ("psnr_rgb", "PSNR rgb")):
        mean, low = col(key)
        print(f"  {label:<12} mean {mean:6.2f} dB   worst {low:6.2f} dB")
    if a.ssim:
        mean, low = col("ssim")
        print(f"  {'SSIM luma':<12} mean {mean:6.4f}        worst {low:6.4f}")
    print(f"  worst frame {worst['frame']} at {worst['psnr_luma']:.2f} dB, "
          f"best frame {best['frame']} at {best['psnr_luma']:.2f} dB, "
          f"largest single-pixel delta {max(r['max_abs'] for r in rows):.3f}")
    print("""  read against the encoder: re-render the dense reference twice and diff those.
  whatever that gives is the floor — sparse differences below it are not visible by construction.""")
    if a.json:
        Path(a.json).write_text(json.dumps({"a": a.a, "b": a.b, "frames": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

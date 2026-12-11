#!/usr/bin/env python
"""Score rendered clips against each other.

Sparse attention changes the sampler's numbers, and a diffusion sampler is not a queue: the change is
fed back into the next step, so two renders of one seed drift apart in *content* — a hat appears or
does not. That is why `--pair` between a dense and a sparse render measures how different two videos
are, not how good one of them is, and on its own the number means nothing. It needs a reference class,
which is what `--matrix` is for: render a few seeds under dense and a few under sparse and compare every
one to every other. If dense-vs-sparse sits in the same range as dense-vs-dense-across-seeds, the
sparse path is another draw from the same model rather than a worse copy of this one.

    .venv/bin/python bench-scripts/clip_diff.py --matrix dense_s7.mp4 dense_s8.mp4 sparse_s7.mp4 sparse_s8.mp4
    .venv/bin/python bench-scripts/clip_diff.py --pair dense_s7.mp4 sparse_s7.mp4 --ssim

PSNR is per frame on luma; SSIM is an 11x11 gaussian window over luma, which is the shape block-sparse
artefacts make — structure wrong somewhere, flat regions untouched. Both include the encoder's own
noise, and two renders that decode identically give inf and 1.0000, so bit-reproducibility is visible
as such. Neither is perceptual: LPIPS would be closer, and needs weights this does not have. Nothing
here replaces watching the clips, and a preference judgement is the only measurement that survives a
content divergence.

`--artefacts` answers a question that does not need two aligned renders: does a clip carry structure
that only a block-sparse attention would put there? It measures each clip on its own — high-pass energy
where the image is locally flat, since a pooled block puts texture in regions that have none; flicker in
those same regions; and a spectral peak at a whole number of pixels, which is what a token grid looks
like once the latents are decoded. Content differs between the clips, so read the pair against itself:
both went through the same encoder, whose own 8 and 16 pixel DCT grid is present in each and is part of
what the peak statistic reports.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F

LUMA = (0.2126, 0.7152, 0.0722)


def load(path: str, limit: int):
    """Decoded frames as uint8 ``(3, H, W)``, in order — kept on CPU so several clips fit at once."""
    container = av.open(path)
    out = []
    for frame in container.decode(container.streams.video[0]):
        out.append(torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1).contiguous())
        if len(out) == limit:
            break
    container.close()
    if not out:
        raise SystemExit(f"{path}: no frames decoded")
    return out


def score(ua, ub, want_ssim: bool, device):
    """PSNR on luma and on rgb, worst pixel, and windowed SSIM on luma. Frames are uint8, same shape."""
    x, y = (ua.to(device).float() / 255.0)[None], (ub.to(device).float() / 255.0)[None]
    w = torch.tensor(LUMA, device=device).view(1, 3, 1, 1)
    d = x - y
    out = {"psnr": _psnr((d * w).sum(1, keepdim=True)), "psnr_rgb": _psnr(d),
           "max_abs": float(d.abs().max())}
    if want_ssim:
        out["ssim"] = _ssim((x * w).sum(1, keepdim=True), (y * w).sum(1, keepdim=True))
    return out


def _psnr(d):
    mse = float(d.square().mean())
    return float("inf") if mse <= 0 else 10.0 * float(np.log10(1.0 / mse))


def _ssim(x, y, window: int = 11, sigma: float = 1.5):
    """Gaussian-window SSIM, constants for data in [0, 1]."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    g = torch.exp(-((torch.arange(window, device=x.device) - window // 2) ** 2) / (2 * sigma ** 2))
    g = (g.view(1, 1, -1, 1) * g.view(1, 1, 1, -1))
    g = (g / g.sum()).view(1, 1, window, window)
    pad = window // 2
    conv = lambda t: F.conv2d(t, g, padding=pad)  # noqa: E731
    ux, uy = conv(x), conv(y)
    vx, vy, vxy = conv(x * x) - ux * ux, conv(y * y) - uy * uy, conv(x * y) - ux * uy
    num = (2 * ux * uy + c1) * (2 * vxy + c2)
    den = (ux ** 2 + uy ** 2 + c1) * (vx + vy + c2)
    return float((num / den).mean())


def compare(fa, fb, want_ssim, device, limit):
    rows = [dict(frame=i, **score(fa[i], fb[i], want_ssim, device))
            for i in range(min(len(fa), len(fb), limit))]
    return rows


def finite(rows, key):
    values = [r[key] for r in rows if r[key] != float("inf")]
    return (statistics.mean(values), min(values)) if values else (float("inf"), float("inf"))


FLAT_VAR = 2e-4          # local variance below this is a flat region: about 1.4 % of the range
BOX = 15                 # the neighbourhood a region is judged flat over, and the high-pass kernel


def _luma(frames, limit, device):
    out = []
    for f in frames[:limit]:
        x = f.to(device).float().div_(255.0)
        out.append((x * torch.tensor(LUMA, device=device).view(3, 1, 1)).sum(0))
    return torch.stack(out)


def artefacts(name: str, frames, limit: int, device, spectrum: bool):
    """No-reference statistics of one clip. See the module docstring for what each means."""
    lum = _luma(frames, limit, device)
    n, h, w = lum.shape
    x = lum[:, None]
    box = lambda t: F.avg_pool2d(t, BOX, 1, BOX // 2)
    local_var = box(x * x) - box(x) ** 2
    flat = local_var < FLAT_VAR
    hp = x - box(x)
    gy, gx = torch.gradient(lum, dim=(1, 2)) if False else (None, None)
    sobel_x = F.conv2d(x, torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                       dtype=x.dtype, device=x.device).view(1, 1, 3, 3), padding=1)
    sobel_y = F.conv2d(x, torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                       dtype=x.dtype, device=x.device).view(1, 1, 3, 3), padding=1)
    grad = (sobel_x.square() + sobel_y.square()).sqrt() / 4.0

    stats = {"clip": name, "frames": n,
             "flat_frac": float(flat.float().mean()),
             "flat_hp_rms": float(hp[flat.expand_as(hp)].square().mean().sqrt())
             if flat.any() else float("nan"),
             "hp_rms": float(hp.square().mean().sqrt()),
             "sharpness": float(grad.mean()),
             "luma_mean": float(x.mean()), "luma_std": float(x.std()),
             "luma_drift": float(x.mean(dim=(1, 2, 3)).std())}

    if n >= 3:                                   # flicker: what survives subtracting the two neighbours
        flick = lum[1:-1] - 0.5 * (lum[:-2] + lum[2:])
        fm = flat[:, 0][1:-1]
        stats["flat_flicker"] = float(flick[fm.expand_as(flick)].square().mean().sqrt())

    if spectrum:                                 # mean power spectrum of the residual, per axis
        win = torch.hann_window(h, device=x.device)[:, None] * torch.hann_window(w, device=x.device)[None, :]
        f = torch.fft.rfft2(hp[:, 0] * win).abs() ** 2
        stats["spectrum"] = {"x": f[:, 1:].mean(0), "y": f[:f.shape[0] // 2, 0].mean(0),
                             "w": float(w), "h": float(h)}
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--pair", action="store_true", help="per-frame detail for exactly two clips")
    ap.add_argument("--artefacts", action="store_true",
                    help="no-reference structure of each clip on its own: flat-region high-pass, "
                         "flicker, and any peak at a whole-pixel period")
    ap.add_argument("--no-spectrum", action="store_true", help="skip the period scan")
    ap.add_argument("--matrix", action="store_true", help="every clip against every other")
    ap.add_argument("--ssim", action="store_true")
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--json", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    if [a.pair, a.matrix, a.artefacts].count(True) != 1:
        raise SystemExit("choose one of --pair, --matrix, --artefacts")
    if a.artefacts:
        rows = [artefacts(Path(p).name, load(p, a.frames), a.frames, device, not a.no_spectrum)
                for p in a.clips]
        keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
        print(f"{'':<26}" + "".join(f"{k:>14}" for k in keys))
        for r in rows:
            print(f"{r['clip'][:25]:<26}" + "".join(
                f"{r[k]:>14.5f}" if isinstance(r[k], float) else f"{r[k]:>14}" for k in keys))
        if len(rows) == 2 and "spectrum" in rows[0]:
            base, test = rows[0]["spectrum"], rows[1]["spectrum"]
            print(f"{'residual power, second over first':<26}period in pixels, 1.00 = the same at "
                  f"that period")
            for axis in ("x", "y"):
                a_, b_ = base[axis].double(), test[axis].double()
                scale = (a_ / b_).median()       # equalise overall level: the clips are different videos
                line = f"{'':<26}{axis}: "
                length = base["w"] if axis == "x" else base["h"]
                for period in (8, 12, 16, 24, 32, 48, 64):
                    i = int(length / period)
                    if 1 <= i < a_.shape[0] - 1:
                        line += f" {period}px {float(a_[i - 1:i + 2].sum() / scale
                                                     / b_[i - 1:i + 2].sum().clamp_min(1e-30)):.2f}"
                print(line)
        print("  flat_hp_rms and flat_flicker are the artefact columns: content has no business being\n"
              "  there, so a difference between clips in them is not explained by the scenes differing.\n"
              "  Both clips carry the encoder's own grid, so compare the peaks against each other.")
        if a.json:
            Path(a.json).write_text(json.dumps(rows, indent=1))
        return
    if a.pair and len(a.clips) != 2:
        raise SystemExit("--pair takes exactly two clips")

    # the same frames of every clip, so a pairwise number is a comparison of content, not of length
    clips = [(Path(p).name, load(p, a.frames)) for p in a.clips]
    n = min(len(f) for _, f in clips)
    if not a.pair and len({len(f) for _, f in clips}) > 1:
        print(f"note: frame counts differ; comparing the first {n} of each")

    if a.pair:
        rows = compare(clips[0][1], clips[1][1], a.ssim, device, n)
        worst = min(rows, key=lambda r: r["psnr"])
        print(f"{len(rows)} frames compared ({clips[0][0]} vs {clips[1][0]})")
        for key, label, fmt in (("psnr", "PSNR luma", " dB"), ("psnr_rgb", "PSNR rgb", " dB")):
            mean, low = finite(rows, key)
            print(f"  {label:<12} mean {mean:6.2f}{fmt}   worst {low:6.2f}{fmt}")
        if a.ssim:
            mean, low = finite(rows, "ssim")
            print(f"  {'SSIM luma':<12} mean {mean:6.4f}         worst {low:6.4f}")
        print(f"  worst frame {worst['frame']}, largest single-pixel delta "
              f"{max(r['max_abs'] for r in rows):.3f}")
        print("  a content divergence (something present in one render and not the other) makes these\n"
              "  numbers about two different videos. Run --matrix with a couple of seeds of each path\n"
              "  and read this pair against the seed-to-seed spacing.")
    else:
        print(f"{'':<24}" + "".join(f"{name[:15]:>17}" for name, _ in clips))
        cells = {}
        for i, (na, fa) in enumerate(clips):
            line = f"{na:<24}"
            for j, (nb, fb) in enumerate(clips):
                if j > i:
                    line += f"{'':>17}"
                    continue
                rows = compare(fa, fb, a.ssim, device, n)
                mean, _ = finite(rows, "psnr")
                text = "same" if i == j else f"{mean:.1f} dB"
                if a.ssim and i != j:
                    smean, _ = finite(rows, "ssim")
                    text += f" / {smean:.3f}"
                    cells[f"{na}|{nb}"] = {"psnr": mean, "ssim": smean}
                elif i != j:
                    cells[f"{na}|{nb}"] = {"psnr": mean}
                line += f"{text:>17}"
            print(line)
        cross = [(v["psnr"], v.get("ssim"), k) for k, v in cells.items()]
        if len(clips) >= 3:
            print("  read it by class: name pairings that differ only by seed, and pairings that differ\n"
                  "  by attention path. If the two classes overlap, the paths draw from one distribution.")
    if a.json:
        Path(a.json).write_text(json.dumps(cells if not a.pair else
                                           {"frames": rows}, indent=1))


if __name__ == "__main__":
    main()

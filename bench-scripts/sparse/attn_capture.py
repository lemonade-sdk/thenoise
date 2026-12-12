#!/usr/bin/env python
"""Run a project's entry point with attention recording installed, and keep the buffers.

    .venv/bin/python bench-scripts/sparse/attn_capture.py --out buffers/h3 --preset h3-clip \
        --steps 2,10,19 --layers 0,mid,-1 --stats -- \
        .venv/bin/python -m thenoise video --checkpoint /path/to/h3.safetensors --prompt "..."

The command after ``--`` is the one you would have typed: an interpreter and a ``-m`` are stripped,
so a copied command line works as it stands.

The engine is not modified: the patch goes on in this process, around the run, and comes off on the
way out, so nothing about capturing can leak into what ships. Whatever the run wrote goes to
``--out`` as one safetensors per recorded call plus ``manifest.json``, and the command line, the
environment that changes results, the git sha and the torch build go to ``run.json`` beside them — a
capture is meant to be repeatable by someone who was not there.

It is not engine-specific. ``--patch`` and ``--step-patch`` say which function to wrap and which
callable opens a denoising step; the defaults are the H3 trunk, the stream attention is worth
the most on, and the recorder itself knows nothing about thenoise.

Two things worth knowing before a long run. ``--attention full`` in the tail keeps the trajectory
dense, which is what a reference repository wants; capturing an ``optimized`` run is also interesting
— the diff between the two trajectories is the feedback a buffer repository cannot see. And
step 0 is never recorded: it is the step that counts the layers ``mid`` and ``-1`` resolve against.

A preset carries the recorder's own selection too (RECORD: which steps, which slots), so an
image candidate is one flag:

    .venv/bin/python bench-scripts/sparse/attn_capture.py --out buffers/h3i --preset h3-still-20mp \
        --stats -- -m thenoise generate --checkpoint /path/h3_image.safetensors --prompt "..."
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import runpy
import subprocess
import sys
import time
from pathlib import Path

from attn_recorder import Capture, Patch

#: Pinned generation parameters, so a capture says what it was made from. Flags already in the
#: command tail win over these: a preset is a default, not a straitjacket.
PRESETS = {
    "h3-clip": {"--seed": "7", "--steps": "8", "--width": "1344", "--height": "768",
                "--frames": "124", "--attention": "full"},
    "h3-clip-720p": {"--seed": "7", "--steps": "8", "--width": "1280", "--height": "720",
                     "--frames": "124", "--attention": "full"},
    "h3-still": {"--seed": "7", "--steps": "6", "--width": "2048", "--height": "2048",
                 "--attention": "full"},
    "ltx-5s": {"--seed": "7", "--steps": "8", "--width": "768", "--height": "512",
               "--frames": "121", "--attention": "full"},
    # LTX's routed sequence is ((frames - 1) // 8 + 1) latent frames times (H / 32) * (W / 32).
    # A 5-second 768x512 clip is 6 144 tokens, which is under the 12 288-token crossover -- that
    # is the whole reason routing looked worthless on this family. These reach lengths the
    # kernel is paid for; the first is deliberately kept just short of it, because a buffer
    # repository should contain both sides of a crossover and not only the flattering one.
    "ltx-10s": {"--seed": "7", "--steps": "8", "--width": "768", "--height": "512",
                "--frames": "241", "--attention": "full"},
    "ltx-10s-hd": {"--seed": "7", "--steps": "8", "--width": "1024", "--height": "576",
                   "--frames": "241", "--attention": "full"},
    "ltx-20s": {"--seed": "7", "--steps": "8", "--width": "768", "--height": "512",
                "--frames": "481", "--attention": "full"},
    "wan-14b": {"--seed": "7", "--steps": "4", "--width": "832", "--height": "480",
                "--frames": "81", "--attention": "full"},
    # Wan's token count comes out of the checkpoint's patch size rather than out of code, so
    # these presets promise no arithmetic: the manifest's T is the authority on whether a run
    # is over the crossover, and the sweep prints it per buffer.
    "wan-14b-720p": {"--seed": "7", "--steps": "4", "--width": "1280", "--height": "720",
                     "--frames": "81", "--attention": "full"},
    # The image candidates the survey leaves unpriced (§4): token counts where a budget arm is
    # a guess. Sizes are engine-legal grids (multiples of 32 px for H3 and Ideogram, of 16 for
    # Qwen) nearest the screened row; the manifest's T is the authority on what was captured.
    "h3-still-20mp": {"--seed": "7", "--steps": "6", "--width": "4480", "--height": "4480",
                      "--attention": "full"},
    "qwen21-4mp": {"--seed": "7", "--steps": "8", "--width": "2048", "--height": "2048",
                   "--attention": "full"},
    "ideogram-16mp": {"--seed": "7", "--steps": "12", "--width": "4096", "--height": "3840",
                      "--attention": "full"},
}

#: The recorder's own per-preset defaults, so a candidate capture is one flag. The recorder
#: never records step 0 — it is the step that discovers how many slots a step holds — so the
#: first routed step is index 1. H3 runs one attention call per trunk block, so ``0,mid,-1``
#: is first/middle/last block; a Qwen-Image 2.1 step is 32 blocks x 2 calls (a masked causal
#: text segment, then the unmasked image rows the kernel would ever see), hence odd slots —
#: the printed calls-per-step is the check that this is still true of the code.
RECORD = {
    "h3-still": {"steps": "1,3,5"},
    "h3-still-20mp": {"steps": "1,3,5"},
    "qwen21-4mp": {"steps": "1,4,7", "layers": "1,33,63"},
    "ideogram-16mp": {"steps": "1,6,11"},
}

#: Which seam shows each family's operands. H3 keeps them token-major for the sparse kernel and
#: transposes for the dense one, so its two patches carry different axes. Every other family
#: reaches attention through the engine's SDPA helper: head-major, and it sees **every**
#: attention call in the step -- self, prompt cross, the reciprocal audio crosses, the
#: connectors -- which is a feature for a survey, since the short ones are the proof that a
#: per-call floor belongs in front of a router. ``--layers`` indexes across all of them.

#: H3's two attention seams. The trunk keeps operands token-major for the sparse kernel and
#: transposes them for the dense one, so the two patches carry different axes — the recorder does not
#: guess, it is told. Other models go through ``thenoise.utils.attention:attention`` (head-major,
#: and it accepts ``[q, k, v]`` as one argument); swap that in with --patch when capturing them, and
#: do not patch both at once for H3, which records the same call twice.
DEFAULT_PATCHES = [Patch("thenoise.dit.h3.trunk", "attend", axes="B,H,L,D"),
                   Patch("thenoise.dit.h3.trunk", "sol_attention", axes="B,T,H,D")]

FAMILY_PATCHES = {
    "h3": DEFAULT_PATCHES,
    "wan": [Patch("thenoise.utils.attention", "attention", axes="B,H,L,D")],
    "ltx": [Patch("thenoise.utils.attention", "attention", axes="B,H,L,D")],
    # Ideogram reaches the same SDPA helper (imported under another name, which the rebinder
    # follows). Qwen-Image 2.1 bypasses it: its segmented calls go to ``eager_attention``
    # directly, because segments carry masks and the chooser does not read them.
    "ideogram46": [Patch("thenoise.utils.attention", "attention", axes="B,H,L,D")],
    "qwen21": [Patch("thenoise.utils.attention", "eager_attention", axes="B,H,L,D")],
}

#: One callable per model that opens a denoising step. Only one model is resident per run, so only
#: one of these fires; the rest are inert lookups that never bind a call.
DEFAULT_STEP = [Patch("thenoise.dit.h3.av", "H3AVDiT.forward", kind="step"),
                Patch("thenoise.dit.h3.image", "H3ImageDiT.forward", kind="step"),
                Patch("thenoise.dit.wan_video.model", "WanNativeDiT.forward", kind="step"),
                Patch("thenoise.dit.ltx_video.transformer", "LTX2VideoTransformer3DModel.forward",
                      kind="step"),
                Patch("thenoise.dit.qwen_image21.models", "QwenImage21Transformer2DModel.forward",
                      kind="step"),
                Patch("thenoise.dit.ideogram46.models", "Ideogram46.forward", kind="step")]


def parse_patch(spec: str, kind: str) -> Patch:
    """``pkg.mod:name``, with ``@scale_arg`` and ``#B,H,L,D`` optional."""
    module, _, rest = spec.partition(":")
    rest, _, axes = rest.partition("#")
    name, _, scale = rest.partition("@")
    if not name:
        raise SystemExit(f"--patch {spec!r}: give a module and a name, e.g. pkg.mod:attend")
    return Patch(module, name, scale=scale or None, kind=kind,
                 axes=axes.replace(",", "").upper() or "B,T,H,D")


def merge(argv_tail, preset: str) -> list[str]:
    wanted = PRESETS[preset]
    out = list(argv_tail)
    for flag, value in wanted.items():
        if flag not in out:
            out += [flag, value]
    return out


def split_command(tail: list[str], forced: str) -> tuple[str, str, list[str]]:
    """``(module, script, args)`` from a copied-out command line.

    A launcher that makes people rewrite their command line is one they stop using, so an interpreter
    and a ``-m`` are stripped here rather than refused: what runs is the module or script, and what is
    left is its arguments.
    """
    head = tail[0]
    if head == "-m":
        return (forced or tail[1]), "", tail[2:]
    if Path(head).name.startswith(("python", "uv", "poetry")) or head.endswith(("/python", "/python3")):
        rest = tail[1:]
        while rest and rest[0].startswith("-") and rest[0] != "-m":
            rest = rest[1:]
        if rest and rest[0] == "-m":
            return (forced or rest[1]), "", rest[2:]
        return forced, rest[0], rest[1:]
    if head.endswith((".py", ".pyw")):
        return forced, head, tail[1:]
    return (forced or head), "", tail[1:]


def context() -> dict:
    """What a rerun would need that the command line does not carry."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
    except Exception:
        sha = ""
    env = {k: v for k, v in os.environ.items()
           if k.startswith(("TORCH_", "TORCHDYNAMO", "TORCHINDUCTOR", "HIP", "ROCR",
                            "MIOPEN", "HSA", "PYTORCH", "THENOISE"))}
    import torch
    return {"argv": sys.argv[:], "git": sha, "host": platform.node(),
            "python": platform.python_version(), "torch": torch.__version__,
            "hip": str(torch.version.hip), "gpu": torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else "", "env": env}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="where the buffer repository goes")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="",
                    help="pinned generation parameters, skipped for any flag the tail already sets")
    ap.add_argument("--layers", default=None,
                    help="layer ordinals: 0,mid,-1 or 0,20,39 (default: the preset's, else "
                         "0,mid,-1)")
    ap.add_argument("--mode", default="dense",
                    help="a name for this pass, so passes can share one directory: it prefixes the "
                         "buffers and names manifest-<mode>.json / run-<mode>.json")
    ap.add_argument("--steps", default=None,
                    help="step indices to keep, or all (default: the preset's, else all)")
    ap.add_argument("--family", choices=sorted(FAMILY_PATCHES), default="",
                    help="whose attention seam to patch: the SDPA helper for wan, ltx and "
                         "ideogram46, the eager helper for qwen21")
    ap.add_argument("--patch", action="append", default=[],
                    help="add pkg.mod:name (optionally name@scale_arg) to what is recorded")
    ap.add_argument("--step-patch", action="append", default=[],
                    help="add pkg.mod:Klass.forward, called once per denoising step")
    ap.add_argument("--no-default-patches", action="store_true")
    ap.add_argument("--dense", action="store_true",
                    help="also store an fp32 attention over the same tensors")
    ap.add_argument("--stats", action="store_true",
                    help="also store the proxy-row moments and mass-at-budget a router would see")
    ap.add_argument("--max-gib", type=float, default=1.5,
                    help="skip a call whose Q/K/V exceed this, rather than fill the disk")
    ap.add_argument("--entry", default="", help="module to run, when the command does not say")
    ap.add_argument("tail", nargs=argparse.REMAINDER,
                    help="-- then the command line the project would have been given, e.g.\n"
                         "     .venv/bin/python -m thenoise video --checkpoint ... --prompt ...\n"
                         "   or  -m thenoise video ...  or  train.py --config ...")
    a = ap.parse_args()

    tail = [x for x in a.tail if x != "--"]
    if not tail:
        raise SystemExit("give the command to run after --")
    entry, script, rest = split_command(tail, a.entry)
    argv_tail = merge(rest, a.preset) if a.preset else rest

    patches = ([] if a.no_default_patches else list(DEFAULT_PATCHES) + list(DEFAULT_STEP))
    if a.family:
        patches = list(FAMILY_PATCHES[a.family]) + list(DEFAULT_STEP)
    patches += [parse_patch(s, "attention") for s in a.patch]
    patches += [parse_patch(s, "step") for s in a.step_patch]

    rec = RECORD.get(a.preset, {})
    steps = a.steps or rec.get("steps", "all")
    layers = a.layers or rec.get("layers", "0,mid,-1")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"run-{a.mode}.json").write_text(json.dumps(
        {**context(), "preset": a.preset, "mode": a.mode, "layers": layers, "steps": steps,
         "patches": [f"{p.module}.{p.name}:{p.kind}" for p in patches]}, indent=2))

    sys.argv = [script or entry, *argv_tail]
    print(f"attn_capture: {script or entry} {' '.join(argv_tail)}\n           -> {out}", flush=True)
    t0 = time.time()
    with Capture(out, patches, layers=layers, steps=steps, dense=a.dense, stats=a.stats,
                 max_bytes=int(a.max_gib * 2**30), note=" ".join(argv_tail), mode=a.mode) as cap:
        try:
            if script:
                runpy.run_path(script, run_name="__main__")
            else:
                runpy.run_module(entry, run_name="__main__", alter_sys=True)
        except SystemExit as exit_:
            code = exit_.code if isinstance(exit_.code, int) else 0
            print(f"attn_capture: the run exited with {code}", flush=True)
        finally:
            if cap.has_step_marker and not cap.per_step and cap.calls:
                raise SystemExit("attn_capture: attention calls happened but no step marker "
                                 "fired, so every call was skipped as step 0 — pass "
                                 "--step-patch pkg.mod:Klass.forward for the callable that "
                                 "opens this model's denoising step")
            files = sorted(out.glob("*.safetensors"))
            gib = sum(f.stat().st_size for f in files) / 2**30
            print(f"attn_capture: {len(files)} buffers, {gib:.2f} GiB in {time.time() - t0:.0f} s; "
                  f"skipped {cap.skipped}; {cap.per_step[:2]} layers per step", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

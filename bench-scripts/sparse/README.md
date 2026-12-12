# bench-scripts/sparse

Measuring block-sparse attention — Sol-Attn and the Spark/Reblock knob as `comfy_kitchen`
exposes `sol_attn`: capture operands once, price configurations offline, score renders. Each
script's docstring states what its output can and cannot decide.

| script | question it answers | notes |
|---|---|---|
| `attn_capture.py` | pay for one real generation, keep the operands | patches the run in-process, writes one safetensors per recorded call plus a manifest and `run.json`; `--preset` pins geometries (h3 720p, ltx-10s, wan-14b, …) |
| `attn_recorder.py` | the patch library the capture launcher uses | not run directly |
| `sol_sweep.py` | what each arm (budget, threshold, grouping, sinks) costs and keeps — no weights, no checkpoint | reads a capture repository; `--selfcheck` validates its fp32 routing port against the eager reference; the fp32 reference is cached under `<repo>/refcache` |
| `sparse_screen.py` | which model/stream is even a candidate: head width, attention share, DiT ceiling | re-run after a kitchen bump, a catalog change or new hardware; reads `block_bench` snapshots (one parent up) |
| `clip_diff.py` | render level: PSNR/SSIM between clips, and per-clip reference-free artefact statistics | `--pair` is a gross-breakage smoke test only — a dense/sparse pair diverges in content, so it cannot rank; `--artefacts` is the instrument that needs no aligned reference |
| `floor_probe.py` | where routing starts paying: the deployed dense path timed against the budget arms over a token ladder, per (heads, head width) | the instrument for `MIN_TOKENS`; synthetic operands (legitimate for budgets, not for `tau`); no-sink crossings are a lower bound; run it on the target box with `bin/thenoise.sh`'s env exports |

Conventions: buffer repositories live outside the tree (`~/noise-buffers/...`), never in
`snapshots/` — a capture manifest plus safetensors are gigabytes, a ladder snapshot is not.
A capture is meant to be repeatable by someone who was not there.

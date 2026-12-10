# Ideogram 4.6

**Twelve steps, generation and editing — four with the TurboTime merge.**

Ideogram 4.6 is a single-stream diffusion transformer: prompt, reference latents and
the target are one sequence, and one checkpoint does text-to-image and instruction-based
editing. Its conditioner is Qwen3-VL-8B and its codec is the Flux.2 AE, so a box that
already holds Qwen-Image 2.1 or Fibo 2.0 shares both files and downloads only the
transformer.

- Text-to-image **and editing** (one or more reference images + instruction)
- Built-in defaults: **12 steps, guidance 1.0, euler** — the released preset, one
  transformer pass per step
- 9.6 B DiT: 9.9 GB int8, 18.6 GB bf16

> Commands below assume a dev checkout (`./thenoise.sh`, `.venv/bin/python`).
> On a [portable bundle](../setup.md) use `./bin/thenoise` and
> `./bin/python3` instead.

## Specs

| Spec | Data |
|---|---|
| Architecture | Single-stream DiT (flow matching), 34 blocks, dim 4608, 18 heads of 256 |
| Download size | ~19.6 GB int8 (9.9 GB DiT + 9.4 GB text encoder + 0.3 GB VAE); ~28.3 GB with the bf16 DiT |
| VAE | Flux.2 AE, 128-ch latent at 16 px per cell |
| Sizes | Anything you ask for, rounded up to a multiple of 16 px |
| Text encoder | Qwen3-VL 8B |
| Editing | ✓ |
| KV cache | — |
| Default settings | 1024×1024, 12 steps (4 with the TurboTime DiT), guidance 1.0, euler |


## Lemonade recipes

Ready-made [Lemonade](https://lemonade-server.ai/docs/dev/backends-reference/#backends)
recipes for this model - each pins the checkpoints and the generation defaults:

- [Ideogram-4.6-INT8.json](../../recipes/ideogram/Ideogram-4.6-INT8.json) - INT8-ConvRot DiT, 12 steps
- [Ideogram-4.6.json](../../recipes/ideogram/Ideogram-4.6.json) - BF16 DiT, 12 steps
- [Ideogram-4.6-Turbo.json](../../recipes/ideogram/Ideogram-4.6-Turbo.json) - TurboTime merge, 4 steps

The TurboTime recipe is BF16 only: the merge ships as one merged transformer, and a
recipe has no role to pin a DiT and the LoRA that would turn it into the merge.

## Download

```bash
./thenoise.sh models download Ideogram-4.6-INT8
```

Or by hand, `scripts/download.py --model ideogram46` (`--int8-convrot` for the int8 DiT).
The script fetches the official originals, which are still gated.

## Usage

Generate:

```bash
./thenoise.sh generate \
  --recipe Ideogram-4.6-INT8 \
  --prompt "a half-eaten croissant on a ceramic plate, window light" \
  --out croissant.png
```

Edit — `--image` is repeatable, and each reference is scaled down to fit 4096×4096 with
its sides rounded to a 32 px block: references are never enlarged and never cropped.

```bash
./thenoise.sh edit \
  --recipe Ideogram-4.6-INT8 \
  --image croissant.png \
  --prompt "make it night, keep everything else exactly as it is" \
  --out croissant_night.png
```

With no `--width`/`--height`, an edit is sampled at the size of its first reference.

**TurboTime** is the same trunk with the few-step transfer merged in, so the file says
nothing about how few steps it wants — the recipe's `steps` is a suggestion a client
reads, not a default the engine applies. Ask for them:

```bash
./thenoise.sh generate \
  --recipe Ideogram-4.6-Turbo --steps 4 \
  --prompt "a half-eaten croissant on a ceramic plate, window light" \
  --out croissant.png
```

8 steps is the conservative option; 2 is coherent and loses typography.

Serve over HTTP with the web UI (open <http://localhost:8000/>):

```bash
./thenoise.sh serve \
  --recipe Ideogram-4.6-INT8 \
  --host 127.0.0.1 --port 8000
```

## Notes

**Guidance is off by default.** The release is tuned for one pass per step. Ask for
`--guidance-scale 2` and the negative prompt runs as its own branch: twice the time, on a
model that was never sampled that way.

**Step spacing follows the canvas.** Bigger pictures take bigger early steps, as they do
in the release. `--flow-shift` is honoured — it moves the whole ladder — which takes the
run off the released preset and says so once.

**Sizes and token budgets are warnings, not walls.** Everything the architecture can
express runs. Outside what the release trained on — a side beyond 256…8192, more than
4096×4096, an aspect past 6:1, a prompt past 2048 tokens, more than 20480 reference
tokens — you get one sentence naming the bound and then a picture. Nothing is truncated.

**Not ported yet:** the release's prompt-expansion LoRA ("magic prompt") and its
snapback postprocess, which restores pixels an edit did not change.

For every flag (size, steps, seed, LoRAs, upscaling, post-processing), see the
[CLI reference](../cli.md) and the [HTTP API reference](../api.md).

# Ideogram 4.6

**Ideogram's 12-step generate-and-edit model — the DiT is gated, the rest is not.**

Ideogram 4.6 is a single-stream diffusion transformer: prompt tokens, reference latents
and the target are one sequence that every block re-attends, modulated by the one AdaLN
row the timestep answers. Its conditioning is unusually wide and unusually cheap to get:
thirteen hidden states of Qwen3-VL-8B, concatenated, projected once per run. The codec is
the Flux.2 AE, so latents are the canonical 128-channel ones at 16 pixels per cell and
one DiT token is one latent cell.

- Text-to-image **and editing** (one or more reference images + instruction)
- Built-in defaults: **12 steps, guidance 1.0, euler** — the released `V4_6_TURBO_12`
  preset, which runs one transformer pass per step
- 9.6 B DiT: 9.6 GB int8-convrot, 18.6 GB bf16
- The ladder its release sampled with, including the way the step spacing follows the
  canvas — a bigger picture starts further out in the noise
- The VAE and the text encoder are the same files as Qwen-Image 2.1's and Fibo 2.0's, so a
  box that already holds those fetches only the transformer
- **Non-commercial licence, gated download**: see [Download](#download)

> Commands below assume a dev checkout (`./thenoise.sh`, `.venv/bin/python`).
> On a [portable bundle](../setup.md) use `./bin/thenoise` and
> `./bin/python3` instead.

## Specs

| Spec | Data |
|---|---|
| Architecture | single-stream DiT (flow matching), 34 blocks, dim 4608, 18 heads of 256, SwiGLU 12288 |
| Parameters | 9.6 B |
| Download size | ~19.3 GB int8-convrot (9.6 GB DiT + 9.4 GB text encoder + 0.3 GB VAE); ~28.3 GB with the bf16 DiT |
| VAE | Flux.2 AE, 128-ch latent at 16 px per cell |
| Sizes | any size you ask for, rounded up to a multiple of 16 px |
| Text encoder | Qwen3-VL 8B, read as its layers `0, 3, 6, …, 33` and `35` concatenated |
| Editing | ✓ |
| KV cache | — |
| Default settings | 1024×1024, 12 steps, guidance 1.0, euler |

## Licence

The DiT is published on Hugging Face under the `ideogram-4-6-non-commercial` licence and
behind a gate: sign in to the [model page](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy),
accept the terms, and give this machine a token (`hf auth login`). Personal and academic
use only.

The two other components are byte-identical copies of files that are already ungated —
`Comfy-Org/Qwen-Image-2.1`'s `qwen3vl_8b_int8_convrot.safetensors` and `Comfy-Org/Fibo-2.0`'s
`flux2-vae.safetensors` — so the recipes name those, the agreement is only ever asked for
the transformer, and anyone who already has either codec downloads 9.6 GB rather than 19.3.

## Lemonade recipes

Ready-made [Lemonade](https://lemonade-server.ai/docs/dev/backends-reference/#backends)
recipes for this model - each pins the checkpoints and the generation defaults, with the
int8-convrot text encoder in every one:

- [Ideogram-4.6-INT8.json](../../recipes/ideogram/Ideogram-4.6-INT8.json) - INT8-ConvRot DiT, 12 steps
- [Ideogram-4.6.json](../../recipes/ideogram/Ideogram-4.6.json) - BF16 DiT, 12 steps

## Download

```bash
./thenoise.sh models download Ideogram-4.6-INT8
```

## Usage

Generate:

```bash
./thenoise.sh generate \
  --recipe Ideogram-4.6-INT8 \
  --prompt "a half-eaten croissant on a ceramic plate, window light" \
  --out croissant.png
```

Edit — `--image` is repeatable. References go into the sequence as latents, one token per
32×32 pixel block, and the target attends to them at the same `t` as everything else:

```bash
./thenoise.sh edit \
  --recipe Ideogram-4.6-INT8 \
  --image croissant.png \
  --prompt "make it night, keep everything else exactly as it is" \
  --out croissant_night.png
```

With no `--width`/`--height`, an edit is sampled at the size of its first reference,
fitted the way references are fitted below.

Serve over HTTP with the web UI (open <http://localhost:8000/>) — the Edit tab appears
because this model supports editing:

```bash
./thenoise.sh serve \
  --recipe Ideogram-4.6-INT8 \
  --host 127.0.0.1 --port 8000
```

## Notes

**Guidance is off, and can be turned on.** The release runs one transformer pass per step
and is tuned that way, so the recipes ship `guidance_scale: 1`. The knob still works: ask
for `--guidance-scale 2` and the negative prompt is encoded as its own branch, with its
own sequence and its own rotary table, and the two are combined the usual way. That is two
passes per step for twice the time, on a model that was not sampled that way.

**The ladder is the released one, and it moves with the canvas.** Twelve steps of a
logit-normal grid, `mu 1.25 / std 2.25 / alpha 0.25`, with `mu` pushed by
`0.25 · log(pixels / 512²)` — which is why a 2048×2048 run takes bigger early steps than
a 512×512 one. `--flow-shift` is honoured, as a change of `mu`: a linear shift of every
timestep and an additive one on `mu` are the same curve. It takes the run off the preset,
and says so once.

**Sizes and budgets are warnings, not walls.** Every size the architecture can express
runs; what the release publishes are the sizes it trained on, and it raises on the others.
Asking for a side outside 256…8192, more than 4096×4096, an aspect past 6:1, a prompt
past 2048 tokens, or more than 20480 reference tokens gets one sentence naming the bound,
and then a picture. Nothing is truncated to fit: a prompt is passed through whole.

**References are only ever shrunk.** Each one is scaled down to fit 4096×4096 keeping its
aspect, and its sides floored onto a 32 px cell — one reference token per 32×32 pixels —
so a reference is never enlarged and never cropped. A reference under 256 px on a side is
encoded anyway, with the warning above.

**No KV cache.** The model derives one AdaLN row from the sampled `t` and applies it to
text, reference and target alike, so its prefix is step-variant by construction and there
is nothing step-invariant to freeze. What the engine caches per run instead is the
expensive part that really is invariant: the projected prompt and references, and every
token's position.

**Where the latents live.** The checkpoint denoises a frame of its own — a per-channel
affine away from the canonical Flux.2 latent, and the DiT's private frame never leaves
`dit/ideogram46/latent.py`. Noise is drawn where the model works, because the affine only
holds at both ends of the ODE at once; the encoder, the decoder and the latent upscaler
all keep working in canonical space, so this model's upscaler is Flux.2's.

**Not here yet.** The released pipeline also ships a prompt-expansion LoRA for Qwen3-VL
("magic prompt"), a reference-snapback postprocess that restores pixels an edit did not
change, and a caption verifier. None of them is part of the denoiser, and none of them is
portable yet.

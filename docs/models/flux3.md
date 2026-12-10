# Flux.3

**Newest Flux. Built to edit.**

Flux.3 is Black Forest Labs' third-generation Flux, released as a distilled
editing model: hand it one or more reference images plus an instruction and it
returns the edited image, leaving the parts you didn't mention alone. Plain
text-to-image works too. The released checkpoint is the small variant (5.5B
parameters).

- Text-to-image **and editing** (one or more reference images + instruction)
- Built-in defaults: **16 steps, guidance 1.0, euler** (CFG off)
- Any size you ask for, rounded up to a multiple of 16 px
- **int8-convrot** checkpoint (5.8 GB) — the only build an ungated mirror carries; the
  ~11 GB bf16 original is behind a login

> Commands below assume a dev checkout (`./thenoise.sh`, `.venv/bin/python`).
> On a [portable bundle](../setup.md) use `./bin/thenoise` and
> `./bin/python3` instead.

## Specs

| Spec | Data |
|---|---|
| Architecture | Distilled flow-map DiT, dim 3072 (Flux.2 packed 128-ch latent) |
| Checkpoint size | 5.8 GB int8-convrot · ~11 GB bf16 |
| VAE | Flux.2 VAE (shared with Flux.2 Klein) |
| Text encoder | Qwen3-VL 4B, int8-convrot (4.9 GB) |
| Editing | ✓ |
| KV cache | — |
| Default settings | 1024×1024, 16 steps, guidance 1.0, euler |


## Lemonade recipes

Ready-made [Lemonade](https://lemonade-server.ai/docs/dev/backends-reference/#backends)
recipes for this model - each pins the checkpoints and the generation defaults:

- [Flux-3-Klein-INT8.json](../../recipes/flux3/Flux-3-Klein-INT8.json) - INT8-ConvRot, 16 steps


## Performance (Strix Halo)

INT8-ConvRot, Distilled, 768x1024:

- Generate @ 15 steps : **~13.2 s**
- Edit @ 15 steps: ~34.4 s

## Examples

*Generated — 15 steps:*

<img width="45%" alt="thenoise_746810373" src="https://github.com/user-attachments/assets/c3e5c156-e39d-46b0-9185-749c3e3d156e" />
<img width="45%" alt="thenoise_3562505688" src="https://github.com/user-attachments/assets/dbd8e900-d81c-4a04-8a8d-edbcedb93d39" />


*Edited — 15 steps:*

| Before | After | Prompt |
|---|---|---|
| <img width="100%" alt="thenoise_3562505688" src="https://github.com/user-attachments/assets/c09754e6-4c62-448e-97f0-fd02135e1d95" /> | <img width="100%" alt="thenoise_edit_3595287382" src="https://github.com/user-attachments/assets/4a1e7d48-b4b4-478b-8cae-63058c3f6af0" /> | Paint the sketch with colors |
| <img width="100%" alt="thenoise_3562505688" src="https://github.com/user-attachments/assets/c09754e6-4c62-448e-97f0-fd02135e1d95" /> | <img width="100%" alt="thenoise_edit_3868697548" src="https://github.com/user-attachments/assets/1de31e7f-d92f-4f7c-9f1b-df004dd94d2d" /> | Make this photo realistic |
 | <img width="100%" alt="thenoise_3562505688" src="https://github.com/user-attachments/assets/c09754e6-4c62-448e-97f0-fd02135e1d95" /> | <img width="1536" height="2048" alt="thenoise_edit_4248353269" src="https://github.com/user-attachments/assets/67e9f5c6-ef0e-4d85-8dad-13c56db86254" /> | Write in diagonal on top "Rome, 2026" in hand-writing font. Make image colorful. |
 | <img height="500px" alt="canny (1)" src="https://github.com/user-attachments/assets/df15814c-c658-4cb0-988d-31b14646dbf4" /> |<img width="100%" alt="thenoise_edit_3125724563" src="https://github.com/user-attachments/assets/7a61753e-8e4c-439e-9b9f-d27cdcc36b62" /> | A watercolor sketch illustration of a small street in one of Mediterranean cities. Use image 1 for background. |

## Download

```bash
./thenoise.sh models download Flux-3-Klein-INT8
```

## Usage

Generate:

```bash
./thenoise.sh generate \
  --recipe Flux-3-Klein-INT8 \
  --prompt "a red panda drinking tea in a bamboo forest" \
  --out panda.png
```

Edit — `--image` is repeatable and each image becomes a reference the model can
look at. The **first** image sets the output size unless you pass `--width`/`--height`:

```bash
./thenoise.sh edit \
  --recipe Flux-3-Klein-INT8 \
  --image panda.png \
  --prompt "put the panda on a bar stool, keep its pose and fur exactly as they are" \
  --out panda_edited.png
```

Serve over HTTP with the web UI (open <http://localhost:8000/>) — the Edit tab
appears because this model supports editing:

```bash
./thenoise.sh serve \
  --recipe Flux-3-Klein-INT8 \
  --host 127.0.0.1 --port 8000
```

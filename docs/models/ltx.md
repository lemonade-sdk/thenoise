# LTX 2.3 and LTX 2.5

Audiovisual video: picture and sound from one run, from a prompt, a first frame, or the
two frames a clip runs between.

| | LTX 2.3 Distilled 1.1 | LTX 2.5 Distilled |
|---|---|---|
| Modes | text-to-video, image-to-video, first-and-last-frame | the same |
| Transformer | 22 B distilled, video and audio in one pack | the same |
| Codec | 128-channel video at 32× spatial / 8× temporal, plus an audio codec and vocoder | the same |
| Text encoder | Gemma 3 12B, connector weights separate | Gemma 4 12B, projections inside |
| Defaults | 768×512, 33 frames, 24 FPS, 8 steps, CFG 1.0, Euler, WebM — and 1536×1024 in the file once `--upscale` runs the release's 2× pass | the same |

Output is MP4/H.264 or WebM/VP9 on an **`8n+1`** frame grid; sound is AAC in `mp4` and
Opus in `webm`. `--width`/`--height` is where the DiT samples, rounded down to multiples of
**32 px**; the release's own recipe then doubles that canvas with its spatial upscaler and
cleans the result in three steps, so a 768×512 request asked to upscale writes 1536×1024.
The pass is the `--spatial-upscaler` checkpoint, so leaving it out (or loading a transformer
that carries no upsampler) leaves nothing to ask for: `/health` answers `upscale: false`.
Nothing runs it unprompted either way, and the run that skips it is upstream's single-stage
draft — the whole schedule at the canvas you named. The knobs are the ordinary
[`--upscale` / `--refine-*`](../cli.md#upscaling) ones.

> Commands below assume a dev checkout (`./thenoise.sh`, `.venv/bin/python`). On a
> [portable bundle](../setup.md) use `./bin/thenoise` and `./bin/python3` instead.

## Lemonade recipes

Ready-made [Lemonade](https://lemonade-server.ai/docs/dev/backends-reference/#backends)
recipes for these models - each pins the checkpoints and the generation defaults:

- [LTX-2.3-22B-Distilled-INT8.json](../../recipes/ltx2.3/LTX-2.3-22B-Distilled-INT8.json) - INT8-ConvRot DiT and Gemma 3, 8 steps
- [LTX-2.3-22B-Distilled.json](../../recipes/ltx2.3/LTX-2.3-22B-Distilled.json) - BF16 DiT, which carries both codecs and the text projections, 8 steps
- [LTX-2.5-22B-Distilled-INT8.json](../../recipes/ltx2.5/LTX-2.5-22B-Distilled-INT8.json) - INT8-ConvRot DiT and Gemma 4, 8 steps
- [LTX-2.5-22B-Distilled.json](../../recipes/ltx2.5/LTX-2.5-22B-Distilled.json) - BF16 DiT and Gemma 4, 8 steps

The size a recipe pins is where the DiT samples; the pass, when a run asks for it, works
from there.

## Performance (Strix Halo)

INT8-ConvRot, @ 8 steps, CFG 1:

- Generate 832×480, 5s clip: **~42.3 s**
- Generate 1344×768, 5s clip: **~120.2 s**

## Examples

*Generated:*

[I2V](https://github.com/user-attachments/assets/3d705c15-0f7b-4952-b0ba-ba083cab8c3f)

[T2V](https://github.com/user-attachments/assets/a37ed7af-3ada-43b4-ae79-6e9388fbd00d)

## Download

```bash
./thenoise.sh models download LTX-2.3-22B-Distilled-INT8   # 43 GB
./thenoise.sh models download LTX-2.5-22B-Distilled-INT8   # 40 GB
```

## Usage

Serve LTX 2.3 (int8-convrot) over HTTP with the web UI (open <http://localhost:8000/>):

```bash
./thenoise.sh serve \
  --recipe LTX-2.3-22B-Distilled-INT8 \
  --port 8000
```

The 2.3 BF16 release carries both codecs, the vocoder and the projections inside the
transformer, so three flags name it all:

```bash
./thenoise.sh serve \
  --recipe LTX-2.3-22B-Distilled \
  --port 8000
```

LTX 2.5 ships every part apart, and its Gemma carries the text projections — passing
`--text-projection` is refused:

```bash
./thenoise.sh serve \
  --recipe LTX-2.5-22B-Distilled-INT8 \
  --port 8000
```

Generate one clip:

```bash
./thenoise.sh video \
  --recipe LTX-2.3-22B-Distilled-INT8 \
  --prompt "A fox moving through snow with footsteps" \
  --width 768 --height 512 --frames 33 --fps 24 --steps 8 --upscale --out fox.mp4
```

This writes a 1536×1024 clip: the canvas above doubled by the release's spatial net, and
cleaned on the way to the codec. Without `--upscale` the same command writes 768×512.

`--image start.png` starts the clip on a picture — with no `--width`/`--height`, its aspect
ratio sizes the clip — and `--end-image end.png` pins the far end too, the prompt then being
the change between the two. Neither release is an FLF2V build and none is needed: a pinned
frame is written at timestep zero and never denoised, and the clip ends on your image rather
than on your file. Over HTTP those frames go in `image` and `end_image` as base64 of the
file bytes, and a queued render is `POST /jobs/video`.

For every flag (size, frames, fps, steps, seed, LoRAs), see the
[CLI reference](../cli.md) and the [HTTP API reference](../api.md).

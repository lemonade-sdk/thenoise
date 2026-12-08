# MiniMax-H3 Video

Video with synchronized sound, from a prompt, a first frame, or the two frames a clip runs
between. Picture and sound come out of the same run, not stitched afterwards.

| | fl2va | ref2va |
|---|---|---|
| Modes | text-to-video, image-to-video, first-and-last-frame | the same, plus [references](#references) |
| Transformer | pruned ~20 B trunk, both streams in one pack | the same trunk, with room for references |
| Codec | 24-channel video at 16× spatial / 4× temporal; 32-channel stereo sound at 40 latent frames a second, vocoded at 32 kHz | the same |
| Text encoder | Qwen3-VL-32B, int8-convrot | the same |
| Defaults | 1344×768, 124 frames at 24 FPS, 20 steps, CFG 1.0, Euler, flow shift 12 | the same |

Output is MP4/H.264 or WebM/VP9. Sound is AAC in `mp4` and Opus in `webm`, cut or padded
to the clip's length.

> Commands below assume a dev checkout (`./thenoise.sh`, `.venv/bin/python`). On a
> [portable bundle](../setup.md) use `./bin/thenoise` and `./bin/python3` instead.

## Lemonade recipes

Ready-made [Lemonade](https://lemonade-server.ai/docs/dev/backends-reference/#backends)
recipes for this model - each pins the checkpoints and the generation defaults:

- [H3-Video-INT8.json](../../recipes/h3video/H3-Video-INT8.json) - fl2va INT8-ConvRot DiT, 20 steps
- [H3-Video.json](../../recipes/h3video/H3-Video.json) - fl2va BF16 DiT, 20 steps
- [H3-Video-Ref2V-INT8.json](../../recipes/h3video/H3-Video-Ref2V-INT8.json) - ref2va INT8-ConvRot DiT, which also takes references
- [H3-Video-Ref2V.json](../../recipes/h3video/H3-Video-Ref2V.json) - ref2va BF16 DiT
- [H3-Video-Turbo-INT8.json](../../recipes/h3video/H3-Video-Turbo-INT8.json) - TurboH3 distill, turbo merged in, INT8-ConvRot, 4 steps
- [H3-Video-Ref2V-Turbo-INT8.json](../../recipes/h3video/H3-Video-Ref2V-Turbo-INT8.json) - the same with the ref2va weight delta fused in, so one file also takes references, 4 steps
- [H3-Video-Upscale-INT8.json](../../recipes/h3video/H3-Video-Upscale-INT8.json) - the INT8 DiT with the trained [latent resizer](#latent-upscale) beside it
- [H3-Video-Upscale.json](../../recipes/h3video/H3-Video-Upscale.json) - the BF16 DiT with it

## Performance (Strix Halo)

BF16 + [6-steps Pika LoRA](https://huggingface.co/Kijai/MiniMax-H3_comfy/tree/main/loras/Pika), @ 6 steps, CFG 1:

- Generate 832x480, 5s clip: **~194.5 s**
- Generate 1344x768, 5s clip: **~565.8 s**

## Examples

*Generated:*

[T2V](https://github.com/user-attachments/assets/d3a402d3-ee3f-457b-9443-d3f47d84e027)

[I2V](https://github.com/user-attachments/assets/d4f80eba-bbac-4834-88ee-65876d5f0fc8)

[Ref2V](https://github.com/user-attachments/assets/50be8696-6a77-41f1-9484-b975ab1a3062)


## Frames and canvas

The codec runs 17 pixel frames per latent group, so a clip is `17k` frames or
`17k + 1, 5, 9, 13`: `17, 18, 22, … 34, 35, 39 … 124 …`. `--frames` rounds up to that
ladder, `--duration` takes the nearest rung; 124 frames at 24 fps are 5.17 seconds. Width
and height round **down** to multiples of 32, and beyond the trained 1344×768 area runs but
logs a warning. The picture half of that latent can then be grown by the release's own
resizer, [Latent upscale](#latent-upscale); the pixel-domain upscalers (`--upscaler-dir`)
work on any model's output.

## Download

```bash
./thenoise.sh models download H3-Video-INT8      # 54 GB, 73 GB in bf16
```

The 768p turbo LoRAs are not a recipe — a LoRA is one more file laid on top of a
checkpoint, not one it resolves. They are fetched by name, and
[Turbo LoRAs](#turbo-loras) says what to put them on:

```bash
TURBO=lightx2v/Minimax-h3-Turbo
./thenoise.sh models download lora $TURBO:minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors --as h3-turbo-4step
./thenoise.sh models download lora $TURBO:minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors  --as h3-turbo-8step
```

## Usage

Serve over HTTP with the web UI (open <http://localhost:8000/>). Both codecs are required.

```bash
./thenoise.sh serve \
  --recipe H3-Video-INT8 \
  --port 8000
```

Generate one clip:

```bash
./thenoise.sh video \
  --recipe H3-Video-INT8 \
  --prompt "a lighthouse sweeping over dark water, waves breaking, the beam humming" \
  --width 1344 --height 768 --frames 124 --fps 24 --steps 20 --out lighthouse.mp4
```

`--image start.png` starts the clip on a picture and `--end-image end.png` pins the far end
too. Neither is pasted into the output — each enters as conditioning at a fixed timestep,
which is what makes a last frame possible in a checkpoint that was never an FLF2V build.
With no `--width`/`--height`, the first frame's aspect ratio sizes the clip. Over HTTP the
two frames go in `image` and `end_image` as base64 of the file bytes, and a queued render
is `POST /jobs/video`.

### Latent upscale

A resizer trained for these latents — Apache-2.0 weights, not part of MiniMax's own drop —
takes the sampled latent to 2× its canvas, and the recipe it ships with then cleans the
result: four Euler steps down from σ=0.20, drawn on the run's own seed. It is a checkpoint
of its own (`--spatial-upscaler`), so a load that did not fetch it has no pass to offer and
`/health` answers `upscale: false`; and it runs only when asked, since 364 MB of weights and
a second canvas are not something a run discovers on its own.

```bash
./thenoise.sh video \
  --recipe H3-Video-Upscale-INT8 \
  --prompt "a lighthouse sweeping over dark water, waves breaking" \
  --width 832 --height 480 --frames 124 --upscale --out lighthouse_2x.mp4
```

The recipe above names the file; `--upscale` runs the pass, and 832×480 becomes 1664×960 in
the file. `--refine-steps` and `--refine-denoise` reshape the cleaning as
[elsewhere](../cli.md#upscaling).

Only the picture is resampled. The sound rides the pass untouched, and the cleaning holds it
still: the trunk is told that stream is already clean and its answer for those rows is
dropped. The audio runs the shorter of the two ladders, so it is at the end of its own by
the time the video reaches zero, and re-noising it would hand the trunk a sound it was never
told to rebuild.

### References

`ref2va` also takes pictures the clip should look like without being frames of it, so
`--image` and `--reference` answer different questions and can be combined. The downloader
fetches `fl2va` only, so the `--dit` below is a
[`ref2va` checkpoint](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/diffusion_models)
you fetched yourself; its name is the fl2va one with `fl2va` swapped.

```bash
./thenoise.sh video \
  --recipe H3-Video-Ref2V-INT8 \
  --prompt "<Picture 1> trotting through a garden, late afternoon" \
  --reference dog.png --width 1344 --height 768 --frames 124 --out dog.mp4
```

Name them in the prompt — `<Picture 1>`, `<Picture 2>` — in the order sent. `--reference
path@FRAME` (or `{"media": ..., "frame": n}` over HTTP) pins one to that frame of the clip,
negative counting back from the last, making it an anchor rather than a resemblance.

A reference is **resized and never cropped**: it keeps its own shape and packs on a grid of
its own ahead of the clip, the canvas capping only its area. A keyframe is different — it
*is* a frame of the clip, so it is cover-cropped to it. Name no size and the first
reference's aspect sizes the run. Every other video model refuses references outright;
`GET /health` says whether the loaded one answers `ref2v`.

### Turbo LoRAs

Both 768p turbos fetched above — 4-step v1.3 and 8-step v1.1 — are distilled at
**flow shift 6**, not the release's 12, and say so nowhere in the file:

```bash
./thenoise.sh video \
  --recipe H3-Video-INT8 \
  --lora h3-turbo-4step \
  --prompt "a courier bike cutting through wet neon streets, tyres hissing" \
  --width 1344 --height 768 --frames 124 --steps 4 --flow-shift 6
```

The sound keeps its own shift of 3.0 in every release and turbo: `--flow-shift` moves the
video schedule and the audio's carry follows. The newer 8-step v1.2 is not offered — it
carries 51 `adaln_proj.linear` targets 2688 wide, the *unpruned* trunk's width, so a pruned
checkpoint has nothing for them to attach to.

## Notes

`--attention optimized` runs attention through the block-sparse kernel where
`comfy_kitchen` compiled it — 4.6x on the attention call at the release's own shape
(gfx1151, bf16, tau 1.3). `auto`, the default, routes only clips long enough for it to pay,
`full` never does; a box without the kernel does not answer `optimized` at all.

The unpruned checkpoints and the `sol` codec are refused rather than half-supported: the
first condition each block from a 2688-wide timestep embedding, the second's decoder is a
different tree from the one implemented here.

For every flag (size, frames, fps, steps, seed, references, LoRAs, attention), see the
[CLI reference](../cli.md) and the [HTTP API reference](../api.md).

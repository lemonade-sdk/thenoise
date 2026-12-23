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

### Continuing a clip

H3 holds a carried head the way the architecture was trained to hold conditioned
rows — nothing extra to load — and it is the one model whose chains carry **sound**
as well as picture. Play the roles (`--chain first`, then `mid`, ending `last`;
[continuation](../api.md#continuing-a-clip)): the first clip is a normal render that
leaves a hand-off, and every later one reads it with `--continue-from` instead of
sending pictures.

The continuation packs the head *inside* the clip's own spans: the head's latent
frames are the clip's first frames, labelled conditioned and never denoised —
copied, not redrawn — and their rope coordinates are the ones the clip would have
had anyway. The sound is a window that **ends at the join** and reaches backwards,
placed on this clip's own timeline: the model hears the parent's audio leading in
and regenerates from it, which is why the soundtrack keeps its groove across the
seam instead of covering it again. Defaults: a head of seven latent frames, a
sound window of thirty audio latents, and every link that hands the chain on gives
up its last frame cycle (seventeen frames) at delivery — the model winds motion
down there, and the next link continues from before it. `--carry-frames` and
`--carry-sound` say otherwise; the windows snap up to whole latent frames and
whole audio latents, the sound window cannot reach before the clip's own time
zero — the head's span is all the past the child hosts, thirty is under that cap
and larger asks are cut to it — and the canvas and tempo belong to the chain.

```bash
./thenoise.sh video --recipe H3-Video-INT8 \
  --prompt "a courier bike pulling up at a neon-lit gate, rain on pavement, distant city hum" \
  --chain first --out gate1.mp4
./thenoise.sh video --recipe H3-Video-INT8 \
  --continue-from gate1.chain.safetensors --chain last \
  --prompt "the gate rolls open and the rider rolls in, the rain and city hum carrying on" \
  --out gate2.mp4
```

Prompt the sound the way you prompt the picture: the bed the link hears is
thirty latents of it, but a prompt that names it — rain, a beat, a room tone —
is what gives the regenerated soundtrack a direction to stay coherent across
links, and neither link should end mid-utterance; end on a held sound or a rest.

Each link may also bring its own `--reference` pictures, clips and sounds: they
pack ahead of the clip's timeline, so a link can be told to look at something new
while the head holds the opening. The opening frames belong to the parent: an
opening `--image` — or any reference anchored inside the head — is refused, and
an `--end-image` closes only a chain that ends, on `--chain last`. References
never enter the hand-off itself: they shape their own link, and ride onward as
content.

Chain runs skip the coarse-to-fine move and refuse the cleaning pass: both
resample latents, and the head is a promise of exact ones. A hard handover can pop
on noisy sound (water, wind) — there is no release knob yet; ask for less
`--carry-sound` and see, or take the join at a natural transition.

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


The unpruned checkpoint is not supported.

For every flag (size, frames, fps, steps, seed, references, LoRAs, optimizations), see the
[CLI reference](../cli.md) and the [HTTP API reference](../api.md).

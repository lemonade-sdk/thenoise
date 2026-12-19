# CLI

TheNoise's command-line interface. The model type is **auto-detected** from the
DiT checkpoint.

> Commands assume a dev checkout (`.venv/bin/python`, `./thenoise.sh`). On a
> [portable bundle](setup.md) use `./bin/thenoise` and `./bin/python3` instead.

## Operation modes

| Command | What it does | Model needed |
|---|---|---|
| `generate` | Generate one image from a text prompt | yes |
| `edit` | Edit an image from an instruction (image + prompt → edited image) | model that takes a reference |
| `video` | Generate one clip (text, or an image to start from) | video model |
| `mesh` | Reconstruct the shape in a picture (`.glb` / `.obj` / `.stl`) | mesh model |
| `upscale` | Pixel-upscale an existing image | no (upscaler only) |
| `controlmap` | Extract a control map (canny / depth / pose) from an image | no |
| `serve` | Serve a model over HTTP: JSON API + web UI at <http://localhost:8000/> | yes (lazily) |
| `models` | List the recipes and the pools, say which of their files are on disk, fetch what is missing, put it back | no |

## Shared flags (`serve`, `generate`, `edit`, `video`, `mesh`)

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--dit` | — | — | Path to the DiT checkpoint (`.safetensors`) |
| `--vae` |— | — | Path to the VAE checkpoint (`.safetensors`) |
| `--text-encoder` | — | — | Path to the text encoder checkpoint (`.safetensors`) |
| `--lora-dir` | no | `<store>/thenoise/loras` | Directory containing LoRA `.safetensors` files |
| `--device` | no | `cuda` | Inference device (ROCm aliases `cuda` → `hip`) |
| `--optimizations` | `generate` / `edit` / `video` / `mesh` | the model's defaults | Comma-separated list of the lossy accelerations this run permits; see [Optimizations](#optimizations) |
| `--devices` | no | — | `serve` / `generate` / `edit` / `video` / `mesh`: stack several GPUs for one model, e.g. `cuda:0,cuda:1`; see [Several GPUs](#several-gpus-for-one-model) |
| `--place` | no | — | With `--devices`: where each component goes, e.g. `dit=split,text_encoder=cuda:1` |

`serve` requires only `--dit`. Any further checkpoint is determined by the loaded
model, and named by flag if it is missing.

`<store>` in these pages is the directory `--store-dir` names, or `$HF_HUB_CACHE` when no
`--store-dir` is given.

## Optimizations

`--optimizations` is a permission, not a switch: a run lists the lossy
accelerations it permits, and the engine takes one only where the model ships
it, the hardware answers for it, and the step says it pays. Omitting the flag
permits the model's own defaults; `none` computes everything exactly.

| Name | What it trades |
|---|---|
| `int8_attention` | attention in INT8 on the heads where SDPA serves it badly |
| `sparse_attention` | block-sparse attention: every query scores the blocks it is likely to answer, per the family's own recipe, under a floor that densifies small or awkward grids |
| `kv_cache` | attention K/V computed once and reused while it is step-invariant, refilled where it drifts |
| `coarse_phase` | the early, high-noise steps run on a smaller grid, and the walk resamples up as the schedule descends |

The coarse phase plans itself from two things the model carries: a spectrum
fitted on its own codec (how much high-frequency energy a resample throws
away) and the run's schedule. A step's plan holds as long as the denoising
still ahead covers the error the resample introduced — which is most expensive
at high sigma and shrinks from there — so the first steps run small, the last
steps are native, and the picture is finished at the resolution asked for.
The plan follows from the schedule alone; the noise a move adds back is drawn
from the run's seed, so a coarse run reproduces like a dense one. It composes
with pixel-upscaling and with conditioning: an image model builds its
reference tokens at their own resolution throughout, and a video model's
pinned frames travel with the walk, re-scaled from the encoded originals at
every move.

`int8_attention` is the default everywhere it serves, and the models validated
with `sparse_attention` or `kv_cache` carry those as defaults too. The coarse
phase is default on wherever it has been fitted and validated — the image
models that carry it, and the video models h3 and Wan (Wan's 5B release keeps
it an offer: its codec has no measurement of its own, so it borrows a law and
runs the phase only when asked). Ideogram 4.6 offers a `sparse_attention` whose
keep fraction comes from that same fitted law rather than a fixed ratio; it is
on offer pending grading, not default. `/health`'s
`optimizations_supported` and `optimizations_default` answer for the model
actually loaded, and a name a model does not ship is simply never taken.

## Recipes: named checkpoints

A recipe (`.json`, in [`recipes/`](../recipes/)) says which files make one model, so a
model can be loaded by name instead of by three paths:

```bash
./thenoise.sh serve --recipe Anima-Turbo
./thenoise.sh generate --recipe Anima-Turbo --prompt "a lighthouse at dawn"
```

| Flag | Description |
|---|---|
| `--recipe NAME` | the model a recipe names: as `models list` shows it (`Anima-Turbo`), as the file writes it (`user.Anima-Turbo`), or the recipe file's own name |
| `--recipe-dir DIR` | where to look for recipes, repeatable; searched in order, **before** the recipes shipped with TheNoise, so one of yours replaces a shipped recipe of the same name |
| `--store-dir DIR` | the checkpoint store, where the files a recipe names are looked for (default: `$HF_HUB_CACHE`, else `$HF_HOME/hub`) |

A `model_name` may carry a namespace — `user.`, `builtin.`, `extra.` — which says who
provided a model and nothing about loading it. Those three are left off a listing and may
be left off the command line; any other word before a dot is part of the name. Two
recipes answering to one bare name name neither, and the refusal lists both in full.

Each checkpoint a recipe names is either `org/repo:path/inside/it` — looked for in the store — or a file path,
used as it is. Nothing is downloaded: a file that is not there is reported, with the
repository and path it would have to come from.

A path flag overrides the recipe's choice for that one role, so a recipe can be loaded
with a different checkpoint on top:

```bash
./thenoise.sh serve --recipe Krea-2-Turbo --dit /models/experiments/krea2_int8.safetensors
```

To see what is available and what is missing:

```bash
./thenoise.sh models list            # every recipe, and whether all its files are here
./thenoise.sh models show Anima-Turbo
./thenoise.sh models show Anima-Turbo --json
```

And to fetch what one needs:

```bash
./thenoise.sh models download Anima-Turbo              # the plan, then the transfer
./thenoise.sh models download Anima-Turbo --dry-run    # sizes and free space, nothing written
```

And to give the disk back. The files a recipe names are unlinked; the recipe stays, since
it is configuration and not a download, and the listing goes back to reading the disk:

```bash
./thenoise.sh models rm Anima-Turbo-1.2-INT8 --dry-run          # what would go, and the bytes
./thenoise.sh models rm Anima-Turbo-1.2-INT8 --keep vae         # the VAE stays for the others
```

Nothing else is consulted: if another recipe names the same file it goes too, and the
line after says which recipe that leaves reading as `incomplete` — `models download`
fetches it again. Bytes a second revision of a repository also points at are left, and
counted as left. A checkpoint the recipe names as a path is somebody's file and is left
to them, and a store that cannot be written refuses the whole command rather than
reporting a deletion that did not happen.

A download goes to the store as a Hugging Face cache — the directory `hf download` and
Lemonade write — so a file either tool fetched is found by the other, and what is already
there is never fetched again. A licence not accepted, a repository gone, a store offline
and short, a disk with no room: refused **before** anything is written, naming the file and
the store. `Ctrl-C` mid-transfer leaves the store usable and the rest as a `.incomplete`
scratch file, which is not a checkpoint.

A recipe's `recipe_options` (`steps`, `cfg_scale`, `fps`, …) are reported by
`GET /health` for a client to prefill a form with, and are  not applied to a
request.

The store is the Hugging Face hub cache that `hf download` and
[Lemonade Server](lemonade.md) write: a model either tool fetched is the other's, with
nothing copied. Mount it read-only — `--store-dir`, or a container volume — and a
model still loads and lists, because both only read; the two commands that write,
`download` and `rm`, refuse with the store named.

## Pools: control maps, upscalers, LoRAs

Control maps and pixel upscalers are used by whichever model is loaded, and what one *is*
is read off the file — a control map from its `config.json`, an upscaler from its header.
They live under the store in a **pool**, and are fetched by entry rather than by model:

```bash
./thenoise.sh models pools                                      # every pool, and which entries are here
./thenoise.sh models download controlmaps                       # its default entries
./thenoise.sh models download controlmaps --variant pose-r50vd
./thenoise.sh models download upscalers --dry-run
./thenoise.sh models rm controlmaps --variant small             # the bytes back
```

| Pool | Entries (`--variant`) | Lands in |
|---|---|---|
| `controlmaps` | `small` (default), `base`, `large`, `pose`, `pose-r50vd` | `<store>/thenoise/controlmaps/<checkpoint>/` |
| `upscalers` | `2x-real-esrgan-plus`, `4x-real-esrgan-plus` (both default), `4x-lsdir-v1`, `4x-nmkd-siax-cx-200k`, `4x-remacri` | `<store>/thenoise/upscalers/esrgan/` |
| `loras` | none shipped — one file at a time, [below](#a-lora) | `<store>/thenoise/loras/` |

With no `--variant` a download takes every default entry — for control maps, the small
depth model and both of pose's checkpoints, since pose is two checkpoints and half of it
offers no pose map. `--variant all` takes the pool entire.

[`pools/`](../pools/) says where each entry's files come from, and `models show controlmaps`
prints it. Files you add by hand are read the same way, and are never fetched or deleted by a pool
command: `rm` takes back only what a manifest names, and `models pools` lists the rest
separately. `--controlmap-dir` and `--upscaler-dir` point a pool elsewhere, which leaves it
to fill by hand.

### A LoRA

A LoRA is one file that one person wants, so there is no entry to pick: say which
repository, and which file of it.

```bash
./thenoise.sh models download lora lightx2v/Minimax-h3-Turbo:minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors
./thenoise.sh models download lora https://huggingface.co/org/repo/resolve/main/loras/style.safetensors --as sketch
./thenoise.sh models rm lora sketch
```

What it ends with is the name `--lora` takes afterwards: the file's own name inside the pool,
without the suffix. `--as` chooses that name, `--into` gives a model's LoRAs a folder of
their own (`--into h3`, then `--lora h3/sketch`). A repository holding one `.safetensors`
needs no path; one holding several is refused with the files to choose between, because a
LoRA picked by guess is a style nobody asked for. What arrives is an ordinary file in the
pool — the same as one copied off Civitai, which is why `models rm lora` takes back either
and says which file it removed.

A URL naming a revision — `/resolve/refs%2Fpr%2F7/…`, a tag, a commit — fetches that
revision and says so in its plan. The pool knows a file by its name, so two revisions of one
filename need two names: `--as`, or a folder each.

## Serve a model over HTTP

```bash
./thenoise.sh serve \
  --recipe Krea-2-Turbo \
  --host 127.0.0.1 --port 8000
```

Then open <http://localhost:8000/> for the web UI. Full endpoint reference:
[HTTP API](api.md).

| Flag | Default | Description |
|------|---------|-------------|
| `--dit-low` | — | Low-noise DiT of a two-expert model, e.g. Wan 2.2 A14B; `--dit` then selects the high-noise expert |
| `--audio-vae` | — | Audio VAE and vocoder checkpoint, for a release that ships them apart from the transformer |
| `--spatial-upscaler` | — | Spatial latent upscaler checkpoint, for a release that ships it apart: LTX's net, H3 video's trained resizer. Where a model's pass is this checkpoint, leaving it out leaves the model without a pass |
| `--text-projection` | — | Text projection checkpoint, for a release that packs it apart from the transformer |
| `--host` | `127.0.0.1` | Bind host |
| `--port` | `8000` | Bind port |
| `--upscaler-dir` | `<store>/thenoise/upscalers` | Directory containing pixel upscaler `.safetensors` files (e.g. Real-ESRGAN); selected per-request via `pixel_upscaler` |
| `--controlmap-dir` | `<store>/thenoise/controlmaps` | Directory of control-map checkpoints; each subdirectory's `config.json` declares the kind it implements |
| `--cache-dir` | `~/.cache/thenoise` | Where generated files are kept; queued jobs' images and clips land in `<cache-dir>/jobs` |

## Generate a single image

```bash
./thenoise.sh generate \
  --dit ./models/anima/split_files/diffusion_models/anima-turbo-v1.0.safetensors \
  --vae ./models/anima/split_files/vae/qwen_image_vae.safetensors \
  --text-encoder ./models/anima/split_files/text_encoders/qwen_3_06b_base.safetensors \
  --prompt "a fox walking in the snow" --steps 8 --guidance-scale 1 \
  --out /tmp/fox.png
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--prompt` | yes | — | Text prompt |
| `--negative-prompt` | no | `""` | Negative prompt |
| `--width` | no | model default | Output width (omit for auto) |
| `--height` | no | model default | Output height (omit for auto) |
| `--steps` | no | model default | Denoising steps |
| `--sigmas` | no | the model's schedule | The ladder to walk instead: comma-separated decreasing noise levels, `1.0` pure noise to `0.0` clean (implied), e.g. `1.0,0.8,0.5`. One step per interval, so it settles the length and `--steps` is beside it — sending both runs the grid and logs a warning (see [Custom sigmas](api.md#custom-sigmas)) |
| `--flow-shift` | no | model default | The model's ladder walked at this bend instead; refused beside `--sigmas` (see [Ladder shifts](api.md#ladder-shifts)) |
| `--guidance-scale` | no | model default | CFG scale (≤ 1.0 disables CFG) |
| `--seed` | no | random | Random seed |
| `--out` | no | `out.png` | Output file path; its extension answers the container |
| `--output-format` | no | `png` | Image container: `png` (lossless), `webp` or `avif` (lossy); `--out`'s extension answers when this is left out |
| `--lora` | no | — | LoRA to apply (repeatable, format: `file:weight`) |
| `--upscale` | no | the model's answer | Run the model's latent upscale pass: its own transform of the latent, then the low-strength refine that cleans it (see [Upscaling](#upscaling)) |
| `--no-upscale` | no | — | Decode what the DiT sampled rather than a pass's product (see [Upscaling](#upscaling)) |
| `--refine-steps` | no | the model's recipe | Solver steps the refine runs (`0` hands the grown latent to the codec undenoised). Asks for the latent pass |
| `--refine-denoise` | no | the model's recipe | How far the refine re-noises the grown latent, `0.0`–`1.0`. Asks for the latent pass |
| `--refine-sigmas` | no | the model's recipe | The cleaning's ladder written out, comma-separated down to an implied `0.0`: where it starts and how long it runs. Refused beside the two above. Asks for the latent pass |
| `--pixel-upscaler` | no | — | Full path to the pixel upscaler model (one-shot; e.g. a Real-ESRGAN `.safetensors`) |
| `--sampler` | no | model default | Solver: `er_sde`, `euler` or `unipc` |
| `--qwen-vae-enhance` | no | off | Nyquist notch post-filter (removes 2px grid artifacts) |
| `--saturation` | no | `0.0` | Colour saturation around neutral: -1.0 greyscales, 1.0 doubles (-1.0–1.0) |
| `--vibrance` | no | `0.0` | Saturation that lifts washed-out pixels and leaves vivid ones alone (-1.0–1.0) |
| `--temperature` | no | `0.0` | White balance: -1.0 cools to blue, 1.0 warms to amber (-1.0–1.0) |
| `--tint` | no | `0.0` | White balance across the green–magenta axis: -1.0 greens, 1.0 magentas (-1.0–1.0) |
| `--sharpening` | no | `0.0` | RCAS sharpening strength (0.0–1.0) |
| `--film-grain` | no | `0.0` | Film grain strength (0.0–10.0) |
| `--ref-method` | no | auto | How a reference is used for editing: `index`, `index_timestep_zero` (reference tokens conditioned at timestep zero, which is what makes the KV cache valid) or `vision` (the text encoder reads the picture instead of the VAE, so nothing is repainted). Auto = detected from the checkpoint, else the model's first listed method |

## Edit an image

Edits an existing image from an instruction (image + prompt → edited image).
Requires an editing-capable model and shares all generation flags with `generate`.
`--image` is repeatable. The **first** image sets the output size when
`--width`/`--height` are omitted: its own aspect ratio at about a megapixel.

A model whose only way with a picture is the text encoder — MOSS-Image — lists
`vision` and nothing else, so `edit` is how you show it one.

```bash
./thenoise.sh edit \
  --recipe Flux-2-Klein-4B \
  --image /tmp/fox.png \
  --prompt "a fox wearing a red scarf" --steps 4 --sampler euler \
  --out /tmp/fox_edited.png
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--image` | yes | — | Input image(s) to edit; repeatable for multiple reference images (first sets the output size) |
| `--out` | no | `out_edit.png` | Output file path; its extension answers the container |
| `--output-format` | no | `png` | Image container: `png` (lossless), `webp` or `avif` (lossy); `--out`'s extension answers when this is left out |

## Generate a single clip

Renders one clip and writes it to `--out`. Needs a video model — the ones
supported today are in the [video models](../README.md#video-models) list — and a
two-expert variant takes `--dit-low` beside `--dit`. A model that renders sound
takes the component flags above wherever its release ships those parts as their
own files.

```bash
./thenoise.sh video \
  --recipe Wan-2.2-TI2V-5B-Turbo \
  --prompt "a fox walking through snow" --frames 33 --steps 4 --guidance-scale 1 \
  --out /tmp/fox.mp4
```

Unlike `generate`, no flag of this one has a default: what each release ships is
the variant's to say, so a flag you leave out stays unset. The run logs the size,
frame count, frame rate, solver and seed it settled on before the first step, and
bars the solver's steps and the written frames as it goes.

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--prompt` | yes | — | Text prompt |
| `--negative-prompt` | no | model default | Negative prompt (not sent at all at CFG ≤ 1.0) |
| `--width` / `--height` | no | model default | Where the DiT samples, as the model rounds it; the file holds the latent pass's product. With `--image` and neither given, the image's aspect ratio decides |
| `--frames` | no | model default | Frames, rounded onto the model's temporal grid |
| `--duration` | no | — | Clip length in seconds, an alternative to `--frames` |
| `--fps` | no | model default | Frame rate, both of the clip and of the container |
| `--steps` | no | model default | Denoising steps |
| `--sigmas` | no | the model's schedule | The ladder to walk instead of the model's, as for `generate`, and refused beside `--flow-shift`, which asks the same question the other way (see [Custom sigmas](api.md#custom-sigmas)) |
| `--upscale` / `--no-upscale` | no | the model's answer | Run or decline the model's latent pass (see [Upscaling](#upscaling)). Nothing in the tree runs one unprompted, and a pass that is a checkpoint is offered only when that file was loaded |
| `--refine-steps` | no | the model's recipe | Solver steps the cleaning runs (`0` delivers the transform's output undenoised). Asks for the pass |
| `--refine-denoise` | no | the model's recipe | How far that cleaning re-noises the grown latent, `0.0`–`1.0`. Asks for the pass |
| `--refine-sigmas` | no | the model's recipe | That cleaning's ladder written out, `0.0` implied; refused beside the two above. Asks for the pass |
| `--guidance-scale` | no | model default | CFG; on a two-expert model, of the high-noise half |
| `--flow-shift` | no | model default | The model's ladder walked at this bend instead; a distilled LoRA wants the one it ships with (see [Ladder shifts](api.md#ladder-shifts)) |
| `--sampler` | no | model default | Denoising solver: `er_sde`, `euler` or `unipc` |
| `--seed` | no | random | Random seed |
| `--image` | no | — | image the clip starts on |
| `--end-image` | no | — | image the clip ends on; needs `--image`, and a model that can be told where a clip ends ([FLF2V](models/wan22.md#first-and-last-frame-flf2v)) |
| `--reference` | no | — | something for the clip to look like rather than a frame it starts or ends on; repeatable. A picture, a clip or a sound — the file is asked which. `path@FRAME` pins it to that frame instead, counted from the end when negative. Needs a model that answers `ref2v` ([references](models/h3-video.md#references)) |
| `--lora` | no | — | LoRA for the primary transformer; repeatable, `file:weight` |
| `--lora-low` | no | — | LoRA for the low-noise expert of a `--dit-low` model; a LoRA meant for the whole clip goes to both flags |
| `--output-format` | no | `mp4` | `mp4`, `webm` or `mkv` (FFV1 lossless, for editing); `--out`'s extension answers when this is left out |
| `--out` | no | `out.mp4` | Output clip path; with no extension, the container the clip was written in |

Waiting for a clip is the difference from the job API: queue the same render with
`POST /jobs/video` instead — see [HTTP API](api.md#video-generation).

## Generate a single shape

Reconstructs the surface in one picture and writes it to `--out` as `.glb`, `.obj` or
`.stl`. Needs a mesh model — [hunyuan3d-2.1](models/hunyuan3d-2.1.md) is the one supported today
— whose transformer, conditioner and codec live in one file, so `--dit` is the only path
flag.

```bash
./thenoise.sh mesh \
  --recipe Hunyuan3D-2.1-Shape \
  --image ./chair.png --out /tmp/chair.glb
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--image` | yes | — | The picture whose shape to reconstruct. Repeat it for the views of one object, which only a model with a multi-view tower accepts |
| `--latents` | no | model default | Latent tokens to denoise |
| `--steps`, `--guidance-scale`, `--sampler`, `--seed` | no | model default | Sampling parameters, as for `generate` |
| `--sigmas` | no | the model's schedule | The ladder to walk instead of the model's, as for `generate`: one step per interval, so it settles the length (see [Custom sigmas](api.md#custom-sigmas)) |
| `--flow-shift` | no | model default | The model's ladder walked at this bend instead; refused beside `--sigmas` (see [Ladder shifts](api.md#ladder-shifts)) |
| `--octree-resolution` | no | model default | Finest voxel grid the surface is cut from; the field that costs the time and memory |
| `--bounds` | no | model default | Half-width of the sampled volume, in latent units |
| `--mc-level` | no | model default (`1/512`) | The field value the surface is cut at |
| `--scale` | no | `1.0` | Multiply the written coordinates: a mesh carries no unit, so a print sizes itself here |
| `--floaters` | no | `0.0` | Throw away pieces spreading less than this fraction of the widest piece; `0` keeps everything |
| `--triangles` | no | `1.0` | Keep this fraction of the surface detail; less gives a smaller file and a coarser shape |
| `--smooth` | no | `0.0` | Ease out the roughness the cut leaves, on whatever the detail level left; corners are held, so a hard edge stays hard |
| `--lora` | no | — | LoRA for the shape transformer; repeatable, `file:weight` |
| `--output-format` | no | model default | `glb`, `obj` or `stl`; `--out`'s extension answers when this is left out |
| `--out` | no | `out.glb` | Output mesh path; with no extension, the container the mesh was written in |

Queue the same render with `POST /jobs/mesh` — see [HTTP API](api.md#mesh-generation).

## Upscale a single image

Pixel-upscales an existing image. Model-free - no `--dit`/`--vae`/
`--text-encoder` needed:

```bash
./thenoise.sh upscale \
  --pixel-upscaler esrgan/4x-remacri \
  --input /tmp/fox.png --upscale-factor 4 \
  --out /tmp/fox_4x.png
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--pixel-upscaler` | yes | — | Full path to the pixel upscaler model (e.g. a Real-ESRGAN `.safetensors`) |
| `--input` | yes | — | Input image to upscale |
| `--upscale-factor` | no | `0.0` | Upscale factor (`0.0` = the model's detected scale; must be in [1, that scale]; larger values are rejected) |
| `--out` | no | `out_upscaled.png` | Output image path |

## Control-map a control map

Extracts a conditioning map - Canny edges, a Depth-Anything-V2 depth map or an
openpose-style pose skeleton - from an existing image. Model-free.

```bash
./thenoise.sh controlmap \
  --input /tmp/photo.jpg --type canny --out /tmp/photo_canny.png
./thenoise.sh controlmap \
  --input /tmp/photo.jpg --type depth --out /tmp/photo_depth.png
./thenoise.sh controlmap \
  --input /tmp/photo.jpg --type pose --out /tmp/photo_pose.png
```

Depth needs its checkpoint and pose needs two (a keypoint model and a person detector):
see [Control-map extraction](controlmap.md#installing-and-downloading-what-each-kind-needs).

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--input` | yes* | — | Input image to extract from (*unless `--list`) |
| `--type` | yes* | — | Control map to extract; repeatable, each extra type writes its own `<out>_<type>.png` |
| `--model` | no | type default | Implementation to use for that type |
| `--controlmap-dir` | no | `<store>/thenoise/controlmaps` | Directory of control-map checkpoints (e.g. `./models/controlmaps`); each subdirectory's `config.json` declares the kind it implements |
| `--store-dir` | no | `$HF_HUB_CACHE` | The store the default pool is under |
| `--list` | no | — | List the available control-map types, and what a half-installed kind still needs, then exit |
| `--canny-low` | no | `100` | Canny low threshold, in Sobel magnitude units |
| `--canny-high` | no | `200` | Canny high threshold; weak edges connected to a strong one are kept |
| `--canny-thickness` | no | `1` | Rendered edge thickness in pixels |
| `--lineart-threshold` | no | `0.5` | Line-art: line intensity threshold, 0-1 |
| `--lineart-thickness` | no | `1` | Line-art: line thickness in pixels |
| `--softedge-threshold` | no | `0.2` | Soft-edge: where the gradient starts to count, 0-1 |
| `--softedge-blur` | no | `1.5` | Soft-edge: smoothing sigma in pixels, 0 = none |
| `--depth-invert` / `--no-depth-invert` | no | `false` | Depth: swap near/far (near is bright by default) |
| `--depth-colormap` | no | `gray` | Depth: `gray` or `turbo` (a vivid rainbow) |
| `--pose-detector` | no | first found | Pose: which RT-DETR checkpoint to crop people with |
| `--pose-threshold` | no | `0.5` | Pose: minimum detector score for a person to be in the map at all |
| `--pose-kp-threshold` | no | `0.3` | Pose: minimum confidence for a joint to be drawn |
| `--pose-line-width` | no | `4` | Pose: skeleton bone thickness in pixels |
| `--pose-radius` | no | `4` | Pose: radius of the joint dots |
| `--pose-background` | no | `black` | Pose: `black` or `green` (the canvas SD's original openpose map used) |
| `--out` | no | `out_control.png` | Output image path |

The `--<type>-<option>` flags, the `/controlmap` request fields and the web UI form all
come from the same declaration.

The map is white edges on black (`--type canny`), dark lines on white
(`--type lineart`), soft dark edges on white (`--type softedge`), a grey or turbo
rainbow depth field (`--type depth`) or a coloured skeleton (`--type pose`), at the
size of the image it was extracted from, so it can be paired with that image later. It
is written as a PNG with a `controlmap_data` text chunk recording the type, the model
and every option that differed from its default, alongside whatever metadata the input
already carried.

## Several GPUs for one model

`--devices` spreads one model over several GPUs, so a model larger than one card fits.
The first device is the primary: inputs, latents and the VAE live there.

```bash
thenoise generate --devices cuda:0,cuda:1 --dit ... --vae ... --text-encoder ... --prompt "..."
```

- By default every DiT is **split**: its blocks are dealt out so every device keeps the
  same free room — each device runs its own blocks' activations, the same size on each.
- The text encoder goes on the primary when it fits beside its share of the DiT (it
  stays managed there, so it leaves while the blocks run); otherwise whole on the device
  that keeps the most room; otherwise on `cpu`, which is much slower.
- The first of `--devices` is current for every request: a server thread starts on
  device 0 whatever `--devices` says first.
- `--place` overrides that per component: `split`, one of the `--devices`, or `cpu` for
  anything but a DiT, e.g. `--place dit=split,text_encoder=cuda:1`.
- `cuda:0@6` caps what a split puts on that device at 6 GiB. The primary also runs the
  VAE and the encoders, so cap it lower if a large decode or reference image runs out.
- List the largest device first: the text encoder then fits on the primary and leaves
  while the blocks run. Pinned on another device it keeps that room for good.
- A single `--devices` entry with no `--place` changes nothing.
- Only the hidden state crosses between devices at the boundaries of each device's blocks;
  tensors every block reads are copied once per step.
- GPUs only for a DiT: autocast is per device type, so blocks on `cpu` give a wrong image.
  `--devices` with `cpu` in it and `--place dit=cpu` are refused, as is `--place` without
  `--devices` or naming a device that is not in `--devices`.
- Unknown component names in `--place` are refused before loading.
- A split DiT does not support KV caching; a request naming `kv_cache` is refused.

## Upscaling

Between the DiT and the file on disk a run may make up to two **passes**: a *latent* pass,
which transforms the sampled latent before the decode and is then cleaned by a short,
low-strength **refine** denoise at the new size, and a *pixel* pass after the decode. The
latent pass runs in either medium; the pixel one is a still's tail for now. They combine.

```bash
./thenoise.sh generate \
  --dit ... --vae ... --text-encoder ... \
  --prompt "a fox walking in the snow" \
  --upscale \
  --out fox_2x.png
```

The gains are not asked for because they cannot be negotiated: a latent pass multiplies by
what its weights were trained for (2× for every pass in the tree today) and a pixel net by
the scale read off its own file. What `--upscale` means is therefore the same on every
model, and `--out` says in its own dimensions what actually ran — recorded in the PNG as
the list of passes, the canvas the DiT sampled, and the canvas delivered.

`--refine-steps` and `--refine-denoise` reshape the model's own cleaning recipe rather
than replacing it: the strength is a sigma (the one the cleaning starts from), so it means
the same thing whatever the model's schedule is shifted to, and `--refine-steps 0` hands
the transform's own output to the codec undenoised. Either one asks for the latent pass by
itself, so `--refine-denoise 0.08` is a lighter cleaning of the model's own 2×, not a
different amount of zoom.

`--refine-sigmas` replaces the recipe instead of reshaping it — the tail written out, `0.0`
implied — so it answers both of the questions the other two ask, and sending it with either is
refused.

Nothing in the tree runs a latent pass unprompted. Two of them are a checkpoint rather than
a weight inside the transformer — LTX's spatial net and H3 video's trained resizer — so they
are offered only when `--spatial-upscaler` was loaded, and `/health` says `upscale: false`
without it. A run that names neither the flag nor the file samples the canvas it asked for
and writes that one, which is the cheaper draft on every model.

`--upscale-factor` and `--upscale-type` are gone, and argparse says so rather than ignoring
them: what the run multiplies by follows from the passes and the weights behind them, so a
total to ask for no longer exists. The old `no-refiner` is `--no-upscale` with a
`--pixel-upscaler`.

### Pixel-domain pass

Pixel upscaling operates purely in pixel space, after the decode, and uses a dedicated
upscaler model, Real-ESRGAN. It is **not** a model concern: the upscaler directory is
server configuration (`--upscaler-dir`, by default `<store>/thenoise/upscalers`), and the
named model is selected per-request via `--pixel-upscaler`. A net in that directory is
named by its place in it — `esrgan/4x-remacri`. Only the last-used upscaler is kept
loaded (switched on change).

```bash
./thenoise.sh models download upscalers      # the x2 net; `models pools` lists the rest
```

```bash
# generate at 2x, then take it to 8x with the pixel net
./thenoise.sh generate \
  --dit ... --vae ... --text-encoder ... \
  --prompt "a fox walking in the snow" \
  --upscale \
  --pixel-upscaler esrgan/4x-remacri \
  --out fox_8x.png
```

Naming a pixel upscaler asks for the pixel pass whether or not the latent pass runs:
`--no-upscale --pixel-upscaler ...` is the pixel net alone, which is what `no-refiner`
used to mean. With no `--upscaler-dir` configured server-side the named net has no scale
to read, so no pixel pass is planned and the echoed list says so by omission.

## LoRAs

Place `.safetensors` LoRA files in `<store>/thenoise/loras` — `models download lora …`
fetches one — or point `--lora-dir` at another directory, and apply them per-request:

```bash
./thenoise.sh generate \
  --dit ... --vae ... --text-encoder ... \
  --lora-dir ./models/loras \
  --prompt "a cyberpunk cityscape" \
  --lora "style-cyberpunk:0.8" \
  --lora "sub/detail-booster:0.5" \
  --out /tmp/city.png
```

LoRA format is `filename:weight` - the `.safetensors` extension is appended
automatically. Omit `:weight` to use the default of `1.0`. LoRAs are switched
in-memory without reloading the base model. LyCORIS LoKr files load the same
way.

On `serve`, available LoRAs are listed at `GET /lora` and requested per-call
via `lora_specs` (see [HTTP API](api.md)).

## First run

The DiT model is compiled with `torch.compile` on load. The first generation
will be noticeably slower while the inductor traces and compiles kernels, and
you will see some warnings on the console — these are normal. All subsequent
generations use the cached compiled code and run at full speed. Compilation is
transparent: no configuration needed.

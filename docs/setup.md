# Setup

Getting from "downloaded the release" to "generated my first image" in three
steps. Everything here works on a machine with no Python, no build tools, and
no sudo.

> Already have the repo checked out? The [Development & Contribution](development.md)
> page covers installing from source instead.

## Requirements

- **Linux x86_64**
- An **AMD GPU** with ROCm support. Targets:
  - **Strix Halo** (gfx1151) - the primary, fully optimized target
  - gfx1150 / gfx1152 - tested
- **RAM:** 32 GB minimum for the small models (Anima ~5 GB, Z-Image ~21 GB);
  64 GB+ recommended; the 128 GB Strix Halo configuration runs everything.
- **Disk:** see the download sizes on each model's page - plan for model files
  plus a few GB of headroom.

You only need one model to get going. Anima (~5.4 GB) is the fastest way to a
first image; Krea 2 (~29 GB) is the quality pick.

## 1. Get TheNoise

Download the **portable** release asset for your GPU from the
[releases page](https://github.com/lemonade-sdk/thenoise/releases). Each bundle
is a self-contained directory with a standalone CPython, the ROCm build of
PyTorch, all dependencies, TheNoise itself, and a bundled `clang`. On Linux that
is everything `torch.compile` needs; Windows has one exception, noted under
[Generate your first image](#3-generate-your-first-image).

```bash
# single archive
tar -xzf thenoise-<version>-rocm<rocm>-<gfx>-x64.tar.gz
cd thenoise-<version>-rocm<rocm>-<gfx>-x64

# split archive (GitHub's 2 GB asset limit) — concatenate the parts first
cat thenoise-*.part*.tar.gz | tar -xz
```

No installation step: the extracted directory *is* TheNoise.

> Prefer to let a container manager own the process? The same bundle ships as a
> ROCm image: [Docker / Compose](docker.md).

On Windows, extract into a short folder such as
`%LOCALAPPDATA%\Programs\thenoise`. With Windows
long paths disabled (the default), the GPU libraries cannot open their kernel
files from a folder path longer than 87 characters, so the launcher refuses to
start there. CPU-only use works at any depth with `THENOISE_ALLOW_DEEP_PATH=1`.

## 2. Fetch a model

Every model here is a **recipe**: a small JSON file naming the checkpoints it needs
and the generation defaults that fit them. The bundle ships the set, so nothing is
pointed at and nothing is configured:

```bash
./bin/thenoise models list                  # every recipe: medium, size, here or not
./bin/thenoise models download Anima-Turbo-1.2
./bin/thenoise models show Anima-Turbo-1.2  # the files it names, and which are here
```

`models download` fetches into the **store**: a Hugging Face hub cache, the same
directory `hf download` and Lemonade write — `$HF_HUB_CACHE`, or `--store-dir` to
put it somewhere else. A file one of those three fetched is found by the other two,
a file already there is never fetched again, and recipes naming the same file — the
variants of one family, in practice — fetch it once. Repositories that publish the
same bytes separately, which upstream does often, get separate copies: the store keys
a file by where it came from.

Control maps, pixel upscalers and LoRAs are not part of a recipe. They live under the
store, in `thenoise/controlmaps`, `thenoise/upscalers` and `thenoise/loras`, and every
command reads them from there with no flag. To keep a pool elsewhere, pass `--controlmap-dir`,
`--upscaler-dir` or `--lora-dir`. A pool directory that is empty or missing is not an
error: the features that need it are simply unavailable.

Then the name is all a command needs, on `generate` as on `serve`:

```bash
./bin/thenoise generate --recipe Anima-Turbo-1.2 \
  --prompt "a fox walking in the snow" --out fox.png
```

The families, each with its own page for its recipes, its variants and its settings:

| Family | | Family | |
|---|---|---|---|
| Anima | [page](models/anima.md) | Qwen-Image / Edit | [page](models/qwen-image.md) |
| Fibo 2.0 | [page](models/fibo2.md) | Qwen-Image 2.1 | [page](models/qwen-image-2.1.md) |
| Flux.2 Klein 4B/9B | [page](models/flux2-klein.md) | Mage-Flow | [page](models/mage-flow.md) |
| H3-Image | [page](models/h3-image.md) | Ming-Image | [page](models/ming-image.md) |
| H3-Video | [page](models/h3-video.md) | MOSS-Image | [page](models/moss-image.md) |
| Hunyuan3D 2.1 *(shape)* | [page](models/hunyuan3d-2.1.md) | Wan 2.2 | [page](models/wan22.md) |
| Krea 2 | [page](models/krea2.md) | Z-Image / Turbo | [page](models/zimage.md) |
| LTX 2.3 and 2.5 | [page](models/ltx.md) | | |

Three things are not a recipe:

- **Flux.3** is behind a login on Hugging Face with no mirror to fall back on, so no
  recipe points at it either. Its [model page](models/flux3.md) lists the three files
  to get by hand and the paths to pass.
- **The pixel upscaler and the control-map checkpoints** are pools, not one
  checkpoint a model depends on, so they live under the store rather than beside a
  model: `thenoise/upscalers` and `thenoise/controlmaps`. `models download` fills them,
  and `models pools` says what is there:

  ```bash
  ./bin/thenoise models download upscalers
  ./bin/thenoise models download controlmaps
  ./bin/thenoise models pools
  ```

  A running server fills them itself too: `POST /upscalers/download` and
  `POST /controlmaps/download`, in [api.md](api.md).

  Canny, line-art and soft-edge maps need no download at all — they are pure `torch`.
  Depth and pose are the two kinds that pull checkpoints. A LoRA is fetched one file at a
  time, by repository and path
  ([`models download lora`](cli.md#a-lora)).
- **A file a recipe swaps for the one it names** — Flux.2 Klein's small-decoder AE — has
  no recipe of its own, so it is fetched from its own repository: the model page that
  offers it gives the file and the flag that puts it in place of the recipe's.

A gated repository — one whose licence you accept on the Hugging Face site first —
needs `HF_TOKEN` in the environment of whichever command fetches, and the refusal names
the repository. No shipped recipe is gated: where upstream gates a checkpoint, as it
does the official `black-forest-labs/FLUX.2-klein-9B`, the recipe points at a mirror of
it instead.

A **read-only store** is a supported way to run: loading, listing and `GET /models`
only read. What such a store refuses is a fetch and a removal, naming itself, so
several machines can share one directory of checkpoints that someone else fills.

> **Windows.** The store's own paths are long by construction — a file sits under
> `models--<org>--<repo>/snapshots/<40 characters>/` — so keep `--store-dir` short,
> as with the bundle itself: `--store-dir C:\models` rather than a folder under your
> documents. Second, the hub cache is made of symlinks and creating one is a
> privilege Windows does not grant by default: without it each blob is *copied* into
> the snapshot instead, which works and needs twice the room while it happens.
> `HF_HUB_DISABLE_SYMLINKS=1` makes the copy the plan rather than the fallback,
> `HF_HUB_DISABLE_SYMLINKS_WARNING=1` stops it being announced every download.

## 3. Generate your first image

```bash
./bin/thenoise generate --recipe Anima-Turbo-1.2 \
  --prompt "a fox walking in the snow" \
  --out fox.png
```

**The first generation is slow** - the DiT is compiled with `torch.compile` on
load. Expect a minute or two of compilation (and some normal-looking warnings on
the console); every generation after that runs at full speed with the cached
compiled code. No configuration needed.

That's it. `fox.png` is in your current directory.

**On Windows the bundle runs eagerly unless you ask for more.** Triton compiles
its first kernel with a C compiler that reads Microsoft C++ and Windows SDK
headers, which a portable bundle cannot carry, so `thenoise.bat` turns
`torch.compile` off. If you have the Visual Studio 2022 "Desktop development
with C++" workload installed, ask for the compiled - faster - path explicitly:

```bat
set TORCHDYNAMO_DISABLE=0
thenoise.bat generate ...
```

## Serve it instead

To get the web UI (and the HTTP API other software can call) instead of one-shot
CLI runs:

```bash
./bin/thenoise serve --recipe Anima-Turbo-1.2 --host 127.0.0.1 --port 8000
```

Then open <http://localhost:8000/> - the Generate tab shows the layout for
whatever the loaded model makes, image or video, and Edit appears for
editing-capable models. Upscale and Control Maps need no diffusion model.

## What next

- [CLI reference](cli.md) - every `generate` / `edit` / `serve` / `upscale` flag
- [Docker / Compose](docker.md) - run it as a managed service instead of a shell session
- [HTTP API reference](api.md) - endpoints, request/response formats, curl examples
- [Model pages](models/) - per-model recipes, examples, settings
- [Upscaling](cli.md#upscaling) - latent refine + Real-ESRGAN pixel upscaling, up to 8×
- [Development & Contribution](development.md) - building from source, tests, releases

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.compile` warnings on first run | Normal. They only happen while the DiT is being compiled. |
| First generation takes minutes | Normal — see [first-run note](#3-generate-your-first-image). Subsequent runs are fast. |
| Windows runs slower than Linux | Expected by default: the bundle runs eagerly. See the Windows note in [Generate your first image](#3-generate-your-first-image). |
| `error while loading shared libraries` | Don't run the system Python against the bundle; always use `./bin/thenoise` (or `./bin/python3`). |
| `libatomic.so.1: cannot open shared object file` at startup | Missing `libatomic` runtime library (seen on Fedora 44): install it with your package manager, e.g. `sudo dnf install libatomic`. Details in [#29](https://github.com/lemonade-sdk/thenoise/issues/29). |
| NVIDIA GPU older than Turing (below sm_75) gives black or noisy images | Use a PyTorch build that still ships kernels for the card. TheNoise then uses an INT8 matmul and attention dtype the card supports, and runs eager on cards too old for Triton. |
| GPU not detected | You're on the wrong bundle for your GPU — check `gfx` in the asset name against your hardware (gfx1151 for Strix Halo). |

# Development & Contribution

Everything for working on TheNoise itself: installing from a git clone, running
the test suite, building the portable release bundles, and contributing.

> End users should follow [Setup](setup.md) instead — the released portable
> bundles need none of this.

## Repository layout

```
thenoise/                  the package
  models/                  per-model adapters (detect + DEFAULT_PREFS + sampling)
  dit/                     per-model DiT code (lumina — the shared S3-DiT core behind
                           zimage and ming_image; krea2, qwen_image, qwen_image21,
                           anima, flux2, flux3, mage_flow, moss_image)
  vae/                     VAE loaders (Qwen-Image, Flux, Flux.2, Wan 2.2, Mage)
  samplers/                denoising solvers (`SAMPLERS` is the list `/health` reports)
  upscale/                 latent + pixel upscalers, plan.py (what a request resolves to,
                           before any weight moves) and driver.py (running one pass)
  controlmap/              control-map extractors (canny, lineart, softedge, depth, pose)
  postprocess/             grain, sharpening, Qwen-VAE enhance
  ui/                      web UI served by `serve`
  multigpu.py              `--devices` / `--place`: split or place one model over several GPUs
  mediums.py               per-medium controllers and routes (`image`, `video`, …)
  api.py / cli.py          HTTP API and CLI entry points
  store/                   the checkpoint store: hub cache layout, recipes, pools.
                           `acquire.py` is what any front end calls — fetch, remove, facts;
                           `models_cli.py` is the lines `models` prints and nothing more
scripts/                   check_recipes.py — is every recipe and pool still fetchable
                           download.py — the helper for what neither of them names
recipes/                   one JSON per model: its checkpoints and its defaults
pools/                     one JSON per pool of shared checkpoints: which files, from
                           where, under the name `models download` answers to
build-scripts/             portable bundle build, archive, GPU qualification
docker/                    container image, entrypoint, Compose example
tests/                     test suite (runs without real weights)
```

## Setup from source

### 1. Install `uv`

[`uv`](https://github.com/astral-sh/uv) is the only prerequisite - it provides
the Python interpreter and installs every dependency:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
```

### 2. Clone the repo

```bash
git clone https://github.com/lemonade-sdk/thenoise.git
cd thenoise
```

### 3. Bootstrap the environment

`thenoise.sh` creates the `.venv`, installs the ROCm build of PyTorch, and
installs the project in editable mode. Running it with `--help` does all of
that without needing any model weights yet:

```bash
./thenoise.sh --help
```

This is the slow step - it downloads several GB of ROCm PyTorch wheels.
Subsequent runs skip the torch install (detected via `import torch`) and skip the
project install unless `pyproject.toml` changed or the venv no longer satisfies
it. To force one:

```bash
rm .venv/.thenoise-requirements
```

By default the script autodetects the GPU's architecture. Override with the
`GFX_ARCH` environment variable if needed:

```bash
GFX_ARCH=gfx1151 ./thenoise.sh --help
```

### 4. Download a model

Model downloads use `huggingface_hub`, a dependency of the package
(`thenoise.sh` only installs runtime deps). Install it once, then use the
venv's Python (a bare system `python` will not work):

```bash
uv pip install -e .
./thenoise.sh models download Anima-Turbo-1.2
```

Every recipe, with its size and whether this store has it: `models list`. The
[model pages](models/anima.md) say what each family's recipes are for.

### 5. Generate an image

```bash
./thenoise.sh generate --recipe Anima-Turbo-1.2 \
  --prompt "a fox walking in the snow" \
  --out fox.png
```

The first generation is slow because the DiT is compiled with `torch.compile` —
see [First run](cli.md#first-run).

### 6. Dev extras

`thenoise.sh` installs the runtime dependencies only. To run the test suite,
install the dev extras:

```bash
uv pip install -e ".[dev]"
```


> **Never run `uv sync`.** It would replace/break the ROCm `torch` build that
> `thenoise.sh` installs directly into the venv. `torch` is intentionally *not*
> listed in `pyproject.toml`. Use `uv pip install` for anything else.

## Running the tests

The test suite is designed to run without real model weights:

```bash
.venv/bin/python -m pytest tests/ -q
```

Run this before pushing or opening a PR.

## Building the portable bundles

CI ([`build-thenoise-rocm.yml`](../.github/workflows/build-thenoise-rocm.yml))
publishes the [portable release
bundles](setup.md#get-thenoise) per GPU target. Locally:

```bash
bash build-scripts/build_portable.sh gfx1151          # assemble the bundle
bash build-scripts/create_portable_archive.sh         # package it as release tar.gz(es)
bash build-scripts/qualify_thenoise.sh --root <bundle> --store-dir <dir>   # GPU smoke test
```

`build_portable.sh` produces a relocatable directory (standalone CPython, ROCm
PyTorch, all deps, bundled `clang`, `bin/thenoise` launcher, the `recipes/` and 
the `pools/` manifests).
`create_portable_archive.sh` splits it into ≤1.9 GB parts when needed (GitHub's asset
limit).
`qualify_thenoise.sh` runs on a real GPU: import checks, model download, one
end-to-end generation including the first-run `torch.compile`.

## Building the Python wheel

A release also carries `thenoise-<version>-py3-none-any.whl`, built and checked by
[`build-thenoise-wheel.yml`](../.github/workflows/build-thenoise-wheel.yml). Locally:

```bash
python -m pip wheel --no-deps --wheel-dir dist .
```

The wheel holds the `thenoise` package with its web UI, tokenizer configs, upscaler
weights, recipes and pool manifests. It is for installers that build their own Python
environment; to run TheNoise by itself, use a bundle. `pip install` of the wheel alone
does not make a working ROCm setup, because the environment has to supply what
`build_portable.sh` and `bin/thenoise` add to a ROCm bundle:

| Part | Where the bundle takes it from |
|---|---|
| ROCm PyTorch and the ROCm runtime for the GPU target | `TORCH_INDEX`, `TORCH_VER`, `TORCHVISION_VER` and the target's device extras in `build_portable.sh` |
| The ROCm build of `comfy-kitchen` | `COMFY_WHEEL` in `build_portable.sh`. The PyPI wheel also satisfies the wheel's requirement, so an installer has to pin the fork itself |
| Triton's HIP glue, `hip_utils` | Compiled by `precompile_triton` in `build_portable.sh`. Without it, the first run needs a C compiler and `Python.h` on the user's machine |
| `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `MIOPEN_FIND_MODE=FAST`, `TRITON_DEFAULT_FP_FUSION=1` | Exported by [`thenoise-launcher`](../build-scripts/thenoise-launcher). Whoever starts the process has to set them; Strix Point in particular is not stable without them |

Keep this table in sync when changing the bundle or the launcher.

## Building the container image

[`docker/Dockerfile`](../docker/Dockerfile) builds the bundle with the same
`build_portable.sh` and copies it onto a bare Ubuntu, so the image and the
portable bundle cannot drift apart. `FLAVOR` picks the backend (`rocm`, `cuda`),
and `GFX_ARCH` — ROCm only — narrows the image to one target where it defaults to
every supported one. Locally:

```bash
docker build -f docker/Dockerfile -t thenoise:local .
docker build -f docker/Dockerfile --build-arg FLAVOR=cuda -t thenoise-cuda:local .
docker compose -f docker/docker-compose.yml up -d anima
```

[`build-docker-image.yml`](../.github/workflows/build-docker-image.yml)
publishes one image per backend to GHCR on every `v*` tag — a release is the only
thing that moves the rolling `rocm` / `cuda` tags (and `gfx1151`, the alias of
`rocm` that predates one image carrying every target) the docs point at, while a
manual run publishes as `edge-rocm` / `edge-cuda` beside them. A pull request builds
nothing until a reviewer applies the `docker-build` label: that is how you get a
change to the image, the bundle scripts or the package checked before merging.
What CI can check without a GPU is the launcher coming up and `import torch`
resolving every library the wheels expect; the real generation is
[manual, on whatever hardware you have](docker.md).

Keep them in sync when changing the bundle: `ensure_soname_symlinks` and the
bundled `clang` are what let the container run with no ROCm and no compiler
installed, and the image's runtime stage carries the only system libraries the
wheels do not vendor (`libgomp1`, `libatomic1`).

## Contributing

PRs are welcome - especially new model support. A model addition typically
touches:

1. **`thenoise/models/<name>.py`** — the adapter: `SIGNATURE` (the tensor names that
   make a checkpoint this model's), `DEFAULT_PREFS`, `CAPABILITIES`, sampling loop.
   Derive it from
   `PixelModel` when the model renders images or clips; a medium that renders
   neither derives from `DiffusionModel` and says which medium it is
   (`MEDIUM`), along with any checkpoint the CLI should stop requiring
   (`REQUIRED_COMPONENTS`)
2. **`thenoise/dit/<name>/`** — model weights layout, loading, tokenizer configs.
   Put the `Signature` next to the loader that reads the geometry, and start that
   read with `header.require(SIGNATURE)`: the catalog and the loader then agree on
   one claim, so a file cannot be selected by a loader that cannot build it.
   Nothing below `dit/` opens a checkpoint header itself — it is handed a
   `Header`, parsed once per checkpoint for the whole load (`read_header` is the
   only place a file is opened), and renames it with `relabel` when the module
   tree spells a leaf differently.
3. **`recipes/<family>/<Name>.json`** — the checkpoints, by `repo:path`, and the
   defaults that fit them. That is what `--recipe`, `models download` and the UI's
   picker read; a model with no recipe is a model nobody can fetch.
4. **`pools/<pool>.json`** — a checkpoint more than one model uses: a control map, a
   pixel upscaler. `models download <pool> --variant <entry>` fetches what it names into
   `<store>/thenoise/<pool>`. A swap for a file a recipe already names still goes through
   `scripts/download.py`.
5. **`docs/models/<name>.md`** — presentation, specs, examples, and the recipes to
   fetch
6. **`tests/`** — detection/loading tests that run without real weights
7. **`pyproject.toml`** — the new `thenoise.dit.<name>` package (if any)


General rules:

- Keep the one-model-at-a-time, explicit-flags design - no hidden config, no
  workflow layer.
- Anything a request/checkpoint/model can set goes through the
  `request → checkpoint marker → model default` preference chain
  (`DiffusionModel.pref`).
- Weights land on a module through `load_module_state`, never a bare
  `load_state_dict`: a checkpoint that does not line up gets both halves of the
  difference named, instead of a forward pass that answers with plausible
  nonsense. A codec loads one level up, through `load_codec`, which adds the
  signature, the geometry read off the same header and the checkpoint's own key
  layout.
- Don't add `torch` to `pyproject.toml`.
- Verify with `.venv/bin/python -m pytest tests/ -q` before opening the PR.

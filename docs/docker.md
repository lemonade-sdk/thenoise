# Docker / Compose

Running TheNoise in a container: the same engine and the same flags, with the
lifecycle (start, stop, restart on boot, hand the GPU to another service)
managed by Docker or Compose instead of a shell.

There are two images, one per backend: **`:rocm`** and **`:cuda`**. The ROCm one
carries the code objects of every supported AMD target, so the same image runs on
Strix Halo, Strix Point and the RDNA dGPUs and there is nothing to match your GPU
against.

The image is the [portable bundle](setup.md) on a base layer: the build stage
runs `build-scripts/build_portable.sh` (or `build_portable_cuda.sh` for NVIDIA),
the script that produces the release bundles, and the runtime stage copies the
result onto a bare Ubuntu. So the interpreter, the build of PyTorch, the compiler
Triton JIT-compiles with and the `bin/thenoise` launcher are the ones CI builds
and GPU-qualifies — there is no system ROCm, no system CUDA and no system Python
in the image, and the host needs none of them.

**What this does not buy you:** performance. The container adds no measurable
overhead, but it does add a 10 GB image, a device-passed GPU, and one more
thing between you and an error message. If you only ever run TheNoise by hand on
the machine it runs on, use the portable bundle.

## Requirements

- Linux x86_64, Docker with BuildKit (default since 23.0) or Docker Compose v2.
- **On the ROCm image:** the **amdgpu kernel driver on the host**, exposing
  `/dev/kfd` and `/dev/dri`. No ROCm user-space install is needed on the host — it
  is in the image. Any supported AMD target works on any ROCm image.
- **On the CUDA image:** the **NVIDIA driver on the host**, plus the [NVIDIA
  container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit),
  which is what makes `--gpus all` work. No CUDA toolkit on the host: the wheels
  carry the runtime. The device nodes, the `group_add` and the `seccomp` line
  below are ROCm-only and do not apply.
- On ROCm, the **GID of the group that owns `/dev/kfd`**, passed to `--group-add`
  by number: Docker resolves group *names* against the image, whose Ubuntu base has
  no `render` group (container creation aborts) and a `video` group at GID 44 that
  is not the host's. Where the DRI nodes belong to a different group — `video` on
  some distros — pass that GID as well, but pass each one once: Compose rejects a
  `group_add` list with duplicate entries.

  ```bash
  stat -c '%g %n' /dev/kfd /dev/dri/renderD128    # render on most distros
  ```

## Get the image

Released versions are published per backend:

```bash
docker pull ghcr.io/lemonade-sdk/thenoise:rocm        # latest release, every AMD target
docker pull ghcr.io/lemonade-sdk/thenoise:cuda        # latest release, NVIDIA
docker pull ghcr.io/lemonade-sdk/thenoise:0.12.0-rocm # a specific version
```

`:latest` is the ROCm image. `:gfx1151` still resolves — it is an alias of `:rocm`
kept for the pull strings written before one image carried every target. Only a
release moves any of them. You may also see `:edge-rocm` or `:edge-cuda` in the
registry — that is the last image someone built by hand to check something, and it
is not a release.

Building from a checkout pulls several GB of wheels, so expect ten to thirty
minutes and ~25 GB of free disk:

```bash
docker build -f docker/Dockerfile -t thenoise:local .                          # AMD
docker build -f docker/Dockerfile --build-arg FLAVOR=cuda -t thenoise:local .  # NVIDIA
```

`FLAVOR` picks the backend. `GFX_ARCH` narrows the ROCm image to one target or
family (`gfx1151`, `gfx110X`, …); it defaults to `all`. A machine you build for
needs only its own, so a narrowed image is a smaller download.

## Compose

[`docker/docker-compose.yml`](docker/docker-compose.yml) is the example to copy. It
defines one service per model (TheNoise loads one at a time) and a `download`
service for filling the store:

```bash
# the GID that owns /dev/kfd, for group_add in the compose file. Export it, or
# write it into docker/.env (compose reads that file from the directory holding the
# compose file, and does not expand commands inside it).
export KFD_GID=$(stat -c %g /dev/kfd)

# build once, or delete the build: block and pull from ghcr.io instead
docker compose -f docker/docker-compose.yml build

# fetch a model into the mounted store (--profile because the download service is
# deliberately not part of `up`). The name is one of `models list`.
docker compose -f docker/docker-compose.yml --profile tools run --rm download \
  Anima-Turbo-1.2

# what there is to fetch, and which of them this store already holds
docker compose -f docker/docker-compose.yml --profile tools run --rm models list

# control maps and pixel upscalers: the same store, under `thenoise/`
docker compose -f docker/docker-compose.yml --profile tools run --rm download controlmaps

# serve it: web UI at http://localhost:8000/
docker compose -f docker/docker-compose.yml up -d anima

docker compose -f docker/docker-compose.yml logs -f anima
docker compose -f docker/docker-compose.yml down
```

By default the checkpoints come from the repo's own `models/` directory, so a
`thenoise models download` on the host and the container share one copy of
everything: it is a Hugging Face cache, written the same way by either.
`THENOISE_MODELS_DIR` and `THENOISE_OUTPUT_DIR` point them apart.

A gated repository — one whose licence you have to accept on the Hugging Face
site first — needs `HF_TOKEN` in the environment of the service that fetches, and
the compose file passes it through.

Mount the store `:ro` once the downloads are done and everything still works
except the fetching: a load, a listing and `GET /models` only read. A
`models download`, a `models rm`, a `POST /models/load` with `"download": true` or a
`POST /controlmaps/download` against a read-only store is refused with the store named.

## docker run

The Compose file is a convenience; everything is one `docker run`. `--recipe`
names the checkpoints instead of pointing at them, because the image ships the
recipe set and `/models` is the store:

```bash
docker run --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c %g /dev/kfd)" \
  --security-opt seccomp=unconfined --ipc=host \
  -v "$PWD/models:/models" -v thenoise-cache:/cache -v "$PWD/output:/output" \
  -p 8000:8000 \
  thenoise:local serve --recipe Anima-Turbo-1.2
```

A one-shot generation instead of a server, writing `fox.png` into the mounted
output directory:

```bash
docker run --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c %g /dev/kfd)" \
  --security-opt seccomp=unconfined --ipc=host \
  -v "$PWD/models:/models" -v thenoise-cache:/cache -v "$PWD/output:/output" \
  thenoise:local generate --recipe Anima-Turbo-1.2 \
    --prompt "a fox walking in the snow" --out /output/fox.png
```

The entrypoint is the launcher, so the whole
[CLI](cli.md) is available this way. `docker run thenoise:local --help` works,
and with no arguments at all the container starts `serve`.

## On NVIDIA

The CUDA image is the same container with the CUDA wheels, and the device line is
the only real difference: `--gpus all` instead of the AMD device nodes, the
`--group-add` and the `seccomp` line — and no `ipc=host`, which is a ROCm runtime
requirement rather than a general one.

```bash
docker build -f docker/Dockerfile --build-arg FLAVOR=cuda -t thenoise-cuda:local .

docker run --rm --gpus all \
  -v "$PWD/models:/models" -v thenoise-cache:/cache -v "$PWD/output:/output" \
  -p 8000:8000 \
  thenoise-cuda:local serve --recipe Anima-Turbo-1.2
```

Everything else — the store at `/models`, the caches at `/cache`, the entrypoint,
the flags — is what the ROCm section says.

## Volumes

| Path | What goes there |
|---|---|
| `/models` | The checkpoint store: a Hugging Face hub cache, what `thenoise models download` writes and Lemonade reads. Read-write while you fetch; `:ro` afterwards is supported, and only the fetches and removals are then refused. |
| `/output` | Working directory, so a `--out fox.png` with no directory ends up somewhere you mounted. |
| `/cache` | Compiled-kernel caches. Without a volume here every new container re-runs `torch.compile`, which is minutes per model. |

The image sets the cache locations so they all land in `/cache`, and you can
override any of them:

| Variable | Default | Caches |
|---|---|---|
| `MIOPEN_USER_DB_PATH`, `MIOPEN_CUSTOM_CACHE_DIR` | `/cache/miopen` | MIOpen kernel tuning + kernels |
| `TRITON_CACHE_DIR` | `/cache/triton` | Triton kernels |
| `TORCHINDUCTOR_CACHE_DIR` | `/cache/inductor` | `torch.compile` graphs |
| `TORCH_EXTENSIONS_DIR` | `/cache/torch-extensions` | JIT-compiled C++ extensions |
| `HF_HOME` | `/cache/huggingface` | the Hub token and anything fetched from the Hub at runtime |
| `HF_HUB_CACHE` | **`/models`** | the checkpoints, plus the control maps, pixel upscalers and LoRAs under `thenoise/` — deliberately not under `/cache`, which is documented as deletable |

## Startup, shutdown, switching models

- **Readiness.** `serve` loads the model *before* it binds the port, so the
  moment anything answers on it the model is ready. `/health` answers `200` with
  the loaded model's name and capabilities, which is what the healthcheck and
  tools like llama-swap poll. Loading a 35 GB model takes minutes; the Compose
  example gives it a generous `start_period`.
- **The bind address.** `serve` defaults to `127.0.0.1`, which inside a
  container is reachable from nothing. The container's entrypoint appends
  `--host 0.0.0.0` to any `serve` that does not pass `--host`, since a
  container's network namespace is its own. TheNoise has no authentication:
  publish port 8000 only where you would publish an unauthenticated service, and
  use `--host 127.0.0.1` to keep it inside the container.
- **Shutdown.** `docker stop` sends `SIGTERM`; uvicorn stops accepting and lets
  the request in flight finish. After `stop_grace_period` Docker sends
  `SIGKILL`, which reclaims the GPU immediately. A generation takes tens of
  seconds, so a swap that must happen now is a cancelled request either way —
  set `stop_grace_period` to what you are willing to wait.
- **Swapping.** Only one container can use the GPU well at a time, so swap
  rather than share: `docker compose stop anima && docker compose up -d krea2`.
  With llama-swap, give it the `docker run` as the model's `cmd` and let it own
  the lifecycle:

  ```yaml
  # llama-swap config.yaml — healthCheckTimeout must outlast a model load
  healthCheckTimeout: 900

  models:
    thenoise-anima:
      cmd: |
        docker run --rm -i
        --network host
        --device /dev/kfd --device /dev/dri
        --group-add "$(stat -c %g /dev/kfd)"
        --security-opt seccomp=unconfined --ipc=host
        -v /srv/models:/models -v thenoise-cache:/cache
        ghcr.io/lemonade-sdk/thenoise:rocm
        serve --port ${PORT}
        --recipe Anima-Turbo-1.2
      proxy: http://127.0.0.1:${PORT}
      checkEndpoint: /health
      ttl: 300
      # llama-swap force-kills after this: keep it above the container's own
      # stop grace, otherwise the switch is a SIGKILL and not a good-bye.
      unloadTimeout: 40
  ```

## Debugging inside the container

The libraries the bundle ships are registered with the loader, so a bare
`--entrypoint` run works without reproducing any environment:

```bash
# does the container see the GPU?
docker run --rm --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c %g /dev/kfd)" --security-opt seccomp=unconfined \
  --entrypoint python3 thenoise:local \
  -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'

# the same on the CUDA image: --gpus all instead of the AMD device nodes
docker run --rm --gpus all --entrypoint python3 thenoise-cuda:local \
  -c 'import torch; print(torch.version.cuda, torch.cuda.get_device_name(0))'

# a shell
docker run --rm -it --entrypoint bash thenoise:local
# and inside it: thenoise --help, thenoise models list, python3
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `unable to find group render: no matching entries in group file` | `group_add` names are looked up inside the image, which has no `render` group. Pass the host GIDs instead — see [requirements](#requirements). |
| `Permission denied` on `/dev/kfd` | The device nodes are group-owned — `render` on most distros, `video` on others — so pass both groups' GIDs (`stat -c '%g %n' /dev/kfd /dev/dri/renderD128`). Especially when running with `user:`, where DAC applies. |
| `no HIP devices found` while the host is fine | The amdgpu driver is not loaded, or `/dev/kfd` never made it into the container. The ROCm image carries every supported target, so this is never the wrong `GFX_ARCH`. |
| `CUDA error: no CUDA GPUs are available` on the CUDA image | `--gpus all` is missing, or the NVIDIA container toolkit is not installed — the driver alone does not hand the device to a container. |
| `libgomp.so.1: cannot open shared object file` | A base-image change dropped the library; the runtime stage installs `libgomp1` and `libatomic1` on purpose. [Open an issue](https://github.com/lemonade-sdk/thenoise/issues). |
| Container reports `unhealthy` but generates images | The healthcheck assumes port 8000 and starts counting during the model load. Pass the URL to it (`test: ["CMD", "healthcheck.sh", "http://127.0.0.1:8123/health"]`) and raise `start_period`. |
| Every start takes minutes before the first image | `/cache` is not a volume (or is empty): see [volumes](#volumes). |
| `docker compose … run --profile tools download <recipe>` writes nothing where you look | It writes to the mounted store at `/models`, never to the working directory — check where `THENOISE_MODELS_DIR` points. |
| `no space left on device` during the build | The bundle is ~10 GB and the image that contains it another ~10 GB; `docker builder prune` frees the previous attempts. |
| Files the container wrote are root-owned on the host | The container runs as root. Set `user: "1000:1000"` on the service (keeping `group_add`) and make `/models`, `/output` and the cache volume writable by that uid — `/cache` is written during every first run. |

**GPU qualification:** CI builds this image without a GPU and checks that the
launcher comes up and that `import torch` works. A real generation inside the
container is the part only you can run — the `docker run` above with `generate`
and a small model is enough, and a first run that compiles and produces a PNG
means the image is good on your hardware.

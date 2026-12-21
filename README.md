<div align="center">
  <img src="thenoise/ui/logo.png" alt="TheNoise" width="280" />
</div>

TheNoise is an open-source image, video, 3d mesh generation / editing engine made specifically to run well on Strix Halo (gfx1151) and other ROCm-capable AMD iGPUs and dGPUs, but can also run on NVIDIA GPUs.

TheNoise loads one model at a time and supports generation from prompts (text-to-image, text-to-video) and from references (image-to-image, image-to-video, image-to-3d) as well as video-to-video with models that support that.

TheNoise can be used standalone, from the command line or through a webui or through an OpenAI-compatible server like [Lemonade](https://lemonade-server.ai/docs/dev/backends-reference/#backends), with which it is already integrated.

<details open id="shot-main">
  <summary>Generate</summary>
  <img width="2559" height="1424" alt="Screenshot From 2026-12-21 14-58-52" src="https://github.com/user-attachments/assets/ba988aca-7068-4f78-8fac-2b6d905affe5" />
</details>

<details id="shot-edit">
  <summary>Edit</summary>
  <img width="2559" height="1424" alt="Screenshot From 2026-12-21 15-06-39" src="https://github.com/user-attachments/assets/86d62e88-ad8b-45b8-b90e-1e99798cdabc" />
</details>

<details id="shot-upscale">
  <summary>Upscale</summary>
  <img width="2559" height="1424" alt="Screenshot From 2026-12-21 15-10-04" src="https://github.com/user-attachments/assets/78770a60-3ac8-4678-acad-6729d4c6b9e4" />
</details>

<details id="shot-controlmap">
  <summary>Control Maps</summary>
  <img width="2559" height="1424" alt="Screenshot From 2026-12-21 15-09-34" src="https://github.com/user-attachments/assets/3826e5c9-549f-4a97-ad60-3bfd051af56a" />

</details>

<details id="shot-main">
  <summary>Landing</summary>
  <img width="2559" height="1424" alt="Screenshot From 2026-12-21 15-10-31" src="https://github.com/user-attachments/assets/dc8970ba-616b-46c0-a610-0aca07fbb92e" />
</details>

---
## Features

TheNoise ships: 

- image video and 3d mesh generation / editing support for major open-weights models,
- [Lemonade Server](https://lemonade-server.ai) integration - TheNoise ships as its `thenoise` backend, see [Using TheNoise with Lemonade Server](docs/lemonade.md),
- a ROCm container image and Compose example, for lifecycle management and for handing the GPU to other services - see [Docker / Compose](docs/docker.md),
- built-in model downloader based on recipe file, in the same format Lemonade uses,
- hot-swapping of models,
- a built-in 2× refiner-based (SesquiLSR) upscaler - fast and high-quality upscaling without loading extra model files,
- pixel-space upscalers (Real-ESRGAN) up to 4× - standard ESRGAN-based models,
- post-processing in the decode tail - colour grading (saturation, vibrance and a
  white-balance pair), RCAS sharpening and film grain,
- shape clean-up after the surface cut - detached specks and shells thrown away, level of
  detail, and smoothing that holds a crease,
- control-map extraction for conditioning workflows - canny edges, line-art and soft-edge maps, depth maps and openpose-style pose skeletons,
- LoRA support - one or more LoRAs per image, each with its own weight.

## Image models

| Model | Generate | Edit | Details |
|---|---|---|---|
| **Anima**, small and fast | ✓ | — | [anima](docs/models/anima.md) |
| **Krea 2**, highest image quality | ✓ | vision | [krea2](docs/models/krea2.md) |
| **Qwen-Image 2.1**, generation and editing in one model | ✓ | ✓ | [qwen-image-2.1](docs/models/qwen-image-2.1.md) |
| **MOSS-Image**, joint-stream DiT with a Qwen3.5 conditioner | ✓ | vision | [moss-image](docs/models/moss-image.md) |
| **Z-Image / Z-Image-Turbo**, quality at 8 steps | ✓ | — | [zimage](docs/models/zimage.md) |
| **Flux.2 Klein 4B / 9B**, 4 steps, with editing | ✓ | ✓ | [flux2-klein](docs/models/flux2-klein.md) |
| **Qwen-Image / Qwen-Image-Edit**, generation and editing | ✓ | ✓ | [qwen-image](docs/models/qwen-image.md) |
| **Ming-Image 0.1**, RGBA output with real transparency | ✓ | — | [ming-image](docs/models/ming-image.md) |
| **Mage-Flow / Turbo**, the fastest model, with editing | ✓ | ✓ | [mage-flow](docs/models/mage-flow.md) |
| **Flux.3**, 15 steps with editing | ✓ | ✓ | [flux3](docs/models/flux3.md) |
| **Fibo 2.0**, Bria's 4-step generate-and-edit model | ✓ | ✓ | [fibo2](docs/models/fibo2.md) |
| **Ideogram 4.6**, 12-step generate-and-edit, gated non-commercial licence | ✓ | ✓ | [ideogram-4.6](docs/models/ideogram-4.6.md) |
| **H3-Image**, MiniMax's 20 B generate-and-edit model | ✓ | ✓ | [h3-image](docs/models/h3-image.md) |

New models are added over time. PRs adding model support are welcome.

`vision` in the Edit column means the model only *reads* a reference: the text encoder's
vision tower turns it into conditioning and the run draws something new, rather than the
model repainting the picture it was given. Ask for it with `ref_method: vision`.

### Video models

| Model | Text-to-video | Image-to-video | Reference | Details |
|---|---|---|---|---|
| **Wan 2.2 TI2V-5B** | ✓ | ✓ | — | [wan22](docs/models/wan22.md#ti2v-5b) |
| **Wan 2.2 T2V-A14B**, one expert per half of the schedule | ✓ | — | — | [wan22](docs/models/wan22.md#t2v-a14b-two-experts) |
| **Wan 2.2 I2V-A14B**, the same experts at 36 input channels | — | ✓ | — | [wan22](docs/models/wan22.md#i2v-a14b) |
| **LTX 2.3 Distilled**, audiovisual generation | ✓ | ✓ | — | [ltx](docs/models/ltx.md) |
| **LTX 2.5 Distilled**, audiovisual generation | ✓ | ✓ | — | [ltx](docs/models/ltx.md) |
| **MiniMax-H3 Video**, one transformer holding picture and sound | ✓ | ✓ | audio, video, image | [h3-video](docs/models/h3-video.md) |

### Mesh models

| Model | Image-to-shape | Details |
|---|---|---|
| **Hunyuan3D 2.1 shape**, transformer, image conditioner and shape codec in one file | ✓ | [hunyuan3d-2.1](docs/models/hunyuan3d-2.1.md) |


## How does it compare to ComfyUI?

ComfyUI is a general-purpose, node-based framework and remains the better
choice for advanced, customizable workflows. TheNoise is a focused engine, and
it is a good fit when:

- you are running a Strix Halo and would like to start generating images quickly, without having to care about "workflows",
- you prefer a simple command line or a small UI over building and maintaining workflows,
- you want a small, stable image-generation endpoint that other software can call,
- you would rather have an engine optimized for your hardware than a general-purpose one.

## Performance

TheNoise is tuned for Strix Halo, and its performance is quite similar to  ComfyUI's - and sometimes even better. The numbers below are seconds per 
image - per 33-frame clip in the video table - on a Strix Halo (128 GB unified), running Linux with kernel params `amd_iommu=off ttm.pages_limit=32505856` 
measured after a warmup run at each size.

*Text to image (generation):*

| Model & settings | 1024×1024 | 1536x2048 |
|---|---|---|
| Krea 2 Turbo · BF16 · 8 steps | 29s | 101s |
| Krea 2 Turbo · INT8-ConvRot · 8 steps | 25.3s | 90.5s |
| Anima Base · 20 steps · CGF 3 | 29.7s | 111s |
| Anima Turbo · 8 steps | 6.6s | 25.1s |
| Mage-Flow Turbo · BF16 · 4 steps | 2.4s | 8.4s |
| Z-Image Turbo · 8 steps | 14.3s | 53.8s |
| Flux.2 Klein 9B · INT8-ConvRot · 4 steps | 9.6s | 34.3s |
| Qwen-Image 2512 · BF16 · 4 steps | 9.7s | 34.9s |
| Qwen-Image 2.1 Turbo · INT8-ConvRot · 8 steps | 17.8s | 65s |
| Ming-Image 0.1 · INT8-ConvRot · 12 steps | 21s | 84.8s |
| Flux 3 Klein · INT8-ConvRot · 15 steps | 13.4s | 75.8s |
| MOSS-Image · BF16 + [8 step DMD LoRA](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) · 8 steps | 12.6s | 48.3s |
| Fibo 2.0 Turbo Edit · INT8-ConvRot · 4 steps | 9.2s | 35.6s |
| H3-Image · INT8-ConvRot · 6 steps | 8.8s | 24.8s |
| Ideogram 4.6 · BF16 · 12 steps | 27.2s | 106.5s |


*Image + simple instruction to edited image (editing):*

| Model & settings | 1024×1024 · KV-cache OFF | 1024×1024 · KV-cache ON |
|---|---|---|
| Flux.2 Klein 9B · INT8-ConvRot · 4 steps | 19.2s | 13.4s |
| Qwen-Image-Edit 2511 · BF16 · 4 steps | 21.7s | 14.2s |
| Qwen-Image 2.1 Turbo · INT8-ConvRot · 8 steps | — | 21.3s |
| Mage-Flow Turbo · BF16 · 4 steps | 4.9s | — *(no KV cache)* |
| Flux 3 Klein · INT8-Convrot · 15 steps | 41.8s | — *(no KV cache)* |
| Fibo 2.0 Turbo Edit · INT8-ConvRot · 4 steps | 15.5s | 20.6s |
| H3-Image · INT8-ConvRot · 4 steps | 15s | 11.5s |
| Ideogram 4.6 · BF16 · 12 steps | 35.3s | — *(no KV cache)* |

*Image to video, 5s clip:*

| Model & settings | 832x480 | 1344x768 |
|---|---|---|
| Wan 2.2 I2V-A14B (two experts) · BF16 · 4 steps | 161.7s | 611.5s |
| LTX 2.5 Distilled · INT8-ConvRot · 8 steps + 3 refine steps | 42.3s | 120.2s |
| MiniMax-H3 Video · BF16 + [6-steps Pika LoRA](https://huggingface.co/Kijai/MiniMax-H3_comfy/tree/main/loras/Pika) · 6 steps | 177.2s | 464.2s |

## Quick start

Install TheNoise and generate your first image in a few commands.

[`uv`](https://github.com/astral-sh/uv) is the only prerequisite - it provides
the Python interpreter and installs every dependency. If you don't have it already do:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
```

then proceed with TheNoise installation

```bash
# 1. clone the repo
git clone https://github.com/lemonade-sdk/thenoise.git
cd thenoise

# 2. bootstrap the environment
./thenoise.sh --help

# 3. see what there is, and fetch one (~5.2 GB)
./thenoise.sh models list
./thenoise.sh models download Anima-Turbo-1.2

# 4. generate
./thenoise.sh generate --recipe Anima-Turbo-1.2 \
  --prompt "a fox walking in the snow" --out fox.png
```

`models download` fetches into the checkpoint store — the Hugging Face hub cache
that `hf download` and Lemonade write, `$HF_HUB_CACHE` by default — and `--recipe`
reads the files back out of it, so the three paths a model needs are the recipe's
business and not yours. [Setup](docs/setup.md) has the store, the recipe set and
what a read-only mount may not do.

## Using TheNoise

| If you want to… | Use |
|---|---|
| generate an image or a clip from the command line | the [CLI](docs/cli.md) - `generate`, `edit`, `video`, `mesh`, `upscale`, `controlmap` |
| work through a browser | the web UI at `http://localhost:8000/` when running `serve` |
| call it from other software | the [HTTP API](docs/api.md) - `/text2image`, `/edit`, `/video`, `/mesh`, `/upscale`, `/controlmap` |
| manage it as a service | the [Docker / Compose](docs/docker.md) image - start, stop, swap models |
| extract a control map from an image | `controlmap` - the [CLI](docs/cli.md#control-map-a-control-map), the `/controlmap` endpoint or the web UI's Control Maps tab |

## Documentation

| | |
|---|---|
| [**Setup**](docs/setup.md) | from a released build to your first image |
| [**CLI reference**](docs/cli.md) | all `generate` / `edit` / `video` / `mesh` / `serve` / `upscale` flags, upscaling, LoRAs |
| [**HTTP API**](docs/api.md) | endpoints, request/response reference, curl and Python examples |
| [**Docker / Compose**](docs/docker.md) | running the ROCm container, model + cache volumes, swapping models |
| [**Development & Contribution**](docs/development.md) | building from source, tests, portable builds, adding models |

## Acknowledgments

This project incorporates code from:

1. [Musubi Tuner](https://github.com/kohya-ss/musubi-tuner)
2. [SD Scripts](https://github.com/kohya-ss/sd-scripts)
3. [SesquiLSR](https://github.com/LoganBooker/SesquiLSR)

plus smaller snippets from other sources or transitively inherited through the
above codebases.

# HTTP API

Start the server with [`serve`](cli.md#serve-a-model-over-http) and TheNoise exposes a small JSON API plus the web UI at the root path.

> Commands assume a dev checkout (`./thenoise.sh`). On a [portable
> bundle](setup.md) use `./bin/thenoise` instead.

```bash
./thenoise.sh serve \
  --dit ./models/krea2/diffusion_models/krea2_turbo_bf16.safetensors \
  --vae ./models/krea2/vae/qwen_image_vae.safetensors \
  --text-encoder ./models/krea2/text_encoders/qwen3vl_4b_bf16.safetensors \
  --host 127.0.0.1 --port 8000
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/health` | Server status, what the loaded model produces and its capabilities (see below) |
| `GET` | `/lora` | List available LoRA names, and the roles they can be given to |
| `GET` | `/upscalers` | List available pixel upscaler names, and what could be fetched (works even with no model loaded) |
| `POST` | `/upscalers/download` | Queue fetching the pixel upscaler nets (202) |
| `GET` | `/postprocess` | Describe the loaded medium's post-processing knobs, in the order their filters run: colour, sharpening and grain, or a shape's finish (works even with no model loaded) |
| `POST` | `/upscale` | Pixel-upscale an input image (works even with no model loaded) |
| `GET` | `/controlmaps` | List the extractable control-map types, the ones a checkpoint is missing, and what could be fetched (works even with no model loaded) |
| `POST` | `/controlmaps/download` | Queue fetching the control-map checkpoints (202) |
| `POST` | `/controlmap` | Extract a control map from an input image (works even with no model loaded) |
| `GET` | `/models` | The recipes this server can load, which of their checkpoints the store holds, and which is resident (works even with no model loaded) |
| `GET` | `/models/{name}` | One recipe: its files, its size, its defaults (works even with no model loaded) |
| `POST` | `/models/load` | Queue a model swap (202): fetch what the store lacks, then make it the resident model |
| `POST` | `/models/unload` | Queue putting the resident model down (202) |
| `POST` | `/text2image` | Generate an image |
| `POST` | `/edit` | Edit an image from an instruction (image + prompt → edited image); requires an editing-capable model |
| `POST` | `/video` | Generate a video synchronously, returning MP4 or WebM bytes |
| `POST` | `/mesh` | Generate a shape synchronously, returning GLB, OBJ or STL bytes |
| `POST` | `/jobs/text2image` | Queue a generation (202) |
| `POST` | `/jobs/edit` | Queue an edit (202) |
| `POST` | `/jobs/video` | Queue a video generation (202) |
| `POST` | `/jobs/mesh` | Queue a shape generation (202) |
| `GET` | `/jobs` | List the jobs the queue still remembers |
| `GET` | `/jobs/{id}` | Job status, progress, and what the request resolved to |
| `GET` | `/jobs/{id}/content` | Download a finished job's image or clip (409 for a job that writes no file) |
| `GET` | `/jobs/{id}/chain` | Download a finished video job's hand-off file, for a clip that continues it (404 if none was left; consumed by the reading) |
| `POST` | `/jobs/{id}/cancel` | Cancel a queued or running job |

## Asynchronous jobs

Each generator has a queued twin: the body you would send to `/text2image`, `/edit` or
`/video`, sent to `/jobs/text2image`, `/jobs/edit` or `/jobs/video` instead. The request
is answered straight away with **HTTP 202** and the job that now owns it:

```json
{"id": "job_2f9c4a7d…", "kind": "image", "status": "queued", "model": "krea2",
 "created_at": "2026-01-08T09:12:44.019236+00:00"}
```

`kind` is the medium the job produces (`image`, `video` or `mesh`), or `model` for a swap from
`POST /models/load` and `pool` for a fill from `POST /<pool>/download`, neither of which has a
file to hand back. `status` runs
`queued → running → completed`, or ends `failed` — with `error` saying why — or
`canceled`. `GET /jobs/{id}` adds progress and the resolved request:

```json
{"id": "job_2f9c4a7d…", "kind": "image", "status": "running", "model": "krea2",
 "created_at": "…", "started_at": "…",
 "progress": {"stage": "sampling", "step": 6, "of": 8},
 "resolved": {"mode": "t2i", "width": 1024, "height": 1024, "steps": 8, "sigmas": null,
              "guidance_scale": 1.0, "sampler": "euler", "seed": 7412,
              "upscale": {"passes": [], "sampled": [1024, 1024],
                          "delivered": [1024, 1024]},
              "optimizations": ["int8_attention"], "ref_method": null, "lora_specs": {}}}
```

`resolved` is the request as this model will actually run it: every default filled in,
and the seed already drawn, so a request that left `seed` out is still reproducible from
its own job. It is worked out at submit, which is also where a request this model cannot
serve is answered with **400**.

`progress.stage` runs `loading`, then `conditioning`, `sampling` (counting `step` of
`of`), `decoding` and `postprocessing` for an image — with `upscaling` between sampling
and decode when the request refines — and `loading`, `sampling`, `upscaling`, `decoding` and `encoding`
for a video, where `of` counts the spans and the cleaning together. A finished job's stage
is its terminal status.

Once the status is `completed`, `GET /jobs/{id}/content` answers with the PNG or the
MP4/WebM bytes whose `mime_type` the status names. A finished artifact is **handed out
once**: serving it deletes it, as does the queue making room for a newer job and the
server exiting. Fetch it again and the answer is **404**; fetch it before completion and
the answer is **409**. While they wait, outputs live under `<cache-dir>/jobs`.

`POST /jobs/{id}/cancel` drops a queued job there and asks a running one to stop at its
next step: the record stays `running` until the engine acknowledges it, then becomes
`canceled`. Four requests may wait behind the one being rendered (**429** when the queue
is full), and the thirty-two most recent finished jobs are kept, oldest dropped first.

`GET /jobs` lists the jobs the queue still holds, oldest first, each entry exactly the
record `GET /jobs/{id}` gives. It shrinks when a submit needs room and when the server
exits; a restart empties it and the files under `<cache-dir>/jobs` with it. A record
outlives its bytes: a fetched job stays `completed` while its content answers 404.

Only generation and editing are queueable: `/upscale` and `/controlmap` have no queued
twin.

```bash
id=$(curl -sS localhost:8000/jobs/text2image -H 'content-type: application/json' \
       -d '{"prompt":"a fox walking in the snow","steps":8}' | jq -r .id)
curl -sS localhost:8000/jobs/$id | jq -r .status      # queued, running, completed
curl -sS localhost:8000/jobs/$id/content -o fox.png
```

## Custom sigmas

Every diffused medium can be told which ladder of noise levels to walk instead of the
model's own schedule: `sigmas` is a list of decreasing values in `[0.0, 1.0]`, where `1.0`
is pure noise and `0.0` is clean. The values are the ones the model's own schedule
produces, so they are used verbatim — no resolution-dependent shift is applied on top.

- The trailing `0.0` is implied: `[1.0, 0.8, 0.5]` and `[1.0, 0.8, 0.5, 0.0]` are the
  same 3-step schedule (ComfyUI's `BasicScheduler` convention). The grid decides how long
  the run is — `steps` becomes `len(sigmas) - 1` — and progress, the echo and the cache
  keys all read that one number.
- The grid must be strictly decreasing and inside `[0.0, 1.0]`; anything else is rejected
  with **HTTP 400**.
- `sigmas: []` switches a grid off explicitly, taking the model's schedule back.
- A grid can arrive from a checkpoint marker as well as from the request, and which one
  brought it decides what gives way: a request asking its own `steps` is the newer answer,
  so a marker's grid steps aside and the model schedule runs, while a grid the request
  brought wins over `steps` — the server logs a warning when the two disagree.
- Beside `flow_shift`, the other way of choosing a ladder, `sigmas` is a **400**: the two
  are one question and answering it twice leaves every later reader to guess which was
  meant. A model's own default shift is the ladder the grid replaces rather than a second
  answer, so a grid on its own is fine.
- A refine pass keeps its own short, low-strength sub-schedule: the ladder is the DiT's.
  `refine_sigmas` writes that tail out, and refuses the same company
  (see [Upscale passes](#upscale-passes)).
- The resolved grid, terminal `0.0` included, is echoed with the run under `sigmas`, and
  for an image it is recorded in the PNG `generation_data` chunk too.

On the command line the same field is `--sigmas`, on `generate`, `edit`, `video` and
`mesh`.

## Ladder shifts

Every diffused medium can also be told how the model's own ladder is bent, rather than which
ladder to walk: `flow_shift` re-weights the schedule the model would have used and leaves
`steps` the length of the run. It is the other answer to *what ladder*, so it is refused
beside `sigmas`.

The number is the linear form of the shift; where a model was released by the exponential form,
the conversion happens inside that adapter, and the wire, the CLI and the record all carry the
linear one. A model that derives its shift from the size of the canvas keeps deriving it until a
request answers the question, and then walks one ladder at every size. A model whose released
ladder has no shift in it honours the field with the ladder its family shifts, and says once in
the log that it left the release's.

The shift a run settled on is echoed with it under `flow_shift` — even beside a `sigmas` grid,
where it describes the ladder the grid replaced — and for an image it is recorded in the PNG
`generation_data` chunk too.

On the command line the same field is `--flow-shift`, on `generate`, `edit`, `video` and
`mesh`.

## Video generation

When a video model is loaded, TheNoise serves it through either the synchronous
`POST /video` endpoint (video bytes directly), or `POST /jobs/video`, which queues the
same body — see [Asynchronous jobs](#asynchronous-jobs). Both use the loaded model's
defaults when optional fields are omitted.

| Field | Type | Description |
|---|---|---|
| `prompt` | string | Text prompt |
| `image` | string | Optional base64-encoded first frame (I2V; omit for T2V) |
| `end_image` | string | Optional base64-encoded last frame (FLF2V; needs `image`) |
| `references` | array | Optional things the clip should look like without being frames of it. Each item is base64, or `{"media": ..., "frame": n}` to pin it to the frame at `n` instead (negative counts back from the last). A file is asked what it is — picture, clip or sound — so there is no kind to declare. Needs `video.ref2v` |
| `continue_from` | string | Optional base64 of a clip's hand-off file (`<name>.chain.safetensors`, from `GET /jobs/{id}/chain` or from beside a `"chain": "first"` or `"mid"` render): the clip continues that one. Takes no `image` — the carried head *is* the opening frames — and `end_image` only with `"chain": "last"` (links that hand the chain on trim their last frame cycle). `references` ride along where the model has anywhere to put them (H3 yes, Wan no), and a reference anchored inside the head's opening frames is refused. Needs a `chain` role. See [continuing a clip](#continuing-a-clip) |
| `carry_frames` | integer | Pixel frames of the parent to hand over as motion context, snapped up to whole latent frames; the model's own head when omitted. Needs `continue_from` |
| `carry_sound` | integer | Pixel frames of the parent's sound to hand over, snapped up to whole audio latents, the window ending at the join and cut to the head's span — it cannot reach before the clip's own time zero; the model's own window when omitted. Needs `continue_from` and a model that pairs sound with picture — others refuse it |
| `chain` | string | The clip's role in a chain: `"first"` starts one and leaves a hand-off beside the artifact, `"mid"` continues one (`continue_from`) and leaves one, `"last"` continues one and ends the line, `"single"` (omitted) stands alone. Only `first` and `mid` write a hand-off, and only for a model with a carry route — one that could not continue a clip writes none either way. The role also decides the delivered tail: a link that hands the chain on drops the model's tail-drop, `last` keeps every frame it sampled |
| `optimizations` | string[] | The lossy accelerations this run permits; `GET /health`'s `optimizations_default` when omitted, `[]` for exact-everything. See [`optimizations_supported`](#get-health) |
| `negative_prompt` | string | Optional negative text prompt |
| `width`, `height` | integer | Where the DiT samples, as the model rounds it. The echo also gives `delivered_width` / `delivered_height`, which is what the file holds |
| `frames` | integer | Desired frame count |
| `duration`, `fps` | number, integer | Duration in seconds and frames/second; explicit `frames` takes priority |
| `steps`, `guidance_scale`, `seed` | number | Sampling parameters |
| `sigmas` | float[] | A ladder to walk instead of the model's schedule; it settles the step count too, and `flow_shift` is refused beside it (see [Custom sigmas](#custom-sigmas)) |
| `upscale` | boolean \| null | The clip's latent pass. `null` takes `GET /health`'s `upscale.default` — `true` for a release whose recipe is the pass; `false` delivers what the DiT sampled |
| `refine_steps`, `refine_denoise` | int, number | How long the cleaning runs and how far it re-noises. Asking for either asks for the pass. See [upscale passes](#upscale-passes) |
| `refine_sigmas` | float[] | The cleaning's tail written out, `0.0` implied: where it starts and how long it runs. Refused beside the two above |
| `flow_shift` | number | The model's ladder walked at this bend instead (see [Ladder shifts](#ladder-shifts)) |
| `sampler` | string | Denoising solver, model default when omitted — one of `GET /health`'s `samplers` |
| `lora_specs` | string[] \| object | Optional LoRAs, as `name:weight`, looked up in `--lora-dir`. A model with more than one LoRA-able component also takes them by component: `{"dit": ["a:0.8"], "dit_low": ["b"]}` |
| `output_format` | string | `mp4`, `webm` or `mkv` (FFV1 lossless; default `mp4`) |

For a synchronous MP4 response:

```bash
curl -fS http://127.0.0.1:8000/video -H 'content-type: application/json' \
  -d '{"prompt":"A fox walking through snow","width":704,"height":480,
       "frames":33,"steps":8,"sampler":"unipc","output_format":"mp4"}' \
  -o fox.mp4
```

### Image-to-video (I2V)

Send an existing image as the first frame with the `image` field. Its value
is base64 of the raw file bytes, **not** a `data:` URL or a file path. The
request field is `image`, not `image_b64`. For example, on Linux:

```bash
IMAGE_B64="$(base64 -w 0 reference.png)"
curl -fS http://127.0.0.1:8000/video \
  -H 'content-type: application/json' \
  --data-binary "{\"prompt\":\"The camera moves forward as the fox walks\",\"image\":\"$IMAGE_B64\",\"width\":704,\"height\":480,\"frames\":33,\"steps\":8,\"output_format\":\"mp4\"}" \
  -o fox_i2v.mp4
```

The image is cover-cropped to the requested output size and encoded as first-frame
conditioning.

### First-and-last-frame video (FLF2V)

Add an `end_image` — same encoding, same rules — and the clip is pinned at both ends:
it starts on `image`, ends on `end_image`, and the prompt describes the change between
them. Both frames are cover-cropped to the output size; the first one decides it when
`width`/`height` are omitted.

```bash
FIRST="$(base64 -w 0 first.png)"
LAST="$(base64 -w 0 last.png)"
curl -fS http://127.0.0.1:8000/video \
  -H 'content-type: application/json' \
  --data-binary "{\"prompt\":\"the fox looks up and the snow thickens\",\"image\":\"$FIRST\",\"end_image\":\"$LAST\",\"width\":704,\"height\":480,\"frames\":33,\"steps\":8,\"output_format\":\"mp4\"}" \
  -o fox_flf2v.mp4
```

Which model can do this is `video.flf2v` in [GET /health](#get-health); a request that
asks a variant without it is refused with HTTP 400.

### Continuing a clip

Every clip plays a role: `"chain": "first"` starts a chain and leaves a hand-off
file beside its artifact — `<name>.chain.safetensors`, the finished latent and the
canvas, tempo and prompt that go with it — `"mid"` continues one and leaves one,
and `"last"` continues one and ends the line. `GET /jobs/{id}/chain` hands the
file out once: reading
consumes it, like every fetched resource — the client that wants several
continuations of one parent keeps the bytes it took and asks again locally. An
unread hand-off stays fetchable until the job itself is pruned. Read the model's
documentation to confirm the model's specific instructions for this feature.

```bash
# the parent: queue it, then take the clip and the hand-off
ID=$(curl -sS http://127.0.0.1:8000/jobs/video -H 'content-type: application/json' \
  -d '{"prompt":"a fox in the snow","image":"'"$FIRST"'","steps":8,"chain":"first"}' \
  | jq -r .id)
# poll /jobs/$ID to "completed", then:
curl -fS http://127.0.0.1:8000/jobs/$ID/content -o fox.mp4
curl -fS http://127.0.0.1:8000/jobs/$ID/chain  -o fox.chain.safetensors

# the continuation — the hand-off names the canvas and the tempo; "last" says
# the chain ends here, so no hand-off is left or expected

curl -fS http://127.0.0.1:8000/video -H 'content-type: application/json' \
  --data-binary "{\"prompt\":\"the fox starts to run\",\"continue_from\":\"$(base64 -w 0 fox.chain.safetensors)\",\"chain\":\"last\",\"steps\":8,\"output_format\":\"mp4\"}" \
  -o fox2.mp4
```

The normal `GET /lora` endpoint also lists LoRAs available to a loaded video
model, along with the `roles` a `lora_specs` request may name. A bare list goes
to the model's single transformer; a two-expert model offers `dit` and
`dit_low`, so each expert can be given its own LoRA, and asking for a role the
model does not have is refused at submit. Only LoRA factors matching the
transformer's supported layers are applied; unsupported targets are logged as
unused.

## Mesh generation

When a mesh model is loaded, TheNoise serves it through either the synchronous
`POST /mesh` endpoint (mesh bytes directly), or `POST /jobs/mesh`, which queues the
same body — see [Asynchronous jobs](#asynchronous-jobs). Both use the loaded model's
defaults when optional fields are omitted.

A shape is conditioned on a picture, so `image` is required. An array of pictures names the
views of one object, which only a model with a multi-view tower accepts; a model without
one refuses the second picture.

| Field | Type | Description |
|---|---|---|
| `image` | string \| string[] | Required base64-encoded picture, or an array of views of one object |
| `latents` | integer | Latent tokens to denoise |
| `steps`, `guidance_scale`, `seed` | number | Sampling parameters |
| `sigmas` | float[] | A ladder to walk instead of the model's schedule; it settles the step count too, and `flow_shift` is refused beside it (see [Custom sigmas](#custom-sigmas)) |
| `flow_shift` | number | The model's ladder walked at this bend instead (see [Ladder shifts](#ladder-shifts)) |
| `sampler` | string | Denoising solver — one of `GET /health`'s `samplers` |
| `octree_resolution` | integer | Finest voxel grid the surface is cut from; the field that costs the most |
| `bounds` | number | Half-width of the sampled volume, in latent units |
| `mc_level` | number | The field value the surface is cut at |
| `scale` | number | Multiply the written coordinates; no mesh format carries a unit |
| `floaters` | number | Drop pieces spreading less than this fraction of the widest piece; `0` keeps everything |
| `triangles` | number | Keep this fraction of the surface detail |
| `smooth` | number | Ease out the roughness the cut leaves, holding creases |
| `lora_specs` | string[] \| object | Optional LoRAs, as `name:weight`, looked up in `--lora-dir` |
| `output_format` | string | `glb`, `obj` or `stl` (model default when omitted) |

`floaters`, `triangles` and `smooth` are described with their labels, defaults and bounds
by `GET /postprocess`, which describes a shape's finish chain while a shape model is
loaded. `GET /health`'s `mesh_fields` describes the rest, and says which of them the
loaded model accepts.

For a synchronous glb response:

```bash
curl -fS http://127.0.0.1:8000/mesh -H 'content-type: application/json' \
  -d "{\"image\": \"$(base64 -w0 chair.png)\", \"octree_resolution\": 192}" \
  -o chair.glb
```

## Loading and unloading a model

`GET /models` lists the recipes the server was started with (`--recipe-dir`, then the ones
shipped with TheNoise), whether the store has every checkpoint each one names, and which
is resident. It reads the recipe files and the disk and asks the registry nothing, so it
answers offline, whatever is loaded:

```json
{"loaded": "user.Anima-Turbo",
 "models": [{"name": "Anima-Turbo", "full_name": "user.Anima-Turbo",
             "family": "anima", "registry": "huggingface", "labels": ["custom", "image"],
             "medium": "image", "size_gb": 5.24, "downloaded": true,
             "defaults": {"steps": 8, "guidance_scale": 1.0}, "loaded": false,
             "components": {"main": {
                 "source": "circlestone-labs/Anima:anima/dit.safetensors",
                 "path": "anima/dit.safetensors",
                 "repo": "circlestone-labs/Anima", "local": false,
                 "present": true}}},
            {"name": "LTX-2.3-10B-Text2Video-RML", "medium": "video",
             "downloaded": false, "loaded": true, …}]}
```

`medium` is a hint for a picker, read off `labels`; what a loaded model produces is
`/health.medium`. `defaults` is the recipe's own option values, in the names a request
sends them, exactly as `/health` reports them for the resident model.

Nothing here names a place on the server. A component's `path` is a path *inside* a
repository, the store's own directory appears in no answer and in no failure — `thenoise
models list` prints it, because there you are the one who could act on it. A `local` component is a path the recipe itself names instead of a
repository's file, and `present` for one is whether that file exists.

Swapping the resident model is a job, because fetching a checkpoint takes minutes:

```bash
curl -X POST localhost:8000/models/load -H 'content-type: application/json' \
  -d '{"name": "Anima-Turbo"}'
# 202 {"id": "job_…", "kind": "model", "status": "queued", "model": "Anima-Turbo", …}
```

Then poll `GET /jobs/{id}`. Its `progress` counts **bytes** while `stage` is
`downloading` — `step` of `of`, over the whole recipe rather than one file at a time —
and `stage` becomes `loading` while the weights go into RAM, which no caller can
interrupt. A swap queues behind whatever the server is doing, so a load started during a
generation begins when that generation ends; `/health.model_state` says which of the two
is happening now.

| Body | Default | Meaning |
|------|---------|---------|
| `name` | *(required)* | The recipe, by any name it answers to: `user.Anima-Turbo`, `Anima-Turbo`, or the recipe file's own name |
| `download` | `true` | With `false`, load only if the store already holds every checkpoint |

What a swap answers before it is accepted:

| Status | When |
|--------|------|
| `400` | No recipe answers to `name`; the body lists the names that were close. A name is looked up in the recipe index and nowhere else — it cannot be a path |
| `409` | `download: false` and the store lacks files; the body lists each one with the repository and path it would come from |
| `429` | The job queue is full |

Anything past the 202 is in the job record. A recipe this engine refuses — a component
role the adapter has no use for, a checkpoint whose header it cannot read — fails the job
and **leaves the resident model loaded**: those refusals run before the previous model is
put down. A fetch that does not finish leaves what `huggingface_hub` leaves, an
`.incomplete` scratch file, and never a half-written checkpoint.

`POST /models/unload` queues the teardown of the resident model, and answers 503 when
there is nothing to put down. The model-free pools — the pixel upscalers and the
control-map checkpoints — are server configuration and stay up, so `/upscale` and
`/controlmap` carry on; the generators answer 503 until something is loaded again.

## Filling a pool

The control-map checkpoints and the pixel upscaler nets belong to no model: they are read by
the server itself, they live in the store beside the recipes, and a client of a running
server can fetch them.

| Route | Body | Fetches |
|-------|------|---------|
| `POST /controlmaps/download` | `{"variant": ""}` | the control-map checkpoints |
| `POST /upscalers/download` | `{"variant": ""}` | the pixel upscaler nets |

Both answer **202** with a job (`kind: "pool"`) to poll on `/jobs/{id}`, and neither needs a
model loaded. The job's progress is the clock a model load reports: `stage: "downloading"`,
`step` and `of` in bytes.

`variant` chooses from the pool's manifest — `pools/controlmaps.json`, `pools/upscalers.json`.
Left empty it takes the defaults (the small depth model and the pose pair; both official
Real-ESRGAN nets), `"all"` takes every entry, and anything else is one `id`. An id the
manifest does not have is a **400** naming the ones it has. A pool that already has
everything completes without moving a byte, so asking twice is harmless.

What a client may ask for is bounded by the manifest: known repositories, known files, known
sizes — which is what makes these two routes safe on a server with no authentication. Fetching
**one LoRA** out of a repository a client names is not offered, because that leaves a stranger
choosing what this machine downloads; a LoRA arrives with
`thenoise models download lora <org>/<repo>` ([cli.md](cli.md)) and `GET /lora` then lists it
by its file's stem.

The bytes are written where the server reads, so an arrival is usable without a restart: the
two listings walk their directory again when its contents change. With the store mounted
`:ro` the request is refused **409** naming the directory, and nothing is queued — a read-only
store still lists, extracts and upscales.

`writable` says whether a fill into that directory would be accepted, so a client can grey its
button out instead of letting someone press it to find out. It is a courtesy — an ACL or an
idmapped mount answers wrong either way — so the fill re-checks and the **409** stands alone.
The web UI has a **Fetch** button per pool, showing the size the click will bring and the
job's byte clock, and the refusal in the same line when there is one. It disappears once the
defaults are here: entries outside them are fetched by name on the server.

### `fetchable` on the two listings

`GET /controlmaps` and `GET /upscalers` each answer `fetchable`, the manifest's entries in the
manifest's own order:

```json
{"id": "4x-remacri", "name": "esrgan/4x-remacri", "note": "An interpolation of IRL nets…",
 "size_gb": 0.06, "present": false}
```

`id` is what `variant` takes; `name` is what a request takes once it has arrived — a net's
place in the pool, or a control map's directory, which is the implementation name
`/controlmaps` lists for it. An entry of two checkpoints, `pose`, has no single name and says
so with `""`.

`fetchable` is a menu, not a limit: `upscalers` and `controlmaps` say what can be applied,
including whatever was put in those directories by hand — a net dropped in is listed there and
nowhere here.

`GET /controlmaps` also answers `missing`: each kind the engine knows that cannot run yet,
with the reason and what would complete it. It is what an empty control-map pane says instead
of silence.

## `GET /health`

```json
{"status": "ok", "models": ["qwen_image"], "medium": "image",
  "engine": "qwen_image", "recipe": "user.Anima-Turbo", "model_state": "ready",
  "defaults": {"steps": 8, "guidance_scale": 1.0, "width": 768, "height": 1024},
  "samplers": ["er_sde", "euler", "unipc"],
  "capabilities": {"image": {"t2i": true, "i2i": true},
                   "upscale": {"default": false,
                               "passes": [{"domain": "latent", "name": "sesqui:wan21",
                                           "scale": 2,
                                           "refine": {"steps": 1, "denoise": 0.25}}]},
                   "ref_methods": ["index", "index_timestep_zero", "vision"],
                   "optimizations_supported": ["int8_attention", "sparse_attention",
                                               "kv_cache"],
                   "optimizations_default": ["int8_attention", "kv_cache"]}}
```

With a video model:

```json
{"status": "ok", "models": ["wan22"], "medium": "video",
  "samplers": ["er_sde", "euler", "unipc"],
  "capabilities": {"image": null, "upscale": false,
                   "video": {"t2v": true, "i2v": true, "flf2v": true, "ref2v": false},
                   "optimizations_supported": ["int8_attention", "sparse_attention"],
                   "optimizations_default": ["int8_attention", "sparse_attention"]}}
```

With a mesh model:

```json
{"status": "ok", "models": ["hunyuan3d21"], "medium": "mesh",
  "samplers": ["er_sde", "euler", "unipc"],
  "capabilities": {"mesh": {"i2d": true, "t2d": false},
                   "optimizations_supported": ["int8_attention"],
                   "optimizations_default": ["int8_attention"]}}
```

`models` is empty until a DiT is loaded, `medium` says what the loaded model produces and
is `null` with nothing loaded (a refusal then blames the image route, so a caller posting
to `/video` still learns where it landed), and `capabilities` is that
adapter's own `CAPABILITIES` dict plus the lists a request chooses between:
`ref_methods`, `optimizations_supported` and `optimizations_default`.

`engine`, `recipe`, `defaults` and `model_state` say what is resident and what it was
loaded *as*. `engine` is the adapter — the same word `models` holds — and `null` with
nothing loaded. `recipe` is the recipe a load came from, and `null` for a load whose
files were named by path (`--dit`), which is the only difference a client can see between
the two ways to serve. `defaults` is that recipe's `recipe_options` in the names a
request sends them (`cfg_scale` → `guidance_scale`, `video_frames` → `frames`, anything
else under its own name): prefill a form with it and nothing else follows, because the
engine never reads it — an omitted field still resolves request → checkpoint marker →
model default. `model_state` is `ready` or `empty` at rest, and `downloading` or
`loading` while a swap from `POST /models/load` works.

The request modes sit under their medium: `t2i` and `i2i` under `image`, `t2v`, `i2v`,
`flf2v` and `ref2v` under `video`. A model answers the other medium with `null`.

`upscale` is the latent pass on offer, or `false` where the model has none — a shape
model, whose latent has no grid to grow, a clip whose release ships no upscaler, and any
model whose pass *is* a checkpoint that was not loaded.
`default` answers a request that says nothing about upscaling: `true` means the model runs
its pass unless it is told not to. Each pass names its `domain` (`latent` before the decode,
`pixel` after it), its `name`, the `scale` it multiplies each side by, and the `refine`
that cleans what it grew — `denoise` being the sigma that starts from. These are the same
keys a request sets and a PNG records, so a client reads one vocabulary everywhere. A tail
the caller wrote out is recorded as the grid it is (`{"sigmas": [0.4, 0.1, 0.0]}`), since
`steps` and `denoise` both follow from it.

`ref2v` is whether the loaded model has anywhere in its packing for a picture the clip is
asked to resemble — as opposed to the frames it starts or ends on, which are `i2v` and
`flf2v`. It is answered by the architecture: a checkpoint does not say which release it is.
`ref2v: false` means a `references` field is refused, not ignored.

One mesh mode is not a boolean: `mv2d` is how many views of one object the model's tower
numbers, and its absence is the refusal — which is every mesh model served today.

`mesh_fields` is served for a shape model: the fields it varies, each with the label and
the numbers it accepts.

`optimizations_supported` lists the lossy accelerations the loaded model answers to on
the box it is running on — a field every medium's request takes (`/text2image`, `/edit`,
`/jobs/video`, `/jobs/mesh`), which is why the list can come and go with the hardware.
`optimizations_default` names the subset it ships switched on, which is exactly what an
omitted request takes:

- `int8_attention` — quantized attention kernels.
- `sparse_attention` — block-sparse routing of self-attention, per the family's own
  recipe: the engine routes the steps where it pays and leaves the rest dense.

Each name is a permission, not a switch: a permitted acceleration is taken where the
model ships it, this box runs it and the step says it pays.

`i2i` says a model takes a picture with the request, not what it does with one. That is
`ref_method`: `index` and `index_timestep_zero` encode the picture as a latent the DiT
can line the result up against, while `vision` hands it to the text encoder's vision
tower, which steers what gets drawn and leaves nothing of the picture in place. A
model's `ref_methods` says which of those it offers; naming one it lacks is a 400.

## `POST /text2image`

An omitted field resolves as **request → checkpoint marker → model default**: 
whatever you send always wins, otherwise a marker in the loaded checkpoint 
may imply a value, and failing that the model's own default applies.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `prompt` | `string` | `""` | Text prompt |
| `negative_prompt` | `string` | `""` | Negative prompt |
| `width` | `int` | model default | Output width in pixels |
| `height` | `int` | model default | Output height in pixels |
| `steps` | `int` | model default | Number of denoising steps |
| `sigmas` | `float[]` | model default | Custom sigma grid, replacing `steps` (see [Custom sigmas](#custom-sigmas)) |
| `flow_shift` | `float` | model default | The model's ladder walked at this bend instead; refused beside `sigmas` (see [Ladder shifts](#ladder-shifts)) |
| `guidance_scale` | `float` | model default | CFG scale (≤ 1.0 disables CFG) |
| `seed` | `int` | random | Random seed (`-1` for random) |
| `upscale` | `bool\|null` | the model's answer | Run the model's latent upscale pass: its own transform of the latent, then the low-strength refine that cleans it. `null` takes the answer `GET /health` reports as `upscale.default`; `false` decodes what the DiT sampled |
| `refine_steps` | `int\|null` | the model's recipe | Solver steps the refine runs; `0` hands the transform's output to the codec undenoised. Asking for it also asks for the latent pass |
| `refine_denoise` | `float\|null` | the model's recipe | How far the refine re-noises the grown latent, in `[0.0, 1.0]` — the sigma it starts from, so it means the same on a shifted schedule. Asking for it also asks for the latent pass |
| `refine_sigmas` | `float[]\|null` | the model's recipe | The cleaning's ladder written out, decreasing to an implied `0.0`: where it starts and how long it runs. Refused beside the two above. Asks for the latent pass |
| `pixel_upscaler` | `string` | `null` | Pixel upscaler name (no `.safetensors` suffix) from `--upscaler-dir`, run after the decode. Its own scale comes off its file |
| `sampler` | `string` | model default | Denoising solver — one of `GET /health`'s `samplers` |
| `optimizations` | `string[]` | model defaults | The lossy accelerations this run permits — names from `GET /health`'s `optimizations_supported`, where a model that freezes step-invariant K/V across steps answers `kv_cache`. The list replaces the model's defaults wholesale; `[]` computes everything exactly; omitted takes `optimizations_default`. A name permits rather than forces: the engine takes one only where it pays off, and one the run cannot use (a permitted `kv_cache` on an `index`-method edit, say) simply runs without it — but a name the loaded model does not answer is a **400** |
| `output_format` | `string` | `png` | Container of the answer: `png` (lossless), `webp` or `avif` (lossy). The generation data rides along in all three — tEXt chunks in PNG, an XMP packet in the others |
| `qwen_vae_enhance` | `bool` | `false` | Nyquist notch post-filter (removes 2px grid artifacts) |
| `saturation` | `float` | `0.0` | Colour saturation around neutral `0.0`: -1.0 greyscales, 1.0 doubles |
| `vibrance` | `float` | `0.0` | Saturation that lifts washed-out pixels and leaves vivid ones alone |
| `temperature` | `float` | `0.0` | White balance around neutral `0.0`: -1.0 cools to blue, 1.0 warms to amber |
| `tint` | `float` | `0.0` | White balance across the green–magenta axis: -1.0 greens, 1.0 magentas |
| `sharpening` | `float` | `0.0` | RCAS sharpening strength, 0.0–1.0 |
| `film_grain` | `float` | `0.0` | Film grain strength, 0.0–10.0 |
| `lora_specs` | `string[]` \| `object` | `null` | LoRA specs, e.g. `["style:0.8"]`, or by component on a two-expert model: `{"dit": ["a"], "dit_low": ["b"]}` |

### Response

Returns a PNG image directly (`Content-Type: image/png`).

If no model is loaded, `/text2image` returns **HTTP 503**.

The same body sent to `/jobs/text2image` is queued instead of rendered: see
[Asynchronous jobs](#asynchronous-jobs).

### Example

```bash
curl -s localhost:8000/text2image \
  -H 'content-type: application/json' \
  -d '{"prompt":"a fox walking in the snow","steps":8}' \
  --output /tmp/fox.png
```

### Upscale passes

Between the DiT and the file on disk a run may make up to two **passes**: a *latent* pass
that transforms the sampled latent before the decode and is then cleaned by a short,
low-strength **refine** — the assumption being that whatever enlarged a latent did not
do it cleanly — and a *pixel* pass after the decode, the named net from
`--upscaler-dir`. What a request asks for is turned into that list once, before any
weight is staged, and the list is what every later stage reads: the job's `resolved`
echo, the PNG's `upscale` record, and the size of the file.

The gains are not asked for, because they cannot be negotiated. A latent pass multiplies
by what its weights were trained for — 2× for every pass in the tree today — and a pixel net
by the scale read off its own file. So a request cannot name a total that the passes
cannot deliver, and what a caller gets back is what ran:

```json
{"upscale": {"passes": [{"domain": "latent", "name": "sesqui:wan21", "scale": 2,
                         "refine": {"steps": 1, "denoise": 0.25}},
                        {"domain": "pixel", "name": "esrgan/4x-remacri", "scale": 4}],
             "sampled": [1024, 1024], "delivered": [8192, 8192]}}
```

`sampled` is what `width`/`height` meant — the canvas the DiT samples, which is still
what those fields are charged for on every medium — and `delivered` is what the file
holds. An upscale that names nothing leaves both equal and `passes` empty.

`upscale: false` alongside `refine_steps`, `refine_denoise` or `refine_sigmas` is a **400**:
those size a pass the request declined. So is `refine_sigmas` beside either of the other two,
whose answers a grid already gives. Asking for a latent pass from a model that has none is a
**400** naming the model.

There used to be `upscale_factor` and `upscale_type` here. What a run delivers follows from
the passes and the weights behind them, so there is nothing left to ask for: the factor is
what the passes multiply to, and `no-refiner` is `upscale: false` with a `pixel_upscaler`.

```bash
curl -s localhost:8000/text2image \
  -H 'content-type: application/json' \
  -d '{"prompt":"a fox walking in the snow","sigmas":[1.0,0.85,0.6,0.35,0.15]}' \
  --output /tmp/fox.png
```

## `POST /edit`

Instruction-based editing: image(s) + prompt → edited image. Requires a model that
takes a reference; otherwise returns **HTTP 400**.

What the model does with the picture is `ref_method`, and each model accepts only the
methods `ref_methods` lists for it: an edit model the latent pair, a model whose text
encoder is multimodal also `vision` for being shown the picture without being asked to
repaint it, and a model with no latent path `vision` alone (MOSS-Image today). The
latent pair takes a per-reference timestep-zero marker; `vision` takes any number of
pictures and keeps none of them pixel for pixel.

Accepts all `/text2image` fields plus:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `image` | `string` \| `string[]` | *(required)* | One or more base64-encoded reference images (OpenAI-style; first sets the output size when `width`/`height` omitted) |
| `ref_method` | `string` | auto | How the reference is used: `index`, `index_timestep_zero` (reference tokens conditioned at timestep zero, which is what makes the KV cache valid), or `vision` (the text encoder reads the picture; no latent, nothing repainted). Auto = detected from the checkpoint, else the model's first listed method |

> **Reference method.** Checkpoints trained to condition their reference tokens
> at timestep zero carry the `__index_timestep_zero__` marker, which makes
> `ref_method` resolve to `index_timestep_zero` automatically — and the KV cache
> with it. An explicit `ref_method` always wins over detection: markers are only
> a hint, and some trained checkpoints do not carry one. Permitting the
> `kv_cache` optimization neither rewrites a resolved method nor is refused by
> one: an `index` run has nothing step-invariant to freeze and simply runs
> uncached. A method the loaded model does not list is a **400** too, as is any
> `ref_method` on a request without an image: what cannot be acted on is refused
> rather than ignored.

### Example

```bash
curl -s localhost:8000/edit \
  -H 'content-type: application/json' \
  -d '{"image":"<base64 png>","prompt":"a fox wearing a red scarf","steps":4,"sampler":"euler"}' \
  --output /tmp/fox_edited.png
```

`/jobs/edit` queues the same body.

## `POST /upscale`

Pixel-upscales an existing image by `upscale_factor`× with a named pixel
upscaler. Unlike `/text2image`, this needs no diffusion model loaded - only an
upscaler configured via `--upscaler-dir`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `image_b64` | `string` | *(required)* | Base64-encoded input image |
| `upscale_factor` | `float` | `0.0` | Desired final factor (`0.0` = the upscaler's detected native scale; must be in [1, that scale]; larger values are rejected) |
| `pixel_upscaler` | `string` | *(required)* | Pixel upscaler name (no `.safetensors` suffix) from `--upscaler-dir` |

### Response

Returns a PNG image directly (`Content-Type: image/png`).

### Example

```bash
curl -s localhost:8000/upscale \
  -H 'content-type: application/json' \
  -d '{"image_b64":"<base64 png>","pixel_upscaler":"esrgan/2x-real-esrgan-plus",
      "upscale_factor":2}' \
  --output /tmp/fox_4x.png
```

## `GET /postprocess`

```json
{
  "options": [
    {"name": "qwen_vae_enhance", "label": "Reduce grid pattern", "type": "boolean",
     "default": false, "hint": "enable when needed"},
    {"name": "saturation", "label": "Saturation", "type": "number",
     "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05}
  ]
}
```

What it describes is the tail of the medium that is loaded, since that is what a pane
has to build: the pixel filters an image or clip decodes into, or the filters a shape
is cleaned with. With nothing loaded it describes the pixel filters. For a shape model:

```json
{
  "options": [
    {"name": "floaters", "label": "Clean up junk", "type": "number",
     "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05},
    {"name": "triangles", "label": "Level of detail", "type": "number",
     "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
    {"name": "smooth", "label": "Smooth the surface", "type": "number",
     "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}
  ]
}
```

The three are described as one dial each: they run in list order, so a request cannot
say how much to smooth before saying how many triangles to keep, and the pane reads
the order off this payload rather than repeating it.

## `GET /controlmaps`

```json
{
  "controlmaps": {"canny": ["canny"]},
  "defaults": {"canny": "canny"},
  "detectors": [],
  "options": {
    "canny": [
      {"name": "low", "label": "Low edge strength", "type": "number", "default": 100.0, "min": 0, "step": 1},
      {"name": "high", "label": "High edge strength", "type": "number", "default": 200.0, "min": 0, "step": 1},
      {"name": "thickness", "label": "Line width", "type": "integer", "default": 1, "min": 1, "step": 1}
    ]
  }
}
```

`controlmaps` maps each control-map type to the implementations it can choose
between, `defaults` to the one used when a request does not name one. Both are
empty when nothing is implemented, and no diffusion model is needed to list them.

`options` describes the request fields of every kind the engine knows - label,
control type, default, bounds - and `pool` names the list a field is filled from
(`detectors`, above). It is generated from the option dataclasses the extraction
itself runs on, which is also where the CLI flags and the web UI form come from, so
none of the three can show a default the engine would not use.

`detectors` lists the person detectors on disk that a `pose` request crops its people
with, by name. `pose` appears in `controlmaps` only once both its checkpoints - the
keypoint model *and* a detector - are in the directory: an estimator with nothing to
crop with measures nothing.

`missing` names each kind the engine knows that cannot run yet, with what would complete
it, and `fetchable` the pool entries that could be fetched — see
[Filling a pool](#filling-a-pool). Both are read from the directory as it is now, so a
checkpoint that arrived after the server started is listed without a restart.

## `POST /controlmap`

Extracts a conditioning map - Canny or line-art edges, a soft edge field, a
Depth-Anything-V2 depth map or an openpose-style pose skeleton. Like `/upscale`, this
needs no diffusion model loaded.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `image_b64` | `string` | *(required)* | Base64-encoded input image |
| `type` | `string` | *(required)* | Control-map type, one of those listed by `/controlmaps` |
| `model` | `string` | type default | Implementation to use for that type |
| `canny` | `object` | defaults | `low` (100), `high` (200) thresholds in Sobel magnitude units, `thickness` (1) in pixels |
| `lineart` | `object` | defaults | `threshold` (0.5) line intensity, `thickness` (1) in pixels |
| `softedge` | `object` | defaults | `threshold` (0.2) soft edge cutoff, `blur` (1.5) smoothing sigma |
| `depth` | `object` | defaults | `invert` (false: near is bright), `colormap` (`gray` or `turbo`) |
| `pose` | `object` | defaults | `detector` ("": the first one listed by `/controlmaps`), `threshold` (0.5) for a person to count, `kp_threshold` (0.3) for a joint to be drawn, `line_width` (4), `radius` (4), `background` (`black`, or `green` for the original openpose canvas) |

The map comes back the size of the image it was extracted from, so it can be paired
with that same image later - whoever conditions on it does its own resizing.

A `depth` request needs its checkpoint on disk (``thenoise models download
controlmaps``, or `POST /controlmaps/download` on a running server) and a `pose` request
needs both of its own (``thenoise models download controlmaps --variant pose``); when
either is missing the endpoint answers **HTTP 400**
naming the command that fetches it. A type the engine does not implement, an unknown `model` or an
invalid option value is also **HTTP 400**; a `type` outside the implemented set is a
schema error (**HTTP 422**).

### Response

Returns a PNG image directly (`Content-Type: image/png`), with a `controlmap_data`
text chunk holding the type, the model and the options that differed from their
defaults, next to whatever metadata the input image already carried.

### Example

```bash
curl -s localhost:8000/controlmap \
  -H 'content-type: application/json' \
  -d '{"image_b64":"<base64 png>","type":"canny","canny":{"low":30,"high":60}}' \
  --output /tmp/fox_canny.png

curl -s localhost:8000/controlmap \
  -H 'content-type: application/json' \
  -d '{"image_b64":"<base64 png>","type":"pose","pose":{"kp_threshold":0.4}}' \
  --output /tmp/fox_pose.png
```

## Using it from Python

```python
import base64
import json
import urllib.request

req = urllib.request.Request(
    "http://127.0.0.1:8000/text2image",
    data=json.dumps({"prompt": "a fox walking in the snow", "steps": 8}).encode(),
    headers={"content-type": "application/json"},
)
with urllib.request.urlopen(req) as r:
    open("fox.png", "wb").write(r.read())

# editing: the reference image is base64-encoded
img_b64 = base64.b64encode(open("fox.png", "rb").read()).decode()
req = urllib.request.Request(
    "http://127.0.0.1:8000/edit",
    data=json.dumps({"image": img_b64, "prompt": "a fox wearing a red scarf", "steps": 4}).encode(),
    headers={"content-type": "application/json"},
)
with urllib.request.urlopen(req) as r:
    open("fox_edited.png", "wb").write(r.read())
```

## Caching

Pipeline stages cache their output, keyed by the request fields that affect them,
so a request repeated verbatim is served from the cache: identical bytes, a fraction 
of the time, no resampling. A request that omits `seed` (or passes `-1`) draws a
fresh seed before the key is built and so never hits it; when timing repeated 
requests, vary the seed or prompt.

## Error semantics

A route answers a refusal in the format it speaks.

| Endpoints | Refusal body |
|-----------|--------------|
| `/text2image`, `/edit`, `/upscale`, `/controlmap`, `/video` | `text/plain`: the reason |
| `/jobs/*` | `{"error": "<reason>"}` |

| Status | Meaning |
|--------|---------|
| `400` | A value the loaded model refuses: a capability it lacks (e.g. `/edit` without an editing model), a `ref_method` it does not offer, a sampler it does not implement, an `image` it cannot decode. Or a `variant` no pool entry answers to. A job's `400` arrives at submit, never in its status |
| `404` | No such job, or its content has already been handed out |
| `409` | A job is not in the state the request needs: content before completion, cancel after it settled. Or the request asked the resident model for another medium's work. Or this machine disagrees with the write: a store mounted read-only, no room for what was asked, a pool with no entries to fetch |
| `429` | The job queue is full |
| `500` | Unexpected failure, logged with a traceback |
| `503` | No model loaded for `/text2image` / `/edit`, or a job the queue cannot take because nothing is loaded or the server is shutting down |

A body the request contract itself refuses — a type it cannot read, a value outside its
bounds (`frames: 0`, `refine_denoise: 1.5`) — is FastAPI's `422` JSON report.

Unknown fields are ignored.
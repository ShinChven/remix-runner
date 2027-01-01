# Remix Runner: project plan

Status: final, 2026-12-29. Phases 1 to 5 are built, see the README. **To build more, read section 14
first.**

Remix Runner (full name: Remix Studio Runner) runs open image models on your own
machine for Remix Studio. Like GitLab Runner, it has no domain and opens no port.
It connects out to the Remix Studio server, says what it can run, takes jobs from
a queue, reports progress, and uploads the results.

The first version supports one model, **MiniMax-H3-Image**, in more than one version.
More models come later without changing the protocol.

Three rules shape the design:

- **One credential, one runner.** Credentials are never shared between runners.
- **Every runner is registered to one user.** It runs only that user's jobs.
- **One user, many runners.** The server spreads the user's jobs across them.

The design target is **100 users with about 5 runners each**, so 500 runners.

The Remix Studio facts below come from reading `remix-studio` at commit `ee10f3f`,
which has since been merged into `origin/main` (`1914254`) with no other changes.

## 1. Scope

**In the first version**

- Text-to-image and editing with reference images, using MiniMax-H3-Image
- Apple Silicon through MLX (`h3-image-mlx`)
- NVIDIA through DiffSynth-Studio: written and code-reviewed, with real GPU tests later
- Built-in deployment of model versions: download, verify, test, switch, remove
- OAuth sign-in, with a separate `client_id` and `client_secret` for each runner
- Many runners per user, with that user's jobs balanced across them
- A Runners page, automatic pausing of failing runners, version checks and limits
- Reference files downloaded once and reused, matched by fingerprint
- A job format that can already describe video work, though only images are generated
- Progress, logs, cancellation, and recovery after a crash or lost connection
- A "Remix Runner" provider type in Remix Studio

**Not in the first version**

- Other models, and generating video, audio or text
- Sharing one user's runner with other users
- Running code, scripts or model downloads that the server asks for

## 2. How it works

```text
 Remix Studio server                                    Your Mac
┌──────────────────────────────┐                ┌──────────────────────────┐
│ Job → QueueManager           │                │ remix-runner             │
│        │                     │  1. get token  │                          │
│        ▼                     │◄───────────────┤  auth                    │
│ RemixRunnerGenerator         │  2. go online  │                          │
│   creates a RunnerTask       │◄───────────────┤  models + options        │
│        │                     │  3. claim      │                          │
│        ▼                     │◄───────────────┤  waits for work          │
│ RunnerTask table (the queue) ├───────────────►│  task                    │
│        │                     │  4. progress   │                          │
│        │                     │◄───────────────┤  MLX backend             │
│        ▼                     │  5. upload     │                          │
│ DetachedPoller               │◄───────────────┤  PNG                     │
│   → ImageProcessor → album   │                │                          │
└──────────────────────────────┘                └──────────────────────────┘
        Every connection is opened by the runner, over HTTPS.
```

The server side fits the pattern Remix Studio already uses for asynchronous
providers. `generate()` creates a task and returns its ID, and `checkStatus()`
reads that task until it is done. Album saving, thumbnails, storage quota, Ultra
HDR and retry then work as they do today.

**Why long polling over HTTPS:** it passes through home networks and proxies,
needs no message broker, and the queue lives in the PostgreSQL database Remix
Studio already has. A claim request waits up to 25 seconds for work, so a new job
starts almost at once. A WebSocket can be added later if needed.

## 3. Sign-in: OAuth client credentials

The runner is a machine with no user at a browser, so it signs in with the OAuth
`client_credentials` grant: it exchanges its own `client_id` and `client_secret` at
`POST /token` for an access token that lasts one hour, and asks for a new one before the
old one expires. Remix Studio stores only the secret's hash.

There are two ways to get that credential:

| | Through a link | By hand |
|---|---|---|
| How | `register` or `start` shows a link. The user opens it and chooses **Authorize** | The user chooses **Add runner** and copies the client ID and secret, shown once |
| Access ends | After 7, 30, 90 or 365 days, or never. The user chooses; 30 days is the default | Never |
| Name | The machine's name, or `--name` | Chosen by the user |

### Authorizing through a link

This is the OAuth device flow (RFC 8628) with PKCE. The link carries the request, so there
is no code to type.

1. The runner makes a PKCE verifier and sends its challenge, name and hardware to
   `POST /authorize/device`. It gets a device code, which it keeps, and a link to show.
2. The user opens the link on any device, signs in, sees which machine asks, chooses when
   access ends, and chooses **Authorize**.
3. The runner asks `POST /token` every few seconds. Once authorized, it gets its credential
   and first access token, and connects.

- **The link alone gives nothing away.** Collecting the credential takes the device code and
  the verifier, which never leave the runner.
- **There is no code to compare**, so the page tells the user to authorize only a runner they
  just started, and shows its name and hardware.
- A link works once and for 30 minutes. `start` shows a new one when it expires, and waits
  until someone answers. A model given with `--deploy` downloads meanwhile.
- The credential is made when the runner collects it, so a runner that gave up leaves nothing
  behind.
- Authorizing a machine that is already the user's runner renews that runner instead of adding
  another. A Colab session takes over the user's earlier Colab runner if that is offline.
- When access ends, sign-in is refused and the runner list says so. Access tokens never outlast
  the access they were issued for.

**One credential, one runner.** The credential is the runner's identity, so the
server always knows which machine did what.

- It is reusable until its access ends, and works after a restart or a reinstall on the same
  or a replacement machine.
- It cannot be used by two machines at once. Each installation also sends its own
  `installation_id`. While one is online, a second one with the same credential is
  refused with `409 credential_in_use`.
- **Redeploying with the same credential works**, for example in a new Colab session.
  If the old session ended without signing off, the server still counts it as online
  for up to 90 seconds. The new runner keeps trying for 2 minutes, then takes over as
  the same runner. Only if the old one is still active after that does it stop and
  say that the credential is in use elsewhere.

**Losing or leaking a secret:** the user can rotate it, or disable that one runner.
Either also revokes the access tokens already issued. Other runners keep working.

### Who owns a runner

```text
User A ── "Remix Runner" provider ──┬── studio-mac     (own credential)
                                    ├── macbook        (own credential)
                                    └── office-mac     (own credential)

User B ── "Remix Runner" provider ───── bs-mac-mini    (own credential)
```

- A user can register many runners, up to a limit the admin sets (section 10). Only
  that user can rename, pause or remove them, or see their jobs.
- All of a user's runners form one pool. Remix Studio shows the pool as a single
  "Remix Runner" provider, created with the first runner, so the user picks a model
  and not a machine. Each user has at most one such provider.
- A runner receives only its owner's jobs. The server takes the user from the
  credential, never from anything the runner sends.
- A runner cannot be moved to another user. Remove it and register it again.
- If the user is disabled or deleted, their runners stop getting jobs at once.

### What must change in Remix Studio

Today `/token` accepts only `authorization_code` and `refresh_token`.

| Change | Reason |
|---|---|
| Add the `client_credentials` grant | Not supported today |
| Add a `runner:work` scope, valid only on `/api/runner/v1` | A runner must not reach MCP, libraries or albums |
| Issue `runner:work` only to runner clients | `/register` is public and lets a client choose its grant types. Neither it, `/authorize`, nor personal access tokens may hand out this scope or grant |
| Link each runner client to exactly one `Runner` record | The credential then always leads to one runner and one user |
| Refuse clients with no owner, and disabled users | `createdByUserId` becomes null when a user is deleted |
| Return no refresh token, and clean up expired tokens | The runner can always ask again; hourly tokens would otherwise pile up |

## 4. Going online: models and options

Each time the runner starts or reconnects, it opens a session and sends its
manifest. The server stores it and replies with the timing settings to follow (section 6).

```json
{
  "protocol": 1,
  "installationId": "5b0c…",
  "runnerVersion": "0.1.0",
  "hardware": { "platform": "macos-arm64", "device": "Apple M1 Max", "memoryGb": 64 },
  "slots": 1,
  "models": [
    {
      "id": "minimax-h3-image",
      "name": "MiniMax H3 Image, INT8 (Apple Silicon)",
      "category": "image",
      "version": "int8",
      "revision": "h3-image-mlx-0.1.0a10",
      "backend": "mlx",
      "options": {
        "aspectRatios": ["1:1", "5:4", "4:5", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "2:1", "1:2", "21:9", "9:21", "3:1", "1:3"],
        "qualities": ["2K", "4K"],
        "supportsReferenceImages": true
      },
      "inputLimits": {
        "maxFiles": 16,
        "image": { "maxFiles": 16, "roles": ["reference"] }
      },
      "outputs": ["image"]
    }
  ]
}
```

- `options` uses the same names as Remix Studio's `ModelConfig.options`, so the
  existing pickers can show them.
- `inputLimits` and `outputs` are new. They say which file types a model accepts, how
  many of each, and what it produces. A type that is not listed is not accepted.
- `"task": "upscale"` marks a model that enlarges one file. Its `qualities` (images) or
  `resolutions` (videos) are scales such as `4x`, or a size to reach such as `4K`, its `aspectRatios` are empty, and its tasks
  have an empty `prompt` and exactly one input. The size follows from that input. A model
  that makes something from a prompt leaves `task` out.
- The runner advertises only model versions that are deployed and active (section 5).
  It sends the manifest again when that changes, without a restart.
- Each version is a separate choice in Remix Studio, identified as
  `minimax-h3-image@int8`, because versions give different images.
- The server validates the manifest: known fields, size limits, plain text names.
- The model list is saved on the provider. It stays visible while every runner is
  offline, marked "offline". New jobs still wait in the queue, up to the wait
  timeout in section 6.
- With several runners, the provider shows the combined list. A runner is only
  given tasks for versions it has active.
- If runners report different options for the same version, Remix Studio offers only
  what all of them support, so any of them can take the job.

**Model lists are fixed in code today.** `PROVIDER_MODELS_MAP` in `src/types.ts`
is a constant, and about ten files read it directly. For this provider type,
`getProviderRecordModels()` and `getAllProviderRecordModels()` will read the saved
manifest, and the direct readers in the UI and MCP tools must go through them.

### Output sizes for MiniMax-H3-Image

The model works best from about 4 to 20 megapixels, and needs sides that are
multiples of 32. `h3-image-mlx` allows up to 4096 per side.

| Aspect ratio | 2K (about 4 MP) | 4K (about 8.3 MP) |
|---|---|---|
| 1:1 | 2048×2048 | 2880×2880 |
| 5:4 / 4:5 | 2240×1792 | 3200×2560 |
| 4:3 / 3:4 | 2432×1824 | 3328×2496 |
| 3:2 / 2:3 | 2496×1664 | 3552×2368 |
| 16:9 / 9:16 | 2720×1530 (renders 2720×1536) | 3840×2160 (renders 3840×2176) |
| 2:1 / 1:2 | 2880×1440 | 4096×2048 |
| 21:9 / 9:21 | 3136×1344 | 4032×1728 |
| 3:1 / 1:3 | 3552×1184 | 4032×1344 |

Where the exact shape does not fit the 32-pixel grid, the runner renders slightly
larger and trims the edges evenly.

## 5. Deploying model versions

Deployment is built into the runner. A **version** is a fixed set of files with
known hashes, plus the backend and options that go with them.

### Versions of MiniMax-H3-Image

| Version | Disk space | Runs on | Plan |
|---|---|---|---|
| `int8` | 49.3 GB | Apple Silicon | First version, the default |
| `bf16` | 92.9 GB, or 91.7 GB more beside `int8` | Apple Silicon | First version, marked experimental: the library's author has not tested full image generation |
| `p-h3-image` | Not checked | Apple Silicon | Later: text-to-image only |
| `int8-cuda` | About 47.5 GB | NVIDIA (CUDA) | First version, marked experimental: code-reviewed only, **untested on Colab** |

### The CUDA version

`int8-cuda` uses INT8 with ConvRot, run by
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio/blob/main/docs/en/Model_Details/MiniMax-H3-Image.md),
a Python library that supports both text-to-image and editing.

| Part | File | Size |
|---|---|---|
| Image model | `DiffSynth-Studio/MiniMax-H3-Image-EntroPack`: `models/dit_8bit_int8.safetensors` | 20.2 GB |
| Text encoder | `DiffSynth-Studio/EntroPackPreQuants`: `models/MiniMax-H3/text_encoder_int8_convrot.safetensors` | 26.6 GB |
| Image decoder | `DiffSynth-Studio/MiniMax-H3-Image-EntroPack`: `models/vae_int8.safetensors` | 0.8 GB |
| Output heads, processor | `MiniMax/MiniMax-H3-Image` | Under 0.1 GB |

**Status: untested on Colab.** We have not run this setup on any NVIDIA GPU, and found
no published Colab results for DiffSynth-Studio. The table shows what is expected,
based mostly on [Unsloth's tests](https://unsloth.ai/docs/models/minimax-h3-image) of
its own INT8-ConvRot files in different software.

| Colab GPU | Expected |
|---|---|
| A100 40 GB | Runs, with parts streamed from system memory. **Test this one first** |
| A100 80 GB, H100 80 GB | Should fit fully on the GPU: Unsloth's peak was 54 GB, on a 96 GB card |
| G4 (RTX PRO 6000, 96 GB) | Fits fully on the GPU |
| L4 24 GB | Should run by streaming. DiffSynth-Studio has a recipe for 24 GB cards |
| T4 15 GB | **Not supported.** This build needs CUDA compute capability 8.0 or newer, and the T4 has 7.5 |

- It is a separate version from the Apple Silicon `int8`, and the two are never paired.
  Remix Studio shows them as two choices, "INT8 (Apple Silicon)" and "INT8 (NVIDIA)".
  A job for one never goes to a runner that has only the other.
- It needs Linux, Triton and a GPU with compute capability 8.0 or newer. Deployment
  checks this first.
- **Fallback:** if these files cause trouble, DiffSynth-Studio also has examples for the
  Comfy-Org INT8 files that the Apple Silicon version uses.
- FP8 is the same size but further from the original's quality. GGUF is smaller but
  slower on large GPUs. The original BF16 files need about 135 GB of disk.
- Remix Studio and `models list` show it as experimental. That mark is removed for each
  GPU once the tests in section 11 pass on it.

### Commands

| Command | Purpose |
|---|---|
| `remix-runner models list` | Show available, deployed and active versions |
| `remix-runner models deploy minimax-h3-image@int8` | Download, verify and activate |
| `remix-runner models deactivate …@int8` | Stop offering it but keep the files |
| `remix-runner models activate …@int8` | Offer it again |
| `remix-runner models remove …@int8` | Delete its files, after confirming |
| `remix-runner models import …@int8 --from <folder>` | Use files already on disk |

### What a deployment does

1. **Check** the chip, memory, backend and free disk space. Stop early if it cannot fit.
2. **Download**, resuming if interrupted, from ModelScope or Hugging Face.
3. **Verify** every file against its SHA-256.
4. **Test** by generating one small image.
5. **Activate** and tell the server. Until this succeeds, nothing changes for jobs.

- **Several versions can be active at once.** This costs disk space, not memory,
  because the runner loads a model only while a job uses it.
- **Shared files are stored once.** INT8 and BF16 use the same decoder and tokenizer.
- **Updating:** a new revision is deployed beside the old one and replaces it only
  after its test passes. The old one stays until removed, so going back is quick.
- **Removing** waits for a running job to finish. If no other runner has that
  version, waiting jobs follow the wait timeout in section 6.
- **Catalogue:** versions come from a list shipped with the runner, with pinned
  sources and hashes. It never downloads from an address the server supplies.

In the first version, deployment is started on the runner's own machine. Starting it
from the Remix Studio website can come later, limited to the same catalogue.

## 6. The queue

### Task states

```text
queued ──claim──► running ──upload + complete──► completed
  ▲                 │
  │                 ├── fail (can retry) or lease lost ──► queued
  └─────────────────┤
                    ├── fail (final) or 3 attempts used ─► failed
                    └── job cancelled or deleted ────────► cancelled

queued ──no runner supports it until the timeout──► failed
```

- **Claim:** one database update moves the oldest matching task to `running`, so
  two runners can never take the same task.
- **Lease:** a claimed task belongs to the runner for 90 seconds. Heartbeats every
  20 seconds extend it, during long GPU steps too. There is no total time limit,
  because a large edit can take a long time.
- **Lost runner:** when the lease runs out, the task goes back to the queue. After
  three attempts it fails with a clear message.
- **Retry elsewhere:** a retried task goes to a different suitable runner if one is
  online, so one bad machine does not use up all three attempts.
- **Attempt number:** each claim gets a new one, and every later call includes it.
  A runner that wakes from sleep cannot overwrite a newer attempt's result.
- **Stalled task:** if one stage reports nothing for 30 minutes, the runner stops
  it and reports a failure. The limit is configurable.
- **Delivery:** a task can run twice after a crash, but its result is saved once.

### When no runner supports the selected model

The job stays in the queue and waits. It does not fail at once, and it does not
switch to another model or version.

- **If a suitable runner comes online in time**, it takes the job as normal.
- **If the wait timeout passes first**, the job fails with "No runner supporting
  MiniMax H3 Image, INT8 (Apple Silicon) came online within 2 hours". The user can press Retry.
- **The default is 2 hours**, the same limit Remix Studio uses for stuck jobs today.
  Each user can change it for their own runners.
- **The clock runs only while no suitable runner is available**, whether offline,
  paused, too old, or without that version. It resets when one appears, so a job waiting its
  turn behind others on a busy runner does not time out.
- The start of the wait is saved in the database, so a server restart does not reset it.

### Load balancing

Runners ask for work when they have a free slot, so the load balances itself: a busy
runner does not ask, and a faster one asks more often.

- **Who gets a job:** any of the user's online runners with that model version active
  and a free slot. If several are waiting, the one idle longest gets it.
- **Order:** oldest job first. A job waiting for a suitable runner does not hold up
  the ones behind it.
- **Slots:** one per runner by default, since one image can use the whole GPU.
- **Total capacity:** the sum of the slots of the user's online runners, so adding a
  runner adds capacity at once. The provider's own concurrency setting is not used.
- **Runner lost:** its job goes to another runner after the lease ends.
- **Pausing:** a runner can be paused in Remix Studio. It finishes its current job
  and takes no more.
- **Only the same version balances.** To share the load, deploy the same version on
  each machine. The same seed may still give slightly different images on different
  chips, so the album records which runner made each image.

### API: `/api/runner/v1`

All calls need a token with `runner:work`.

| Call | Purpose |
|---|---|
| `POST /sessions` | Go online with the manifest; returns session ID and timings |
| `POST /sessions/:id/heartbeat` | Stay online, extend leases, learn about cancellations |
| `DELETE /sessions/:id` | Go offline cleanly |
| `POST /tasks/claim` | Wait up to 25 s for a task; `204` when there is none |
| `GET /tasks/:id/inputs/:n` | Get an input file that is not in the cache: a signed link, or the file itself |
| `POST /tasks/:id/events` | Send progress and log lines |
| `PUT /tasks/:id/outputs/:n` | Upload a result, with its type and SHA-256 |
| `POST /tasks/:id/complete` | Finish, with the seed, size and timings used |
| `POST /tasks/:id/fail` | Report an error and whether a retry could help |

A deleted job deletes its task, so the next call returns `410 Gone` and the runner
stops working on it. Results are uploaded through the server.

A task looks like this:

```json
{
  "id": "…", "attempt": 1, "model": "minimax-h3-image", "version": "int8",
  "prompt": "Replace the cup in <Picture 1> with the bird from <Picture 2>.",
  "options": { "aspectRatio": "16:9", "quality": "4K", "seed": null },
  "inputs": [
    { "index": 0, "type": "image", "role": "reference",
      "mimeType": "image/png", "bytes": 1239722, "sha256": "…" },
    { "index": 1, "type": "image", "role": "reference",
      "mimeType": "image/jpeg", "bytes": 482110, "sha256": "…" }
  ],
  "output": { "type": "image" }
}
```

With no seed, the runner picks a random one and reports it.

### Ready for video

The first version only makes images, but the job format is built for video from the
start. Changing it later would mean updating every runner.

- **Every input** has a `type` (`image`, `video` or `audio`) and a `role` (`reference`,
  `first_frame` or `last_frame`). Video and audio inputs also give their length in
  seconds. The order matters, because prompts refer to `<Picture 1>`, `<Video 1>` and
  `<Audio 1>`, counted separately for each type.
- **Every task** says what result it wants: `image` now, `video` later. Remix Studio
  already has `server/queue/video-processor.ts` for saving finished videos.
- **Options** can carry `resolution` and `duration` for video, using the names Remix
  Studio already has. Remix Studio jobs already store image, video and audio references.
- **Unknown values are refused.** A runner that meets a type or role it does not know
  reports a clear failure and never guesses.

For example, a future runner for MiniMax H3's reference model would report this:

```json
"inputLimits": {
  "maxFiles": 12,
  "image": { "maxFiles": 9, "roles": ["reference"] },
  "video": { "maxFiles": 3, "roles": ["reference"], "minSeconds": 2, "maxSeconds": 15, "maxTotalSeconds": 15 },
  "audio": { "maxFiles": 3, "roles": ["reference"], "minSeconds": 2, "maxSeconds": 15, "maxTotalSeconds": 15 }
},
"outputs": ["video"]
```

Notes for that later work, from the
[model card](https://huggingface.co/MiniMaxAI/MiniMax-H3), checked on 2026-12-29:

- There are two models. FL2VA takes text and an optional first and last frame. Ref2VA
  takes text with image, video and audio references. Each is a separate model here.
- Output is 4–15 seconds at 24 frames per second, with stereo sound. Only 768p can be run
  locally, because the 2K step has not been released.
- MiniMax's prompt-improving step is online only, and it calls that step critical to quality.
- The INT8 text encoder is the same file as in the Apple Silicon `int8` version. Each
  video model adds roughly 25–27 GB.
- Upload size limits, cache size and the 30-minute stall limit need another look then.

### Reusing reference files

Variations of a job often use the same reference files, so the runner downloads each
one only once. This works the same way for images, video and audio.

1. Every task lists its input files with their **fingerprint**: the SHA-256 of the file's
   contents. File names do not matter, and a changed file gets a new fingerprint.
2. The runner looks for each fingerprint in its local cache.
3. **If it is there**, the runner checks that the file is intact and uses it. Nothing is
   downloaded.
4. **If it is missing**, the runner calls `GET /tasks/:id/inputs/:n`. The server answers
   with a signed link that expires after 10 minutes. If storage cannot be reached from
   outside, the server sends the file itself.
5. The runner checks the download against the fingerprint, then caches it. A file that
   does not match is thrown away and the download is tried again.

- **Size:** 2 GB by default, set in the runner's `config.toml`. When it is full, the files
  unused for longest go first, but never one that a running task needs. Files unused
  for 7 days are also removed.
- **Turning it off:** setting the size to 0 deletes them after each task.
- **Clearing it:** `remix-runner cache clear`. The cache is also cleared when the runner is
  registered with a different credential, so one user's files never reach another.
- **On Colab** the cache lasts only as long as the session.
- **On the server:** the fingerprint is worked out once per file and saved. Remix Studio
  already fingerprints reference images for other providers in `server/services/provider-upload-cache.ts`.

### Timing settings

The admin can change these in Remix Studio's system settings, without updating or
restarting any runner. The server sends them when a runner goes online, and again with
each heartbeat reply, so a change reaches every online runner at its next heartbeat.

| Setting | Default | Allowed | What it affects |
|---|---|---|---|
| Heartbeat interval | 20 s | 5–60 s | How soon a lost runner is noticed |
| Lost-runner limit (lease) | 90 s | 30–600 s, and at least 3 heartbeats | How long before its job goes to another runner |
| Job check wait | 25 s | 5–50 s | How long one request waits for a job before asking again |

- **A longer job check wait does not delay jobs.** The server answers a waiting request as
  soon as a job arrives.
- Shorter intervals mean more requests. With 500 runners, a 5-second heartbeat is 100
  requests per second, not 25.
- A changed lease applies from each runner's next heartbeat, so no running job is cut off.
- The server refuses values outside these limits.

Times given elsewhere in this plan are the defaults.

### New tables

- **`Runner`**: user, provider, OAuth client (one to one), name, pause state and
  reason, failures in a row, software version, `installation_id`, hardware, manifest, slots, session, last seen
- **`RunnerTask`**: user, job, provider, model, version, request, state, attempt,
  runner, lease expiry, no-runner-since time, progress, output key, error, timestamps
- **`RunnerTaskLog`**: task, sequence number, level, message, time

`RunnerTask` is indexed by user, state, model version and creation time, so a claim
stays fast however many jobs other users have.

Each needs a proper Prisma migration (`migrate dev`, never `db push`).

### What must change in the existing queue

| Today | Needed |
|---|---|
| `QueueManager` and `DetachedPoller` stop when a provider has no API key | Let this provider type run without one |
| `buildGenerator()` receives only a type, key and URL | Give the runner generator database access, provider ID and job ID |
| `DetachedPoller` fails any job after 2 hours, waiting time included | Skip that rule for runner tasks. The wait timeout covers waiting, and leases cover running |
| Detached jobs are checked every 30 seconds, one by one | Finish a job as soon as its runner calls `complete`. Keep the 30-second check only as a safety net, and only for finished tasks, so waiting jobs cost nothing |
| `cancelRemoteTasks()` runs only when a project is deleted | Deleting a single job must cancel its task too |
| `QueueManager` holds jobs in memory until the provider has a free slot, and the first one blocks the rest | Hand runner jobs to the `RunnerTask` queue straight away, and let it do the waiting and balancing |

An uploaded result is kept for 24 hours after completion. If saving to the album
fails, for example on a full quota, Retry reuses it instead of rendering again.

## 7. Progress and logs

`h3-image-mlx` runs separate stages. Its denoiser already has a progress callback
for each of the six steps, but its public `generate()` does not expose it. The
runner will start the stages itself, each in its own process so that memory is
freed between them, and pass that callback in.

| Stage | Reported as |
|---|---|
| Getting reference files | `inputs`, 1 of n, and whether it was cached or downloaded |
| Reading the prompt | `text` |
| Encoding reference images | `references` |
| Generating | `denoise`, step 1–6 of 6 |
| Decoding | `decode` |
| Uploading | `upload` |

This uses private parts of the library, so its version stays pinned at `0.1.0a10`
and a test checks that the hooks still exist.

- **In Remix Studio:** a waiting job shows either "In queue" or "Waiting for a runner
  that supports this model", with the time left. A running job shows the stage, step
  and runner name. Progress goes through the existing live updates, at most once
  every two seconds per task, without reloading the project each time.
- **On the runner:** readable lines in the terminal and rotating JSON log files.
- **Log lines sent to the server:** limited to 500 per task, and deleted after 14
  days. Prompts, tokens and secrets are never logged.
- **Offline spells:** the runner keeps working, holds its events, and sends them on
  reconnecting. Sequence numbers prevent duplicates.

## 8. The runner program

Python 3.12, managed with `uv`. Python is the natural choice because MLX and the
NVIDIA libraries are Python.

```text
remix-runner/
├── docs/design/PLAN.md
├── pyproject.toml
├── src/remix_runner/
│   ├── cli.py            commands
│   ├── config.py         settings and secret storage
│   ├── client.py         OAuth and API calls
│   ├── worker.py         session, heartbeat, claim loop
│   ├── deploy.py         download, verify, activate
│   ├── cache.py          reference files by fingerprint
│   ├── protocol.py       message types
│   └── models/
│       ├── base.py       what every model must provide
│       └── minimax_h3_image/
│           ├── versions.json files, hashes and sources
│           ├── manifest.py   options and sizes
│           ├── mlx.py        Apple Silicon backend
│           └── cuda.py       NVIDIA backend
└── tests/
```

### Main commands

| Command | Purpose |
|---|---|
| `remix-runner register` | Connect through a link, or with `--client-id` and a secret; save the credential |
| `remix-runner doctor` | Check hardware, disk, model files and connection |
| `remix-runner models …` | Deploy and manage model versions (section 5) |
| `remix-runner cache clear` | Delete cached reference files |
| `remix-runner run-local` | Generate without the server, for testing |
| `remix-runner start` | Go online and work until stopped. Shows a link if it has no working credential. `--deploy` gets a model meanwhile |
| `remix-runner service install` | Start at login through launchd |

- Settings live in `~/.config/remix-runner/config.toml`. The secret goes in the
  macOS Keychain. On machines without one it goes in `secret.json` beside the settings,
  which only the user's account can read, or in an environment variable.
- `models import` can use model files that are already on the machine, without copying them.
- The MLX and DiffSynth-Studio libraries are optional extras (`mlx` and `cuda`), so each
  machine installs only its own. Both are pinned to exact versions.
- **On Colab**, a new session starts empty. `start --server … --deploy …` shows a link and
  downloads the model again at the same time. With the server URL, `client_id` and secret in
  environment variables it needs no link. The launchd service is for Macs only, and never
  shows a link, since nobody would see it.
- The runner stops the Mac from sleeping while a task is running.
- `Ctrl-C` finishes the current task first. A second one stops at once and returns
  the task to the queue.

### Adding a model later

Each model is one folder that provides four things: its list of versions, its
manifest, a check that its files are ready, and a
`generate(request, progress, cancel)` function. Backends such as MLX or CUDA sit
inside the model folder. The worker, protocol and server stay the same.

## 9. Security

- The server can only choose a model and options the runner advertised. It cannot
  send code, shell commands or file paths.
- The only links a runner follows are signed links to a task's own input files. They
  must use HTTPS (except `localhost`) and match the fingerprint. The runner never sends
  its access token to them.
- The runner requires HTTPS, except for `localhost`.
- A credential can claim only its own user's waiting tasks. It can read inputs, report
  on or upload to a task only while its runner holds that task.
- Every database query for runners and tasks filters by user as well as by ID.
- The server checks uploads: size limit, real file type, the type the task asked for,
  matching hash.
- Results are deleted from the runner once uploaded. Reference files stay in its
  cache, readable only by the account that runs it, until they expire or are cleared.
- Token requests and failed sign-ins are rate limited.

## 10. Many users, many runners

Each user has a separate pool of runners and a separate queue. The server handles
many small pools, not one large fleet.

### Features

| Feature | How it works | When |
|---|---|---|
| **Runners page** | Lists the user's runners with status, current job, model versions, software version and last error. Add, rename, pause, resume, rotate the secret, remove | First version |
| **Fairness between users** | Runners take jobs only from their owner's queue, so one user's 500 jobs never delay another user | First version |
| **Automatic pause** | After failing 3 different jobs in a row, a runner is paused and its owner sees why. It resumes when the owner says so. A success resets the count | First version |
| **Version check** | The server states the oldest runner version it accepts. An older runner finishes its job, takes no more, and shows "Update needed". Updating is done on the machine | First version |
| **Limits** | Runners per user (10 by default) and waiting jobs per user (1,000 by default). The admin can change both | First version |
| **Admin page** | All runners by user, with online state, version, failure rate and longest wait. The admin can disable a runner, but this page shows no prompts or images | Later |
| **Tags** | Labels such as "studio" for filtering and bulk actions. They do not affect which runner gets a job | Later |
| **Adding several at once** | Creates several runners in one step, each with its own credential | Later |
| **Alerts** | Tells the owner when a runner stays offline or a job has no suitable runner | Later |

A runner is always in one of these states: online and idle, busy, paused by its
owner, paused after failures, update needed, disabled by the admin, or offline.

### Expected load

Estimates for 500 runners, all online:

| Activity | Load |
|---|---|
| Heartbeats, every 20 s | 25 requests per second |
| Waiting for work, 25 s each | 20 requests per second, up to 500 open connections |
| New access tokens, every hour | About 1 every 7 seconds |
| Progress | Small, because each image step takes many seconds |

One server process and PostgreSQL should handle this. A load test will confirm it.

### Built in from the start

These are hard to add later:

1. **Wake only the right runners.** A new job wakes only its owner's waiting runners.
   A waiting claim request must not query the database in a loop or hold a database
   connection.
2. **Stream images.** Uploads go straight through to storage and are not held whole
   in server memory. Making thumbnails needs the full image, so only a few run at once.
3. **Keep all state in PostgreSQL.** A restart loses nothing.
4. **Spread out reconnects.** After a server restart, runners reconnect at random
   times within 30 seconds, not all at once.

**A second server later:** claims are already safe across several servers, because the
database decides who gets a task. PostgreSQL `LISTEN/NOTIFY` would carry the wake-up
between them. The rest of Remix Studio's queue still runs in one process, so that
would have to change first.

**No queue library:** pg-boss was considered. Runner sign-in, progress, matching and
the wait timeout would still be our own code, and job state would live in two places.
The queue code sits behind four calls (`enqueue`, `claim`, `renew`, `finish`), so it
can be replaced later without changing the runners.

## 11. Phases

| Phase | Work | Done when |
|---|---|---|
| **1. Local engine** | Runner project, H3 model folder, MLX backend, model deployment, `run-local` | INT8 is imported; one text and one edit image are generated at 2K, with step progress; stopping mid-run frees the GPU |
| **2. Server queue** | OAuth grant, tables, runner API, load balancing, provider type, automatic pause, version check, limits | Two fake runners of one user share that user's queue in tests, the images reach an album, and another user's runner sees none of it; the 500-runner load test passes |
| **3. Connect them** | `register`, `start`, reconnecting, cancelling | A job started in Remix Studio renders on the Mac and appears in the album |
| **4. UI and daily use** | Runners page (add, rename, pause, rotate secret, remove), runner status, progress display, all six UI languages, launchd service | A new user can set up a runner from the instructions alone |
| **5. NVIDIA version** | `int8-cuda` with DiffSynth-Studio, deployment on Linux, starting on Colab | The code is reviewed and the checks below that need no GPU pass. It stays marked experimental |
| **6. Next** | Real NVIDIA tests, admin page, tags, adding several runners at once, alerts, more models | Order decided after phase 5 |

Phases 1 and 2 do not depend on each other. The protocol in sections 4 and 6
should be agreed before either starts.

### Tests that must pass before phase 4

- Two runners claim at once: only one gets the task
- The runner is killed mid-task: the task returns to the queue and completes
- The network drops for 5 minutes: the task is not lost or saved twice
- The server restarts mid-task: work continues
- A job is deleted mid-task: the runner stops
- No runner supports the model: the job waits, then fails when the timeout passes
- A suitable runner comes online just before the timeout: the job runs
- A job waits more than 2 hours behind others on a busy runner: it does not fail
- The secret is rotated: old secret and old tokens stop working, other runners do not notice
- A runner starts without a credential: it shows a link, downloads its model, and goes online once authorized
- Someone has the link but not the device code and verifier: they get no credential
- Access ends: the runner is refused and says so, and works again as the same runner once renewed
- A second machine uses a credential already online: it is refused
- Ten jobs and two runners: both work at the same time, and no job runs twice
- Runners with different versions: each gets only jobs it can run
- A deployment is interrupted, or a file is damaged: the active version keeps working
- Two users each have a runner with the same model: neither ever gets the other's jobs
- A user guesses another user's runner or task ID: the server answers "not found"
- A user is disabled: their runners stop getting jobs
- 100 users with 5 simulated runners each: a new job starts within 2 seconds, and no job
  is lost, run twice or given to the wrong user
- One user queues 500 jobs: another user's job still starts at once
- A runner fails 3 different jobs in a row: it is paused, and its jobs go elsewhere
- One bad job fails on several runners: the job fails, and no runner is paused
- A runner is too old: it finishes its job and gets no more
- A user reaches a limit: they see a clear message, and existing jobs carry on
- The server restarts with 500 runners online: all reconnect within a minute
- Ten variations with the same reference image: it is downloaded once
- A task has an input type or role the runner does not know: it fails with a clear message
- A made-up video model on a fake runner receives image, video and audio inputs and returns
  a small video, using the same format
- A cached image is damaged or was changed: it is downloaded again, never used
- The cache is full: the oldest unused images go, and running tasks keep theirs
- A signed link has expired: the runner asks for a new one and continues
- The heartbeat interval is changed: online runners follow it, and no running job is lost
- A runner token cannot call `/mcp` or `/api/open`

### Checks for the CUDA version, in phase 5, without a GPU

These find mistakes in the code. They cannot show that it runs on a real GPU.

- A code review against DiffSynth-Studio's source and its own examples, at a pinned version
- Every file in the version list exists, with the expected size and hash
- The worker, progress, cancelling and upload code pass their tests with a fake model
- On a machine without a suitable GPU, deployment stops early with a clear message

### Real tests for the CUDA version, later

These wait until there is time. Run on a Colab A100 40 GB first, then on each other GPU we want to support:

- The version deploys
- One text image and one edit image are generated at 2K and at 4K
- Peak GPU memory, peak system memory and time are recorded
- Progress is reported for each of the six steps, and stopping mid-run frees the GPU

## 12. Expected speed

Measured on the M1 Max (64 GB) with `h3-image-mlx`, one run each:

| Test | Time |
|---|---|
| 1280×720, text only, prompt already encoded | 47 s |
| 3840×2160, text only, prompt already encoded | 9 min 34 s |
| 512×512, one reference image | 2 min 43 s |
| 512×512, two reference images | about 5 min |

2K, and 4K with reference images, are not measured yet. Phase 1 should measure
them, and 2K should be the default quality.

## 13. Decisions

**Settled**

- One credential belongs to exactly one runner, and is never shared.
- Every runner is registered to one user, and runs only that user's jobs.
- A user can have many runners, and their jobs are load balanced across them.
- The runner deploys models itself and supports several versions.
- If no runner supports the selected model, the job waits until a timeout, then fails.
- The design target is 100 users, each with several runners.
- Apple Silicon and NVIDIA versions stay separate choices and are not paired.
- The NVIDIA version is implemented and code-reviewed now. Real GPU tests come later.
- Reference files are matched by fingerprint and downloaded only when missing.
- The job format supports image, video and audio inputs and video results from the start.
  The first version generates images only.
- The heartbeat and job check times can be changed on the server.
- The build happens in a new conversation, starting from section 14.

**Assumed unless you change them**

- The wait timeout is 2 hours by default.
- Limits are 10 runners and 1,000 waiting jobs per user by default.
- A runner is paused after failing 3 different jobs in a row.
- Only 2K and 4K are offered. A 1K draft is faster, but below the size the model is
  made for.
- The reference file cache holds up to 2 GB, for up to 7 days without use.
- Deployment starts from the runner's machine, not from the website.
- The CUDA version is `int8-cuda` with DiffSynth-Studio.

## 14. Starting the work

This section is for whoever builds this, starting with no other background.

### Where things are

| Repository | What it is |
|---|---|
| `remix-runner` | This project |
| `remix-studio` | The Remix Studio server and web app (TypeScript, Hono, Prisma, PostgreSQL) |

### Rules

- **Remix Studio branch:** run `git fetch origin`, then create a new branch from
  `origin/main`.
- **Remix Studio rules** are in its `GEMINI.md`. The main ones: real Prisma migrations and
  never `prisma db push`, every UI text in all six languages (`npm run i18n:check`), no
  `window.confirm`, `npm run check` before a commit, never `--no-verify`.
- **Ask the owner** before committing, pushing, opening a pull request or deploying.

### Where to look in Remix Studio

| Topic | Files |
|---|---|
| OAuth and scopes | `server/routes/oauth.ts`, `server/auth/scopes.ts`, `server/auth/bearer.ts` |
| Providers and models | `src/types.ts`, `server/routes/providers.ts`, `server/services/provider-model-lister.ts`, `src/v2/components/providers/providerMeta.ts`, `src/v2/components/ProviderLogo.tsx`, `server/mcp/tool-definitions.ts` |
| Generators | `server/generators/image-generator.ts`, `server/generators/build-generator.ts` |
| Queue | `server/queue/queue-manager.ts`, `server/queue/detached-poller.ts`, `server/queue/image-processor.ts`, `server/queue/video-processor.ts` |
| Fingerprints, signed links, settings | `server/services/provider-upload-cache.ts`, `server/storage/s3-storage.ts`, `SystemSetting` in `prisma/schema.prisma` |
| Live updates and queue page | `server/live/project-live-hub.ts`, `src/v2/pages/QueueMonitor.tsx` |
| Database and startup | `prisma/schema.prisma`, `server/app.ts` |
| Background reading | `agent/adding-a-new-provider.md`, `agent/queue-architecture-design.md`, `agent/mcp-oauth-implementation.md` |

### First steps

1. Read this plan in full, then the Remix Studio files above.
2. Write the message formats from sections 4 and 6, including the timing settings, in `protocol.py`. The server follows
   the same formats.
3. Build phase 1 and generate a real image on this Mac before starting phase 2.
4. After each phase, run its tests, report the results, and get the owner's go-ahead.

### Check before relying on it

- **Step progress in DiffSynth-Studio:** confirm that it can report each of the six steps
  and be stopped partway.
- **Several reference images:** 16 is the model's stated limit, but only one and two have
  been tried on this Mac.
- **2K sizes:** not yet measured on this Mac.

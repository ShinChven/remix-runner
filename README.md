# Remix Runner

Runs open image and video models on your own computer for [Remix Studio](https://github.com/shinchven/remix-studio).
You start a job in Remix Studio, your computer makes the image or video, and it lands in the project's album.
The computer only makes outgoing connections, so nothing needs to be opened to the internet.

| Model version | Runs on | GPU memory | System RAM, at least | Download | State |
|---|---|---|---|---|---|
| `minimax-h3-image@int8` | Mac with Apple Silicon | Shared | 16 GB | 49.3 GB | Tested on an M1 Max with 64 GB |
| `minimax-h3-image@bf16` | Mac with Apple Silicon | Shared | 32 GB | 92.9 GB | Experimental, not run yet |
| `minimax-h3-video@flash-int8` | Mac with Apple Silicon | Shared | 48 GB | 37.4 GB | Experimental, see [Make videos](#make-videos-on-a-mac) |
| `minimax-h3-video@flash-frames-int8` | Mac with Apple Silicon | Shared | 48 GB | 36.4 GB | Experimental, start and end frame, see [Start and end frames](#start-and-end-frames) |
| `minimax-h3-video@int4` | Mac with Apple Silicon | Shared | 64 GB | 45.0 GB | Experimental, never run, reference images, [takes LoRAs](#loras) |
| `minimax-h3-video@frames-int4` | Mac with Apple Silicon | Shared | 64 GB | 41.2 GB | Experimental, never run, start and end frame, [takes LoRAs](#loras) |
| `ltx-2.5-video@int8` | Mac with Apple Silicon | Shared | 64 GB | 42.4 GB | Experimental, not run yet, see [LTX-2.5 videos](#ltx-25-videos) |
| `ltx-2.5-video@int4` | Mac with Apple Silicon | Shared | 48 GB | 26.3 GB | Experimental, small clips made on an M1 Max with 64 GB, see [LTX-2.5 videos](#ltx-25-videos) |
| `minimax-h3-image@int8-cuda` | Linux with an NVIDIA GPU | 24 GB | 30 GB | 47.5 GB | Experimental, only a small image made on Colab so far |
| `minimax-h3-video@nf4-cuda` | Linux with an NVIDIA GPU | 8 GB or more | 24 GB | 30.5 GB | Experimental, never run, see [Make videos on NVIDIA](#make-videos-on-nvidia) |
| `minimax-h3-video@frames-nf4-cuda` | Linux with an NVIDIA GPU | 8 GB or more | 24 GB | 30.5 GB | Experimental, never run, see [Make videos on NVIDIA](#make-videos-on-nvidia) |
| `minimax-h3-video@fp8-cuda` | Linux with an NVIDIA GPU | 12 GB or more | 40 GB | 61.9 GB | Experimental, never run, see [Make videos on NVIDIA](#make-videos-on-nvidia) |
| `minimax-h3-video@frames-fp8-cuda` | Linux with an NVIDIA GPU | 12 GB or more | 40 GB | 61.9 GB | Experimental, never run, see [Make videos on NVIDIA](#make-videos-on-nvidia) |
| `minimax-h3-video@int8-cuda` | Linux with an NVIDIA GPU | 12 GB or more | 40 GB | 61.9 GB | Experimental, never run, see [Make videos on NVIDIA](#make-videos-on-nvidia) |
| `minimax-h3-video@frames-int8-cuda` | Linux with an NVIDIA GPU | 12 GB or more | 40 GB | 61.9 GB | Experimental, never run, see [Make videos on NVIDIA](#make-videos-on-nvidia) |
| `minimax-h3-video@int8-full-cuda` | Linux with an NVIDIA GPU | 16 GB or more | 48 GB | 75.0 GB | Experimental, never run, see [Make videos on NVIDIA](#make-videos-on-nvidia) |
| `minimax-h3-video@frames-int8-full-cuda` | Linux with an NVIDIA GPU | 16 GB or more | 48 GB | 75.0 GB | Experimental, never run, see [Make videos on NVIDIA](#make-videos-on-nvidia) |
| `minimax-h3-video@bf16-cuda` | Linux with an NVIDIA GPU | 24 GB or more | 56 GB | 81.2 GB | Experimental, never run, see [Make videos on NVIDIA](#make-videos-on-nvidia) |
| `minimax-h3-video@frames-bf16-cuda` | Linux with an NVIDIA GPU | 24 GB or more | 56 GB | 81.2 GB | Experimental, never run, see [Make videos on NVIDIA](#make-videos-on-nvidia) |
| `ltx-2.5-video@int8-cuda` | Linux with an NVIDIA GPU | 16 GB or more | 30 GB | 46.1 GB | Experimental, never run, see [LTX-2.5 videos](#ltx-25-videos) |

## Set up on a Mac

Needs [uv](https://docs.astral.sh/uv/). In this folder:

```bash
uv tool install --python 3.12 --editable '.[mlx]'
```

Download and check the model:

```bash
remix-runner models deploy minimax-h3-image@int8
```

The download uses one connection per file. To try 16, install [aria2](https://aria2.github.io/) and add
`--downloader aria2c`. Whether that is faster depends on your network. Keep the same choice when you continue
an unfinished download: the built-in one cannot continue a file that aria2c started.

Connect it to Remix Studio. This asks for the address and shows a link: open it, choose how long the runner
gets access (30 days unless you change it), and choose **Authorize**.

```bash
remix-runner register
```

Go online:

```bash
remix-runner start
```

In a project, choose the provider **Remix Runner** and its model, then generate as usual.

- `Ctrl-C` finishes the current job first. A second one stops at once and returns the job to the queue.
- `remix-runner service install` goes online now and at every login. `service uninstall` undoes it.
- `remix-runner doctor` checks the machine, the model files and the connection.
- When its access ends, `remix-runner start` shows a new link. For the service, run `remix-runner register`;
  the service goes online again within two minutes. Renewing sends a running job back to the queue.
- A client ID and secret from **Add runner** in Remix Studio do not expire. Use them with
  `remix-runner register --client-id <id>`, which asks for the secret.
- One credential is for one machine at a time. Add another runner for a second machine. All of your
  runners share your jobs.

## Make videos on a Mac

**This is experimental.** It makes clips of 1 to 15 seconds with sound, from a prompt and up to 9 reference
images. It needs [ffmpeg](https://ffmpeg.org/):

```bash
brew install ffmpeg
```

```bash
remix-runner models deploy minimax-h3-video@flash-int8
```

Then restart the runner, and choose the model in a **video** project in Remix Studio. The prompt refers to the
images in order, as `<Picture 1>`, `<Picture 2>` and so on. Describe the sound at the end of the prompt, for
example `overall_soundscape: steady rain, distant traffic.`

The runner offers everything the model and mlx-serve support, whatever your computer is. The model is made for
768p, the default. mlx-serve returns at most 768 MB of uncompressed video, which limits the length of large clips:

| Resolution | 16:9 size | Longest clip |
|---|---|---|
| 360p, 480p, 540p | 640x352, 832x480, 960x544 | 15 seconds |
| 720p | 1280x704 | 12 seconds |
| 768p | 1344x768 | 10 seconds |
| 1080p | 1920x1088 | 5 seconds |
| 1440p | 2560x1440 | 2 seconds |

Time grows faster than the size. On an M1 Max with 64 GB, 5 seconds took 7 min 28 s at 640x352 with 4 steps, and
18 min 56 s at 768x448 with 6 steps. At 768p with 6 steps, 1 second took 12 min 29 s. A large clip can take hours.

mlx-serve also refuses a clip that does not fit in the memory that is free. [Memory for videos](docs/video-memory.md)
lists what each size needs, and how to make room.

The model is [HyperFlow H3 Flash](https://huggingface.co/hancheng-ai/HyperFlow-H3-Flash-REF2VA-MLX-Serve-8bit),
a faster version of MiniMax H3. It runs in [mlx-serve](https://github.com/ddalcu/mlx-serve), which is downloaded
with it and only runs during a job.

### Start and end frames

A second version makes a video that starts on one picture and ends on another, in place of reference images:

```bash
remix-runner models deploy minimax-h3-video@flash-frames-int8
```

It shares about 6 GB with the reference version, so beside it the download is about 31 GB. In Remix Studio it
is a model of its own: attach one picture for the start frame, or two for the start and then the end. A picture
of another shape than the video is cropped around its middle.

```bash
remix-runner run-local --model minimax-h3-video@flash-frames-int8 --first-frame start.png --last-frame end.png \
  --prompt "The boat drifts across the pond to the dock" --aspect-ratio 16:9 --quality 360p --steps 4
```

On an M1 Max with 64 GB, a 5-second 640x352 clip with 4 steps took 5 min 10 s and 21.8 GB of memory.

### Standard H3, for LoRAs

Flash cannot take LoRAs, because parts of the model were removed from it. These two are the standard model in 4 bits,
with a Turbo LoRA that makes it fast. Your own [LoRAs](#loras) go on top. **Neither has made a video yet.**

For reference images. It needs at least one image in every job, and works in 8 steps, or 4 with `run-local --steps 4`:

```bash
remix-runner models deploy minimax-h3-video@int4
```

For a start frame, an end frame or both:

```bash
remix-runner models deploy minimax-h3-video@frames-int4
```

They share the text encoder and decoders with Flash. Beside both Flash versions, `int4` downloads about 23 GB and
`frames-int4` about 19 GB. Keep Flash for faster videos without a LoRA.

## Make videos on NVIDIA

**None of these versions has run on a real GPU yet.** The files and the code are checked against the model
library without one, so expect problems, and treat every memory figure below as an estimate. They make clips
of 1 to 15 seconds with sound on Linux (WSL2 is untested; Windows itself is not supported).

Install once:

```bash
uv sync --extra cuda --no-dev
```

Then copy the command for the model you want. Models with `frames-` in the name take a start frame, an end
frame or both. The others take up to 9 reference images. All of them also work from a prompt alone.

### nf4

GPU memory 8 GB or more, compute capability 7.5. System RAM at least 24 GB, 36 GB recommended. Download 30.5 GB.

Reference images:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@nf4-cuda
```

Start and end frames:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@frames-nf4-cuda
```

### fp8

GPU memory 12 GB or more, compute capability 7.5. System RAM at least 40 GB, 64 GB recommended. Download 61.9 GB.

Reference images:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@fp8-cuda
```

Start and end frames:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@frames-fp8-cuda
```

### int8

GPU memory 12 GB or more, compute capability 8.0. System RAM at least 40 GB, 64 GB recommended. Download 61.9 GB.

Reference images:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@int8-cuda
```

Start and end frames:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@frames-int8-cuda
```

### int8-full

GPU memory 16 GB or more, compute capability 8.0. System RAM at least 48 GB, 80 GB recommended. Download 75.0 GB.

Reference images:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@int8-full-cuda
```

Start and end frames:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@frames-int8-full-cuda
```

### bf16

GPU memory 24 GB or more, compute capability 7.5. System RAM at least 56 GB, 96 GB recommended. Download 81.2 GB.

Reference images:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@bf16-cuda
```

Start and end frames:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@frames-bf16-cuda
```

With less than the recommended RAM, the text encoder is read from disk for every job, which is slower.
`nf4` is the smallest and loses the most quality. `bf16` keeps the video model unpacked, with an INT8 text
encoder. `int8-full` is the unpruned model. Installing both kinds of one precision takes less than twice the
download, because they share files. Leave a few GB of disk free beside the download.

Which to try first. The table names the reference image models; the start and end frame commands are above.

| Your GPU | Try |
|---|---|
| RTX 3060 Ti, 3070, 4060 (8 GB) | `minimax-h3-video@nf4-cuda` |
| RTX 3080, 2080 Ti (10 or 11 GB) | `minimax-h3-video@nf4-cuda` |
| RTX 3060 12 GB, 4070, 5070 | `minimax-h3-video@int8-cuda`, or `minimax-h3-video@nf4-cuda` if it runs out of memory |
| Tesla T4, RTX 2000 series with 16 GB | `minimax-h3-video@nf4-cuda` or `minimax-h3-video@fp8-cuda` |
| RTX 4060 Ti 16 GB, 4080, 5070 Ti, 5080 | `minimax-h3-video@int8-cuda` |
| RTX 3090, 4090, L4 (24 GB) | `minimax-h3-video@int8-cuda`, then `minimax-h3-video@int8-full-cuda` |
| RTX 5090, A100, L40, H100, RTX PRO 6000 | `minimax-h3-video@int8-full-cuda` or `minimax-h3-video@bf16-cuda` |

GTX cards and V100 are too old for the PyTorch build used here.

A card or machine that is too small is refused before anything is downloaded. The versions use the Turbo
LoRAs from [lightx2v](https://huggingface.co/lightx2v/Minimax-h3-Turbo), in 8 steps by default or 4 with
`run-local --steps 4`. They are not the same weights as the Mac's Flash model, so results differ. Start with a
short, small clip: large sizes and long clips may not fit on small cards.

## LTX-2.5 videos

**This is experimental.** Only `int4` has made videos so far, three small ones. The file lists and settings of the other
versions are checked against mlx-serve and DiffSynth-Studio, but expect problems, and treat their memory figures as
estimates.

[LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) makes clips of 1 to 20 seconds with sound, from a prompt
alone or with a start frame, an end frame or both. **It does not take reference images**: use MiniMax H3 for those.
Put spoken words in quotes in the prompt. It always works in 8 steps.

On a Mac, with ffmpeg installed as [above](#make-videos-on-a-mac):

```bash
remix-runner models deploy ltx-2.5-video@int8
```

`int8` is the better one: it loses less quality, and comes with LTX's own, sharper decoder. `int4` is smaller:

```bash
remix-runner models deploy ltx-2.5-video@int4
```

On Linux with an NVIDIA GPU of 16 GB or more, compute capability 8.0 (RTX 3000 series, A100 or newer). With 52 GB
of system RAM or more, the text encoder stays in memory between its uses instead of being read from disk:

```bash
uv sync --extra cuda --no-dev
```

```bash
uv run --no-sync remix-runner models deploy ltx-2.5-video@int8-cuda
```

Run `uv sync` again even if you did it for another model: LTX needs two more packages. Most of the NVIDIA files
come from ModelScope whatever `--source` says, because Lightricks' Hugging Face page asks for a login.

Then restart the runner and choose the model in a **video** project in Remix Studio, or try it without the server:

```bash
remix-runner run-local --model ltx-2.5-video@int8 --first-frame start.png --prompt "The boat drifts across the pond" \
  --aspect-ratio 16:9 --quality 360p --duration 2
```

| Resolution | 16:9 size | Longest clip on a Mac |
|---|---|---|
| 360p, 480p | 704x384, 896x512 | 20 seconds |
| 720p (default) | 1280x704 | 12 seconds |
| 1080p | 1920x1088 | 5 seconds |
| 1440p | 2496x1408 | 3 seconds |

NVIDIA has no such limit, but a long or large clip may not fit on the card. There, 1080p and 1440p are made at half
size and then enlarged by the model. **On a Mac, mlx-serve does not check whether an LTX clip fits in memory**, as it
does for MiniMax H3. Start small and work up.

On an M1 Max with 64 GB, a 2-second 704x384 clip with `int4` took 1 min 50 s, or 2 min with a start and an end frame.
Both used 33.3 GB of memory. `int8` has files that are 16 GB larger, so expect it to need about 50 GB free.

Choose a start and an end frame that the scene can move between in the length of the clip. If they are too different,
the video cuts from one to the other.

## LoRAs

**This is new and experimental.** So far only `ltx-2.5-video@int4` has made short clips with a LoRA. A LoRA is a small file that adds a style, a
character or an object to a model.

| Main model | For `--for` | Works with |
|---|---|---|
| MiniMax H3 with reference images | `minimax-h3-ref2va` | `minimax-h3-video@int4`, and the NVIDIA versions without `frames-` |
| MiniMax H3 with a start and end frame | `minimax-h3-fl2va` | `minimax-h3-video@frames-int4`, and the NVIDIA versions with `frames-` |
| LTX-2.5 | `ltx-2.5` | `ltx-2.5-video@int8` and `int4` on a Mac |

The Flash versions, LTX-2.5 on NVIDIA and H3 Image take no LoRAs.

### Get one from Civitai

Make a token in your [Civitai](https://civitai.com) account settings under **API keys**, and save it once. Searching
works without one.

```bash
remix-runner civitai login
```

Find a LoRA, or copy the link of its page:

```bash
remix-runner loras search "3d animation" --for ltx-2.5
```

```bash
remix-runner loras add "https://civitai.com/models/2895989?modelVersionId=3273961" --for ltx-2.5
```

Without `--for`, it asks which main model the LoRA is for. The page may hold versions for several models, so if the link
names no version, it lists them and asks. Before downloading, it shows the size and asks. The file is checked against
Civitai's SHA-256, and its layers against the main model: a LoRA for another model is refused.

A `.safetensors` file you already have works too:

```bash
remix-runner loras add my-style.safetensors --for minimax-h3-ref2va --name "My Style" --trigger "neon style"
```

This sends the file's SHA-256 to Civitai, never the file, to look up its name and trigger words. `--no-lookup` skips that.

The check cannot tell a LoRA for reference images from one for start and end frames, because both models have the same
layers. If you want to try one with both, repeat `--for`.

### Use it

A running runner reports the LoRA by itself. In Remix Studio, choose a model that takes LoRAs in a video project, then
**LoRA** in the menu that adds images and libraries. Set its strength there, and put its trigger words in the prompt. A
job can use up to 4 LoRAs. Without Remix Studio:

```bash
remix-runner run-local --model ltx-2.5-video@int4 --lora my-style --lora-strength 0.8 --prompt "neon style, a boat on a pond"
```

`remix-runner loras list` shows your LoRAs, `loras remove` deletes one, and `loras check <file>` says which main models a
file fits without adding it. `loras add --help` lists the other options. The Turbo LoRAs that make a model fast are part
of the model's own files and are not in this list.

## Set up on Google Colab

**This is experimental.** It has made a small image on a Colab GPU. Larger images and editing have not been
checked there yet.

You need:

- **A GPU with 24 GB or more**, such as an L4 or A100, and a high-memory runtime (30 GB or more). A T4
  does not work. These need paid compute units. Without them, Colab also does not allow workers like this.
- **Remix Studio at a public `https://` address.** Colab cannot reach `localhost` on your computer.
- **About 60 GB of free disk** on the runtime.

Choose the GPU under **Runtime > Change runtime type**. Paste this into one cell with your own address after
`--server`, and run it. **Add runner** in Remix Studio shows the same cell with the address filled in.

```python
!pip install -q uv \
  && rm -rf /content/remix-runner \
  && git clone -q --depth 1 https://github.com/ShinChven/remix-runner.git /content/remix-runner \
  && cd /content/remix-runner \
  && uv sync --extra cuda --no-dev \
  && uv run --no-sync remix-runner start --server https://studio.example.com \
    --deploy minimax-h3-image@int8-cuda --source huggingface
```

It shows a link: open it and choose **Authorize**. The model downloads meanwhile. The runner goes online as
soon as you authorize it, and takes jobs once the model is there.

This installs the newest version from GitHub. The cell keeps running while the runner is online. If a step
fails, the ones after it do not run. Stop the cell to go offline.

A new Colab session starts empty, so it downloads the model (47.5 GB) again. When Colab ends a session, run
the cell again and authorize it again. It takes over your earlier Colab runner if that one is offline, so
they do not pile up. An unfinished job goes back to the queue by itself.

### Without a link

To start without authorizing each time, use a client ID and secret. Anyone who has them can use this runner.

1. In Remix Studio, choose **Add runner**, then **Use a client ID and secret**. Do not reuse the ones from
   another machine: one credential is for one machine at a time.
2. In Colab, open **Secrets** (the key icon on the left). Add these three and switch on notebook access for
   each. They stay in your Google account and are not saved in the notebook.

   | Name | Value |
   |---|---|
   | `REMIX_RUNNER_SERVER` | The server address |
   | `REMIX_RUNNER_CLIENT_ID` | The client ID |
   | `REMIX_RUNNER_CLIENT_SECRET` | The client secret |

3. Run this cell instead:

```python
import os
from google.colab import userdata

for name in ("REMIX_RUNNER_SERVER", "REMIX_RUNNER_CLIENT_ID", "REMIX_RUNNER_CLIENT_SECRET"):
    os.environ[name] = userdata.get(name)

!pip install -q uv \
  && rm -rf /content/remix-runner \
  && git clone -q --depth 1 https://github.com/ShinChven/remix-runner.git /content/remix-runner \
  && cd /content/remix-runner \
  && uv sync --extra cuda --no-dev \
  && uv run --no-sync remix-runner start \
    --deploy minimax-h3-image@int8-cuda --source huggingface
```

## Set up on your own Linux machine with an NVIDIA GPU

This is the same experimental version. It needs a GPU with 24 GB or more and compute capability 8.0 or newer,
30 GB of memory and about 60 GB of free disk. Deploying checks this before it downloads anything.

```bash
uv sync --extra cuda --no-dev
```

```bash
uv run --no-sync remix-runner models deploy minimax-h3-image@int8-cuda
```

Keep this running. The first time, it asks for the address of Remix Studio and shows a link to authorize it.
You can open the link on any computer or phone.

```bash
uv run --no-sync remix-runner start
```

There is no Keychain here, so the secret is saved in a file that only your account can read. To keep it out of
files, set `REMIX_RUNNER_SERVER`, `REMIX_RUNNER_CLIENT_ID` and `REMIX_RUNNER_CLIENT_SECRET` in the environment.

## Try it without Remix Studio

```bash
remix-runner run-local --prompt "A red apple on a table" --aspect-ratio 3:2
```

To edit, add up to 16 images with `--image`. The prompt refers to them in order:

```bash
remix-runner run-local --image cup.png --prompt "Make the cup in <Picture 1> green"
```

`--quality` is `2K` (default), `4K`, or `0.5K` for a quick test. `--aspect-ratio` is 1:1, 5:4, 4:5,
4:3, 3:4, 3:2, 2:3, 16:9, 9:16, 2:1, 1:2, 21:9, 9:21, 3:1 or 1:3.

To make a video, name the model. `--quality` is then `768p` (default), or `360p` to `1440p`. For Flash,
`--steps` is 6 (default), 4 for speed or 8 for quality:

```bash
remix-runner run-local --model minimax-h3-video@flash-int8 --prompt "A red boat drifts on a pond" --aspect-ratio 16:9 --duration 5
```

## Manage models

`remix-runner models list`, `activate`, `deactivate` and `remove`. If you already have the files:

```bash
remix-runner models import minimax-h3-image@int8 --from /path/to/models
```

They are linked to, never changed. With `--move` they move into the runner's own folder.

## Files and settings

| Place | What it holds |
|---|---|
| `~/.config/remix-runner/config.toml` | Settings, all optional |
| `~/.local/share/remix-runner/models` | Models, and which are active |
| `~/.local/share/remix-runner/models/loras` | Your LoRAs, one folder each |
| `~/.local/share/remix-runner/inputs` | Reference files kept for the next job. `remix-runner cache clear` empties it |
| `~/.local/share/remix-runner/logs` | Logs. They never contain prompts or secrets |
| macOS Keychain, elsewhere `~/.config/remix-runner/secret.json` | The client secret |
| macOS Keychain, elsewhere `~/.config/remix-runner/civitai.json` | The Civitai token. `CIVITAI_TOKEN` in the environment is used instead if set |

| Setting | Default | Meaning |
|---|---|---|
| `models_dir` | see above | Where models are kept |
| `download_source` | `"modelscope"` | Or `"huggingface"` |
| `stall_minutes` | `30` | Stop a job that reports nothing for this long |
| `cache_gb` | `2` | Space for reference files. `0` deletes them after each job |
| `small_images` | `false` | Also offer the quick 0.5K size in Remix Studio |

`REMIX_RUNNER_CONFIG` and `REMIX_RUNNER_DATA` move the first two folders.

## Development

```bash
uv run pytest -n 6
```

The tests use fake models and need no GPU. To also check the NVIDIA code against the real library:

```bash
uv run --with diffsynth==2.2.5 pytest tests/test_cuda.py
```

The design is in [docs/PLAN.md](docs/PLAN.md).

## License

[MIT](LICENSE)

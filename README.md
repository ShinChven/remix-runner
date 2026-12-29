# Remix Runner

Runs open image models on your own computer for [Remix Studio](https://github.com/shinchven/remix-studio).
You start a job in Remix Studio, your computer makes the image, and it lands in the project's album.
The computer only makes outgoing connections, so nothing needs to be opened to the internet.

| Model version | Runs on | Size | State |
|---|---|---|---|
| `minimax-h3-image@int8` | Mac with Apple Silicon | 49.3 GB | Tested on an M1 Max with 64 GB |
| `minimax-h3-image@bf16` | Mac with Apple Silicon | 92.9 GB | Experimental, not run yet |
| `minimax-h3-image@int8-cuda` | Linux with an NVIDIA GPU | 47.5 GB | Experimental, never run on a real GPU |

## Set up on a Mac

Needs [uv](https://docs.astral.sh/uv/). In this folder:

```bash
uv tool install --python 3.12 --editable '.[mlx]'
```

Download, check and test the model:

```bash
remix-runner models deploy minimax-h3-image@int8
```

In Remix Studio, open **Connected apps**, then **Runners**, choose **Add runner**, and copy the server address, client ID and
client secret when asked by:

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
- One credential is for one machine at a time. Add another runner for a second machine. All of your
  runners share your jobs.

## Set up on Google Colab

**The NVIDIA version has never run on a real GPU yet, on Colab or anywhere else.** Its code was checked
against DiffSynth-Studio 2.2.5 with stand-in weights only.

You need:

- **A GPU with 24 GB or more**, such as an L4 or A100, and a high-memory runtime (30 GB or more). A T4
  does not work. These need paid compute units. Without them, Colab also does not allow workers like this.
- **Remix Studio at a public `https://` address.** Colab cannot reach `localhost` on your computer.
- **About 60 GB of free disk** on the runtime.

### Once

1. On your computer, in this folder, pack the runner. Then upload `dist/remix_runner-0.1.0.tar.gz` to the
   top folder of your Google Drive.

   ```bash
   uv build --sdist
   ```

2. In Remix Studio, open **Connected apps**, then **Runners**, and add a runner for Colab. Do not reuse the
   one from your Mac: one credential is for one machine at a time.
3. In Colab, open **Secrets** (the key icon on the left). Add these three and switch on notebook access for
   each. They stay in your Google account and are not saved in the notebook.

   | Name | Value |
   |---|---|
   | `REMIX_RUNNER_SERVER` | The server address |
   | `REMIX_RUNNER_CLIENT_ID` | The client ID |
   | `REMIX_RUNNER_CLIENT_SECRET` | The client secret |

### Every time

Choose the GPU under **Runtime > Change runtime type**, paste this into one cell and run it:

```python
import os
from google.colab import drive, userdata

for name in ("REMIX_RUNNER_SERVER", "REMIX_RUNNER_CLIENT_ID", "REMIX_RUNNER_CLIENT_SECRET"):
    os.environ[name] = userdata.get(name)

drive.mount("/content/drive")

!pip install -q uv \
  && tar xzf /content/drive/MyDrive/remix_runner-0.1.0.tar.gz -C /content \
  && cd /content/remix_runner-0.1.0 \
  && uv sync --extra cuda --no-dev \
  && uv run --no-sync remix-runner models deploy minimax-h3-image@int8-cuda --source huggingface \
  && uv run --no-sync remix-runner start
```

The cell keeps running while the runner is online. If a step fails, the ones after it do not run. Stop the
cell to go offline.

A new Colab session starts empty, so it downloads the model (47.5 GB) again. When Colab ends a session, run
the cell again. An unfinished job goes back to the queue by itself.

## Set up on your own Linux machine with an NVIDIA GPU

This is the same untested version. It needs a GPU with 24 GB or more and compute capability 8.0 or newer,
30 GB of memory and about 60 GB of free disk. Deploying checks this before it downloads anything.

```bash
uv sync --extra cuda --no-dev
```

```bash
uv run --no-sync remix-runner models deploy minimax-h3-image@int8-cuda
```

There is no Keychain here, so set `REMIX_RUNNER_SERVER`, `REMIX_RUNNER_CLIENT_ID` and
`REMIX_RUNNER_CLIENT_SECRET` in the environment instead of using `register`. Then keep this running:

```bash
uv run --no-sync remix-runner start
```

## Try it without Remix Studio

```bash
remix-runner run-local --prompt "A red apple on a table" --aspect-ratio 3:2
```

To edit, add up to 16 images with `--image`. The prompt refers to them in order:

```bash
remix-runner run-local --image cup.png --prompt "Make the cup in <Picture 1> green"
```

`--quality` is `2K` (default), `4K`, or `0.5K` for a quick test. `--aspect-ratio` is 1:1, 4:3, 3:4,
3:2, 2:3, 16:9 or 9:16.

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
| `~/.local/share/remix-runner/inputs` | Reference files kept for the next job. `remix-runner cache clear` empties it |
| `~/.local/share/remix-runner/logs` | Logs. They never contain prompts or secrets |
| macOS Keychain | The client secret |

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

[MIT](LICENSE). The models have licenses of their own: see the
[MiniMax H3 Image license](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE).

# LTX-2.5 videos

**This is experimental.** Only `int4` has made videos so far, three small ones. The file lists and settings of the other
versions are checked against mlx-serve and DiffSynth-Studio, but expect problems, and treat their memory figures as
estimates.

[LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) makes clips of 1 to 20 seconds with sound, from a prompt
alone or with a start frame, an end frame or both. **It does not take reference images**: use MiniMax H3 for those.
Put spoken words in quotes in the prompt. It always works in 8 steps.

On a Mac, with ffmpeg installed as for [MiniMax H3](h3-video.md#on-a-mac):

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

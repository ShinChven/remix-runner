# MiniMax H3 videos

## On a Mac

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

mlx-serve also refuses a clip that does not fit in the memory that is free. [Memory for videos](video-memory.md)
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
with a Turbo LoRA that makes it fast. Your own [LoRAs](loras.md) go on top. **Neither has made a video yet.**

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

## On NVIDIA

**None of these versions has run on a real GPU yet.** The files and the code are checked against the model
library without one, so expect problems, and treat every memory figure here and in [Models](models.md) as an
estimate. They make clips of 1 to 15 seconds with sound on Linux (WSL2 is untested; Windows itself is not supported).

Install once:

```bash
uv sync --extra cuda --no-dev
```

Then deploy the version you want, with its name from the table below. For reference images:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@nf4-cuda
```

For a start frame, an end frame or both:

```bash
uv run --no-sync remix-runner models deploy minimax-h3-video@frames-nf4-cuda
```

The reference versions take up to 9 images. All of them also work from a prompt alone.

| Reference images | Start and end frames | Compute capability, at least | Recommended system RAM |
|---|---|---|---|
| `minimax-h3-video@nf4-cuda` | `minimax-h3-video@frames-nf4-cuda` | 7.5 | 36 GB |
| `minimax-h3-video@fp8-cuda` | `minimax-h3-video@frames-fp8-cuda` | 7.5 | 64 GB |
| `minimax-h3-video@int8-cuda` | `minimax-h3-video@frames-int8-cuda` | 8.0 | 64 GB |
| `minimax-h3-video@int8-full-cuda` | `minimax-h3-video@frames-int8-full-cuda` | 8.0 | 80 GB |
| `minimax-h3-video@bf16-cuda` | `minimax-h3-video@frames-bf16-cuda` | 7.5 | 96 GB |

[Models](models.md) lists the GPU memory, the least system RAM and the download size of each.

With less than the recommended RAM, the text encoder is read from disk for every job, which is slower.
`nf4` is the smallest and loses the most quality. `bf16` keeps the video model unpacked, with an INT8 text
encoder. `int8-full` is the unpruned model. Installing both kinds of one precision takes less than twice the
download, because they share files. Leave a few GB of disk free beside the download.

### Which to try first

This table names the reference image versions. For start and end frames, use the `frames-` version beside it above.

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

# Qwen-Image-2.1

**This is experimental.** Only `turbo-int8` has made images so far: a few at 1K, with a LoRA, without one, and one edit.
The files and the code of the others are checked against mlx-serve and DiffSynth-Studio, but expect problems, and treat
their memory figures as estimates.

[Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) makes images from a prompt, and edits or combines up to
10 reference images. It takes your own [LoRAs](loras.md). Turbo works in 8 steps, the standard model in 40, so start with
Turbo. On a Mac:

```bash
remix-runner models deploy qwen-image-2.1@turbo-int8
```

```bash
remix-runner models deploy qwen-image-2.1@int8
```

On Linux with an NVIDIA GPU of 12 GB or more, compute capability 7.5 (RTX 2000 series, T4 or newer):

```bash
uv sync --extra cuda --no-dev
```

```bash
uv run --no-sync remix-runner models deploy qwen-image-2.1@turbo-bf16-cuda
```

```bash
uv run --no-sync remix-runner models deploy qwen-image-2.1@bf16-cuda
```

The two NVIDIA versions share all but the image model, so the second one downloads only 14.2 GB more. With 40 GB of
system RAM or more, the text encoder stays in memory between its uses instead of being read from disk.

Then restart the runner and choose the model in an **image** project in Remix Studio, or try it without the server:

```bash
remix-runner run-local --model qwen-image-2.1@turbo-int8 --prompt "A neon sign that reads OPEN" --aspect-ratio 3:2
```

`--quality` is `1K` (default), `2K`, or `0.5K` for a quick test. `--aspect-ratio` is 1:1, 4:3, 3:4, 3:2, 2:3, 16:9 or
9:16. At 2K the longest side is 2048 pixels, the most mlx-serve makes. The prompt refers to reference images in order,
as `<Picture 1>`, `<Picture 2>` and so on. With the standard model, `--steps` sets another number of steps, up to 100.

Reference images need much more memory, above all at 2K. A Mac refuses a job that does not fit. On NVIDIA, the runner
saves memory by working through the references again in every step when they do not fit, which is slower.

On an M1 Max with 64 GB, a 1024x1024 image with `turbo-int8` took 2 min 14 s, about 3 min 30 s with a LoRA, and 4 min
8 s for an edit of one image. All used about 23 GB of memory.

Transparent backgrounds are not supported yet: every image is saved without transparency.

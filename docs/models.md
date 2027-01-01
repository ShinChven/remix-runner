# Models

Every version the runner can install, and what each one needs.

| Model version | Runs on | GPU memory | System RAM, at least | Download | State |
|---|---|---|---|---|---|
| `minimax-h3-image@int8` | Mac with Apple Silicon | Shared | 16 GB | 49.3 GB | Tested on an M1 Max with 64 GB |
| `minimax-h3-image@bf16` | Mac with Apple Silicon | Shared | 32 GB | 92.9 GB | Experimental, not run yet |
| `qwen-image-2.1@turbo-int8` | Mac with Apple Silicon | Shared | 32 GB | 17.9 GB | Experimental, a few 1K images made on an M1 Max with 64 GB, [takes LoRAs](loras.md), see [Qwen-Image-2.1](qwen-image.md) |
| `qwen-image-2.1@int8` | Mac with Apple Silicon | Shared | 32 GB | 18.5 GB | Experimental, not run yet, [takes LoRAs](loras.md), see [Qwen-Image-2.1](qwen-image.md) |
| `seedvr2-3b@fp16` | Mac with Apple Silicon | Shared | 32 GB | 7.3 GB | Experimental, enlarges images, a few made on an M1 Max with 64 GB, see [SeedVR2](seedvr2.md) |
| `minimax-h3-video@flash-int8` | Mac with Apple Silicon | Shared | 48 GB | 37.4 GB | Experimental, see [H3 on a Mac](h3-video.md#on-a-mac) |
| `minimax-h3-video@flash-frames-int8` | Mac with Apple Silicon | Shared | 48 GB | 36.4 GB | Experimental, start and end frame, see [Start and end frames](h3-video.md#start-and-end-frames) |
| `minimax-h3-video@int4` | Mac with Apple Silicon | Shared | 64 GB | 45.0 GB | Experimental, never run, reference images, [takes LoRAs](loras.md) |
| `minimax-h3-video@frames-int4` | Mac with Apple Silicon | Shared | 64 GB | 41.2 GB | Experimental, never run, start and end frame, [takes LoRAs](loras.md) |
| `ltx-2.5-video@int8` | Mac with Apple Silicon | Shared | 64 GB | 42.4 GB | Experimental, not run yet, see [LTX-2.5 videos](ltx-video.md) |
| `ltx-2.5-video@int4` | Mac with Apple Silicon | Shared | 48 GB | 26.3 GB | Experimental, small clips made on an M1 Max with 64 GB, see [LTX-2.5 videos](ltx-video.md) |
| `minimax-h3-image@int8-cuda` | Linux with an NVIDIA GPU | 24 GB | 30 GB | 47.5 GB | Experimental, only a small image made on Colab so far |
| `qwen-image-2.1@turbo-bf16-cuda` | Linux with an NVIDIA GPU | 12 GB or more | 24 GB | 33.1 GB | Experimental, never run, [takes LoRAs](loras.md), see [Qwen-Image-2.1](qwen-image.md) |
| `qwen-image-2.1@bf16-cuda` | Linux with an NVIDIA GPU | 12 GB or more | 24 GB | 33.1 GB | Experimental, never run, [takes LoRAs](loras.md), see [Qwen-Image-2.1](qwen-image.md) |
| `minimax-h3-video@nf4-cuda` | Linux with an NVIDIA GPU | 8 GB or more | 24 GB | 30.5 GB | Experimental, never run, see [H3 on NVIDIA](h3-video.md#on-nvidia) |
| `minimax-h3-video@frames-nf4-cuda` | Linux with an NVIDIA GPU | 8 GB or more | 24 GB | 30.5 GB | Experimental, never run, see [H3 on NVIDIA](h3-video.md#on-nvidia) |
| `minimax-h3-video@fp8-cuda` | Linux with an NVIDIA GPU | 12 GB or more | 40 GB | 61.9 GB | Experimental, never run, see [H3 on NVIDIA](h3-video.md#on-nvidia) |
| `minimax-h3-video@frames-fp8-cuda` | Linux with an NVIDIA GPU | 12 GB or more | 40 GB | 61.9 GB | Experimental, never run, see [H3 on NVIDIA](h3-video.md#on-nvidia) |
| `minimax-h3-video@int8-cuda` | Linux with an NVIDIA GPU | 12 GB or more | 40 GB | 61.9 GB | Experimental, never run, see [H3 on NVIDIA](h3-video.md#on-nvidia) |
| `minimax-h3-video@frames-int8-cuda` | Linux with an NVIDIA GPU | 12 GB or more | 40 GB | 61.9 GB | Experimental, never run, see [H3 on NVIDIA](h3-video.md#on-nvidia) |
| `minimax-h3-video@int8-full-cuda` | Linux with an NVIDIA GPU | 16 GB or more | 48 GB | 75.0 GB | Experimental, never run, see [H3 on NVIDIA](h3-video.md#on-nvidia) |
| `minimax-h3-video@frames-int8-full-cuda` | Linux with an NVIDIA GPU | 16 GB or more | 48 GB | 75.0 GB | Experimental, never run, see [H3 on NVIDIA](h3-video.md#on-nvidia) |
| `minimax-h3-video@bf16-cuda` | Linux with an NVIDIA GPU | 24 GB or more | 56 GB | 81.2 GB | Experimental, never run, see [H3 on NVIDIA](h3-video.md#on-nvidia) |
| `minimax-h3-video@frames-bf16-cuda` | Linux with an NVIDIA GPU | 24 GB or more | 56 GB | 81.2 GB | Experimental, never run, see [H3 on NVIDIA](h3-video.md#on-nvidia) |
| `ltx-2.5-video@int8-cuda` | Linux with an NVIDIA GPU | 16 GB or more | 30 GB | 46.1 GB | Experimental, never run, see [LTX-2.5 videos](ltx-video.md) |

## Manage models

`remix-runner models list`, `activate`, `deactivate` and `remove`. If you already have the files:

```bash
remix-runner models import minimax-h3-image@int8 --from /path/to/models
```

They are linked to, never changed. With `--move` they move into the runner's own folder.

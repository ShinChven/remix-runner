# Try it without Remix Studio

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

To enlarge an image, use an upscaler. It takes one `--image`, no prompt and no aspect ratio, and `--quality` is the
scale: `4x`, `2x` or `4K`. See [SeedVR2](seedvr2.md):

```bash
remix-runner run-local --model seedvr2-3b@fp16 --image photo.png --quality 4x
```

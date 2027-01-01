# Enlarge images with SeedVR2

**This is experimental.** It has enlarged wallpapers, a text chart and a heavily compressed picture of a game character
on an M1 Max with 64 GB. Photos of people and AI-made images are untested. Marks left by strong compression can come
out sharper too.

[SeedVR2](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) makes an image 2 or 4 times larger, or up to 4K, and adds fine detail.
The detail is made up to look right, so do not use it where every pixel has to be true to the original. Very small
text can come out changed. It takes one image and no prompt.

It needs a Mac with Apple Silicon and 32 GB of memory or more, a 7.3 GB download, and about 1 GB for more libraries.
In the runner's folder:

```bash
uv tool install --python 3.12 --editable '.[mlx,upscale]'
```

```bash
remix-runner models deploy seedvr2-3b@fp16
```

## Use it

In Remix Studio, restart the runner first. Then choose **SeedVR2 3B upscaler** in an **image** project, add one image
and pick the scale. This needs a Remix Studio that knows upscalers: an older one shows it like any other model, asks for
a prompt and lists no aspect ratio.

Or try it without the server:

```bash
remix-runner run-local --model seedvr2-3b@fp16 --image photo.png --quality 4K
```

- `4K` fills 16.8 megapixels in the shape of the source: 4096x4096 for a square, 5462x3072 for 16:9. The model runs
  twice, 4x and then 2x, which comes out sharper than one large step. If the source needs at most 2 times, it runs
  once. The source needs at least 0.07 megapixels, such as 256x256, and at most 13.9.
- `4x` is the default. `2x` softens the image a little first, because the model sharpens too much at that scale.
- With `4x` and `2x` the result has exactly 4 or 2 times the width and height, and can have at most 16.8 megapixels, such as 4096x4096.
  So the source can have up to 1.05 megapixels for 4x and 4.19 for 2x. Each side needs at least 64 pixels.
- Transparency and the color profile are kept. 16-bit grayscale images are refused.

## Time and memory

On an M1 Max with 64 GB, one image each, with loading the model:

| Source | Scale | Result | Time | Peak memory |
|---|---|---|---|---|
| 512x512 | 4x | 2048x2048 | 33 s | 19.1 GB |
| 1024x1024 | 2x | 2048x2048 | 42 s | 19.1 GB |
| 960x528 | 4x | 3840x2112 | 60 s | 25.8 GB |
| 1024x1024 | 4x | 4096x4096 | 2 min 28 s | 26.5 GB |
| 554x554 | 4K | 4096x4096 | 3 min 42 s | not measured |
| 960x528 | 4K | 5524x3038 | 6 min 42 s, with other work running | not measured |

A Mac with 32 GB has not been tried. Close other large apps there first.

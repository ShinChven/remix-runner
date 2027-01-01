# Remix Runner

Runs open image and video models on your own computer for [Remix Studio](https://github.com/shinchven/remix-studio).
You start a job in Remix Studio, your computer makes the image or video, and it lands in the project's album.
The computer only makes outgoing connections, so nothing needs to be opened to the internet.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/runner-dark.svg">
  <img alt="How Remix Runner works. Jobs wait in the Remix Studio queue. Each runner asks for work, makes the image or video on your machine and uploads the result to the album. Runners with the same model share a batch." src="assets/runner-light.svg" width="100%">
</picture>

| Model | Makes | Runs on |
|---|---|---|
| MiniMax H3 Image | Images, from a prompt or by editing up to 16 images | Mac, NVIDIA |
| [Qwen-Image-2.1](docs/qwen-image.md) | Images, from a prompt or by editing up to 10 images | Mac, NVIDIA |
| [SeedVR2](docs/seedvr2.md) | An image 2 or 4 times larger, or up to 4K, with added detail | Mac |
| [MiniMax H3](docs/h3-video.md) | Videos with sound, from reference images or a start and end frame | Mac, NVIDIA |
| [LTX-2.5](docs/ltx-video.md) | Videos with sound, from a prompt or a start and end frame | Mac, NVIDIA |

Mac means Apple Silicon, and NVIDIA means Linux with an NVIDIA GPU. Most versions are experimental.
[Models](docs/models.md) lists them all, with the memory and disk space each one needs and how far it is tested.

## Quick start on a Mac

For another machine, see [Linux with an NVIDIA GPU](docs/setup-linux.md) or [Google Colab](docs/setup-colab.md).

This needs [uv](https://docs.astral.sh/uv/), 16 GB of memory and a 49.3 GB download. In this folder:

```bash
uv tool install --python 3.12 --editable '.[mlx]'
```

Download and check the image model:

```bash
remix-runner models deploy minimax-h3-image@int8
```

Connect it to Remix Studio. This asks for the address and shows a link to authorize it:

```bash
remix-runner register
```

Go online:

```bash
remix-runner start
```

In a project, choose the provider **Remix Runner** and its model, then generate as usual.
[Set up on a Mac](docs/setup-mac.md) covers starting at login, faster downloads and renewing access.

## Documentation

**Set up**

- [Mac](docs/setup-mac.md)
- [Linux with an NVIDIA GPU](docs/setup-linux.md)
- [Google Colab](docs/setup-colab.md)

**Use**

- [Models](docs/models.md): every version, what it needs, and how to manage them
- [Qwen-Image-2.1 images](docs/qwen-image.md)
- [Enlarge images with SeedVR2](docs/seedvr2.md)
- [MiniMax H3 videos](docs/h3-video.md), and the [memory they need on a Mac](docs/video-memory.md)
- [LTX-2.5 videos](docs/ltx-video.md)
- [LoRAs](docs/loras.md): add a style, a character or an object to a model
- [Try it without Remix Studio](docs/run-local.md)
- [Files and settings](docs/configuration.md)

To work on the runner itself, see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)

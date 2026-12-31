# Set up on Linux with an NVIDIA GPU

**This is experimental.** These steps install `minimax-h3-image@int8-cuda`, the version used on
[Google Colab](setup-colab.md). For videos, see [MiniMax H3](h3-video.md#on-nvidia) and [LTX-2.5](ltx-video.md).

It needs a GPU with 24 GB or more and compute capability 8.0 or newer, 30 GB of memory and about 60 GB of free disk.
Deploying checks this before it downloads anything. In the runner's folder:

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

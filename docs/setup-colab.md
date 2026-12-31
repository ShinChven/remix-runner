# Set up on Google Colab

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

## Without a link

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

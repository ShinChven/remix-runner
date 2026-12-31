# Set up on a Mac

Needs [uv](https://docs.astral.sh/uv/). In the runner's folder:

```bash
uv tool install --python 3.12 --editable '.[mlx]'
```

Download and check the model:

```bash
remix-runner models deploy minimax-h3-image@int8
```

The download uses one connection per file. To try 16, install [aria2](https://aria2.github.io/) and add
`--downloader aria2c`. Whether that is faster depends on your network. Keep the same choice when you continue
an unfinished download: the built-in one cannot continue a file that aria2c started.

Connect it to Remix Studio. This asks for the address and shows a link: open it, choose how long the runner
gets access (30 days unless you change it), and choose **Authorize**.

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
- When its access ends, `remix-runner start` shows a new link. For the service, run `remix-runner register`;
  the service goes online again within two minutes. Renewing sends a running job back to the queue.
- A client ID and secret from **Add runner** in Remix Studio do not expire. Use them with
  `remix-runner register --client-id <id>`, which asks for the secret.
- One credential is for one machine at a time. Add another runner for a second machine. All of your
  runners share your jobs.

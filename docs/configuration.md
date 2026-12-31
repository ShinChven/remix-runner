# Files and settings

| Place | What it holds |
|---|---|
| `~/.config/remix-runner/config.toml` | Settings, all optional |
| `~/.local/share/remix-runner/models` | Models, and which are active |
| `~/.local/share/remix-runner/models/loras` | Your LoRAs, one folder each |
| `~/.local/share/remix-runner/inputs` | Reference files kept for the next job. `remix-runner cache clear` empties it |
| `~/.local/share/remix-runner/logs` | Logs. They never contain prompts or secrets |
| macOS Keychain, elsewhere `~/.config/remix-runner/secret.json` | The client secret |
| macOS Keychain, elsewhere `~/.config/remix-runner/civitai.json` | The Civitai token. `CIVITAI_TOKEN` in the environment is used instead if set |

| Setting | Default | Meaning |
|---|---|---|
| `models_dir` | see above | Where models are kept |
| `download_source` | `"modelscope"` | Or `"huggingface"` |
| `stall_minutes` | `30` | Stop a job that reports nothing for this long |
| `cache_gb` | `2` | Space for reference files. `0` deletes them after each job |
| `small_images` | `false` | Also offer the quick 0.5K size in Remix Studio |

`REMIX_RUNNER_CONFIG` and `REMIX_RUNNER_DATA` move the first two folders.

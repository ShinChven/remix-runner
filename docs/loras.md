# LoRAs

**This is new and experimental.** So far only `ltx-2.5-video@int4` and `qwen-image-2.1@turbo-int8` have been used with a
LoRA. A LoRA is a small file that adds a style, a character or an object to a model.

| Main model | For `--for` | Works with |
|---|---|---|
| MiniMax H3 with reference images | `minimax-h3-ref2va` | `minimax-h3-video@int4`, and the NVIDIA versions without `frames-` |
| MiniMax H3 with a start and end frame | `minimax-h3-fl2va` | `minimax-h3-video@frames-int4`, and the NVIDIA versions with `frames-` |
| LTX-2.5 | `ltx-2.5` | `ltx-2.5-video@int8` and `int4` on a Mac |
| Qwen-Image-2.1 | `qwen-image-2.1` | Every `qwen-image-2.1` version, Turbo included |

The Flash versions, LTX-2.5 on NVIDIA and H3 Image take no LoRAs.

## Get one from Civitai

Make a token in your [Civitai](https://civitai.com) account settings under **API keys**, and save it once. Searching
works without one.

```bash
remix-runner civitai login
```

Find a LoRA, or copy the link of its page:

```bash
remix-runner loras search "3d animation" --for ltx-2.5
```

```bash
remix-runner loras add "https://civitai.com/models/2895989?modelVersionId=3273961" --for ltx-2.5
```

Without `--for`, it asks which main model the LoRA is for. The page may hold versions for several models, so if the link
names no version, it lists them and asks. Before downloading, it shows the size and asks. The file is checked against
Civitai's SHA-256, and its layers against the main model: a LoRA for another model is refused.

A `.safetensors` file you already have works too:

```bash
remix-runner loras add my-style.safetensors --for minimax-h3-ref2va --name "My Style" --trigger "neon style"
```

This sends the file's SHA-256 to Civitai, never the file, to look up its name and trigger words. `--no-lookup` skips that.

The check cannot tell a LoRA for reference images from one for start and end frames, because both models have the same
layers. If you want to try one with both, repeat `--for`.

## Use it

A running runner reports the LoRA by itself. In Remix Studio, choose a model that takes LoRAs, then **LoRA** in the
menu that adds images and libraries. Set its strength there, and put its trigger words in the prompt. If details
break, such as writing or hands, lower the strength. A job can use up to 4 LoRAs. Without Remix Studio:

```bash
remix-runner run-local --model ltx-2.5-video@int4 --lora my-style --lora-strength 0.8 --prompt "neon style, a boat on a pond"
```

`remix-runner loras list` shows your LoRAs, `loras remove` deletes one, and `loras check <file>` says which main models a
file fits without adding it. `loras add --help` lists the other options. The Turbo LoRAs that make a model fast are part
of the model's own files and are not in this list.

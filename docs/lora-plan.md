# LoRA support: plan

Status: proposal, 2026-12-31. Nothing here is built yet.

A LoRA is a small file that adds a style, a subject or a skill to a model. This plan says how the runner stores
LoRAs, how it decides which models each one fits, and how Remix Studio offers them.

## Summary

- **One folder per LoRA.** There are no copies per model version.
- **Matched by base, not by precision.** A base is one set of trained weights, such as H3 for reference images.
- **Checked twice.** The runner checks that the layers fit. You check that the result looks right.
- **Offered as a model.** A LoRA on a version appears in Remix Studio as a model of its own, so phase 1 needs no
  change there.
- **Not on the Mac's H3 Flash models.** They cannot take LoRAs. The Mac needs a standard H3 version for this.

## 1. Scope

**In phase 1**

- LoRA files that you add on the runner's machine
- One LoRA at a time, at a strength you set when you offer it
- MiniMax H3 Video on NVIDIA

**Later**

- H3 Video on Mac, LTX-2.5 and H3 Image, each after its checks in section 8
- Several LoRAs at once, and a LoRA and strength chosen per job in Remix Studio

**Not planned**

- Training LoRAs
- LoRAs that the server sends, or tells the runner to download

## 2. Bases

Each version in `versions.json` gets a `lora_base`: the weights a LoRA must be made for. No value means the version
takes no LoRAs.

| Base | Versions |
|---|---|
| `minimax-h3-ref2va` | `nf4-cuda`, `fp8-cuda`, `int8-cuda`, `int8-full-cuda`, `bf16-cuda` |
| `minimax-h3-fl2va` | The same five with `frames-` in front |
| `ltx-2.5` | `int8-cuda`. The Mac's `int8` and `int4` once checked |
| `minimax-h3-image` | `int8-cuda` once checked |
| None | `flash-int8`, `flash-frames-int8`, and H3 Image on Mac |

Why it is split this way:

- **Precision does not split a base.** It changes how the numbers are stored, not which layers exist. The author of
  [one H3 LoRA](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) says one file covers the full and the pruned
  models in several precisions. `nf4` is not in that list, so it needs its own test.
- **Reference images and start/end frames do split it.** They are separately trained weights, and
  [LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) publishes a Turbo LoRA for each. A LoRA might work
  on both, but we found no test of that.
- **Flash is left out.** Blocks were removed from it. Its
  [model card](https://huggingface.co/hancheng-ai/HyperFlow-H3-Flash-REF2VA-MLX-Serve-8bit) says a LoRA for the base
  model "would land on the wrong blocks", and that mlx-serve refuses one.
- **LTX-2 is not LTX-2.5.** LoRAs for one are not for the other.

A LoRA may list more than one base, if you say it works on both.

## 3. Storage

```
models/                        the models_dir setting
├── state.json, blobs/, views/ as today
└── loras/
    └── my-style/
        ├── lora.safetensors   a copy of your file, never changed
        └── info.json
```

```json
{
  "name": "My Style",
  "sha256": "3fa9c1...",
  "bytes": 744000000,
  "source": "https://example.com/where-it-came-from",
  "trigger": "sks neon style",
  "bases": ["minimax-h3-ref2va"],
  "offers": [{ "version": "minimax-h3-video@int8-cuda", "strength": 0.8 }]
}
```

- **LoRAs stay out of `state.json` and `blobs/`.** `Store.edit` writes back only `deployments`, so anything else in
  that file would be lost. `Store.delete_unused` knows only the files of deployments.
- **The folder name** is made from the LoRA's name: small letters, digits and hyphens, 40 characters at most.
- **`source` and `trigger` are optional.** `source` helps you find the license again.
- The file is checked against its size and time before each use, as model files are.
- A job holds a shared lock on its LoRA, so the LoRA cannot be removed while in use.

## 4. Matching

Adding a LoRA reads only the header of the `.safetensors` file: the names and shapes of its layers. This needs no GPU
and no PyTorch.

1. **Read the names.** LoRA tools use different ones, such as `lora_A`/`lora_B` and `lora_down`/`lora_up`, and
   different prefixes. Turn them into the model's own layer names.
   Some LoRAs have separate `to_q`, `to_k` and `to_v` layers where H3 has one `qkv_proj`, so these must be joined.
2. **Compare with the base.** The runner carries a list of each base's layers and their sizes, made once from the
   unpacked `bf16` weights. H3 needs two lists, full and pruned. Our own `bf16-cuda` is a pruned model, so the full
   list comes from `minimax_h3_ref2va_bf16.safetensors`, whose header can be read without downloading the rest.
3. **Decide:**

| Found | Result |
|---|---|
| Every layer fits | Added |
| Only timing layers (AdaLN) do not fit, on a pruned version | Offered there with a warning that part of it is unused |
| Some other layers do not fit | Refused, with the count and a few names. `--allow-partial` overrides it |
| Nothing fits, or it is not a LoRA | Refused |

The runner must do this itself. DiffSynth-Studio skips layers it does not recognise and only prints a count, so a
wrong LoRA would look like one that does nothing.

The headers of the published H3 files, read on 2026-12-31, show:

| Compared | Difference |
|---|---|
| Reference and start/end frames | None: the same layers and sizes |
| `bf16` and `int8`, both full or both pruned | None, apart from extra entries that describe the packing |
| Full and pruned | 51 AdaLN layers have another size, and the time embedder is replaced by a table |

`fp8` and `nf4` were not compared.

**What this cannot tell:** a LoRA made for reference images also passes the check for start/end frames, because the
layers are the same. So you must name the base with `--for`, and the runner
shows a hint if the file's own notes disagree.

**Strength in the file:** a LoRA is meant to be multiplied by `alpha / rank`. Some tools store `alpha` as a layer,
others only in the file's notes. DiffSynth-Studio 2.2.5 reads the first kind and ignores the second. The runner must
read both and pass on the right scale.

**This affected the Turbo LoRAs we use.** They keep `alpha` only in the notes, and `cuda_stage.py` passed no scale, so
they ran at 1. It now reads the scale from the file (`lora_strength`). Before the fix:

| Turbo LoRA | `alpha` | Rank | Right scale | Was too strong by |
|---|---|---|---|---|
| Reference images, 8 steps (default) | 8 | 128 | 0.0625 | 16 times |
| Reference images, 4 steps | 8 | 128 | 0.0625 | 16 times |
| Start/end frames, 8 steps (default) | 8 | 128 | 0.0625 | 16 times |
| Start/end frames, 4 steps | 128 | 128 | 1 | Correct |

[Another conversion](https://huggingface.co/Halpak/MiniMax-H3-Turbo-Lora-ComfyUI) of these LoRAs lists the same scale
of 0.0625 for the 8-step start/end frame file. DiffSynth-Studio's own examples use only the last file in the table,
where the problem does not show. This comes from reading the files and the code. It has not been seen on a GPU.

## 5. Commands

```
remix-runner loras add my-style.safetensors --for minimax-h3-ref2va --name "My Style"
remix-runner run-local --model minimax-h3-video@int8-cuda --lora my-style --lora-strength 0.8 --seed 7 --prompt "..."
remix-runner loras offer my-style --on minimax-h3-video@int8-cuda --strength 0.8
remix-runner loras list
remix-runner loras withdraw my-style --on minimax-h3-video@int8-cuda
remix-runner loras remove my-style
```

- `add` stores and checks the LoRA. It does **not** show it in Remix Studio.
- `run-local --lora` is for trying it. Run it with and without the LoRA on the same seed, and compare.
- `offer` shows it in Remix Studio. Doing this is how you say that it looks right on that version.
- A running runner notices the change by itself, as it does for models. It needs no restart.

## 6. How Remix Studio sees it

Each offer is reported as one more model:

| Field | Example |
|---|---|
| `id` | `minimax-h3-video` |
| `version` | `int8-cuda--my-style-3fa9c1` |
| `name` | `MiniMax H3 Video, INT8 (NVIDIA) + My Style` |
| `revision` | The version's own revision, plus the LoRA's fingerprint and strength |
| Everything else | The same as the version without the LoRA |

- **The six characters at the end** come from the LoRA file, its strength and its trigger. Remix Studio treats equal
  keys on two runners as the same model. Without them, two different LoRAs called "My Style" would be mixed up.
- **Changing the strength therefore makes a new model.** Projects that use the old one must choose again. Jobs that
  are waiting for it wait until the timeout, then fail, as for any model that is gone.
- **50 models at most.** The server refuses a session with more, which would take the whole runner offline. `offer`
  must refuse to go past the limit, and the worker must leave out extra offers instead of failing.
- **Trigger words:** Remix Studio has nowhere to show them yet. If a trigger is set and the prompt does not contain
  it, the runner puts it in front, and says so in the job's log without repeating the prompt.

## 7. What changes in the runner

| Part | Change |
|---|---|
| `loras.py` (new) | Storage, header reading, matching, offers |
| `models/base.py` | `lora_base` on `Version`; `loras` on `GenerateRequest`, each with a path and a scale |
| `worker.py` | Report offers in `_ready_models`; turn an offer's key back into a version and a LoRA in `_find` |
| `minimax_h3_video/cuda.py`, `cuda_stage.py` | Load the LoRA after the Turbo one; count its size in the memory plan |
| `cli.py` | The `loras` commands, `run-local --lora`, and LoRAs in `doctor` |

- **Backends must get the plain version, never the offer's key.** They read meaning from version names, such as
  `frames-` at the start.
- **The LoRA goes on top of Turbo.** On NVIDIA, loading a second one adds to the first. Both run beside the packed
  weights, which the H3 LoRA's author also found sharper than merging.

## 8. Phases

**Before phase 1: confirm the Turbo LoRA fix on a GPU** (section 4). A custom LoRA cannot be judged on top of a wrong
Turbo strength.

**Phase 1: H3 Video on NVIDIA.** Everything above. It is the clearest case, because the Turbo LoRA already goes
through the same code. It cannot be called done until it has run on a real NVIDIA GPU.

**Phase 2: H3 Video on Mac.** Needs a standard H3 version next to Flash. Flash stays the default because it is
faster. Check first:

- Which standard download to use, its size, and its license
- Whether it fits in 64 GB. The Flash card lists 38.7 GiB for a standard 4-bit model with Turbo, for one clip
- Whether mlx-serve takes your LoRA and its Turbo LoRA in one job. Without Turbo, a clip needs many more steps

**Phase 3: LTX-2.5 and H3 Image.** Check first:

- LTX on NVIDIA: 1080p and 1440p are made in two stages. Whether the LoRA should apply in both
- LTX on Mac: whether mlx-serve accepts LoRAs for it at all
- H3 Image on NVIDIA: whether the general loader understands H3 Image LoRAs
- H3 Image on Mac: the library has only an internal setting, without a strength. It is best to wait for a proper one

**Phase 4: choosing per job.** Remix Studio gets a LoRA picker with strength and trigger words. The manifest lists the
LoRAs that a version can use, and the task names the ones to use. Older runners refuse task fields they do not
know, so the server must send these only to runners that listed LoRAs. This replaces the extra models of section 6.

## 9. Tests

Without a GPU:

- Each naming style is read correctly, with both kinds of `alpha`
- Each Turbo LoRA gets the scale in section 4
- An LTX LoRA is refused for H3, and a damaged or renamed file is refused
- A pruned version warns about timing layers, and the full version does not
- A Flash version refuses every LoRA, with the reason
- An offer's key fits the 100 characters allowed, and leads back to the right version and LoRA
- Two LoRAs with the same name get different keys
- Going past 50 models does not take the runner offline
- A LoRA in use cannot be removed

With a GPU, for each base and precision:

- Strength 0 gives the same clip as no LoRA, as closely as two runs without a LoRA match each other
- Strength 1 shows the style, with sound and motion still intact
- Peak memory with and without the LoRA

## 10. Safety

- Only `.safetensors` files are accepted. Older formats such as `.ckpt` and `.pt` can run code when opened.
- The header's size and offsets are checked before anything is read from them.
- LoRA files and their paths never leave the machine. Remix Studio gets only the name inside the model's name.
- The server cannot add a LoRA or name a file. It can only choose what the runner offered.

## 11. Decisions

**Assumed unless you change them**

- A LoRA is hidden until you offer it.
- Strength is fixed per offer until phase 4.
- The runner adds the trigger word when it is missing.
- NVIDIA comes first, because the Mac needs another model before any LoRA can work.

**Open**

- Whether to start with NVIDIA or with the Mac. NVIDIA is less work, but needs a GPU for the real test. The Mac can
  be tested here, but needs a large download first.

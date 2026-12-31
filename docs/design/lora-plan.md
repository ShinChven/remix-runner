# LoRA support: plan

Status: approved and built on 2026-12-31, phases 1 to 3 of section 8. The automatic tests
pass. `ltx-2.5-video@int4` made 1-second clips on an M1 Max with 64 GB: an empty LoRA changed nothing, and one LoRA with
its strength stored in two ways gave the same clip. A style LoRA downloaded from Civitai clearly changed the style of a
2-second clip, with a peak of 34.0 GB of memory against 33.3 GB without it. H3 and NVIDIA have not been tried. Where
building changed the plan, the text below says what was built.

A LoRA is a small file that adds a style, a subject or a skill to a model. This plan says how the runner stores
LoRAs, how it decides which models each one fits, and how you add them to a workflow in Remix Studio.

The Remix Studio facts come from reading its `origin/main` and `feat/runner-end-frame` on 2026-12-31.

## Summary

- **One folder per LoRA.** There are no copies per model version.
- **Matched by base, not by precision.** A base is one set of trained weights, such as H3 for reference images.
- **Checked for fit.** The runner checks that the layers match. Whether it looks right is for you to judge.
- **Added in the workflow.** With a model that supports LoRAs, the menu that adds images and libraries also has
  **LoRA**. You choose one there and set its strength.
- **New code in Remix Studio.** It does not use the LoRA code of Civitai projects.
- **Downloaded from Civitai by the runner itself.** You paste a link. It does not use ComfyDL.
- **The Mac comes first**, with standard H3 models beside Flash. Flash cannot take LoRAs.

## 1. Scope

**In the first version**

- Downloading LoRAs from Civitai, or adding a file you already have
- A LoRA step in Remix Studio's workflow, with a strength
- Up to 4 LoRAs in one job
- On Mac: standard MiniMax H3 Video, and LTX-2.5
- On NVIDIA: MiniMax H3 Video

**Later**

- LTX-2.5 and H3 Image on NVIDIA, each after its checks in section 8
- Whole models from Civitai, not only LoRAs (section 5)
- Starting a download from Remix Studio

**Not planned**

- Training LoRAs

## 2. Bases

Each version in `versions.json` gets a `lora_base`: the weights a LoRA must be made for. No value means the version
takes no LoRAs.

| Base | Versions |
|---|---|
| `minimax-h3-ref2va` | On Mac the new `int4`. On NVIDIA `nf4-cuda`, `fp8-cuda`, `int8-cuda`, `int8-full-cuda`, `bf16-cuda` |
| `minimax-h3-fl2va` | On Mac the new `frames-int4`. On NVIDIA the same five with `frames-` in front |
| `ltx-2.5` | `int8` and `int4` on Mac. `int8-cuda` once checked |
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

### New versions for Mac

| Version | Takes | Source | Whole model | New download beside Flash |
|---|---|---|---|---|
| `minimax-h3-video@frames-int4` | Start and end frame | [ddalcu](https://huggingface.co/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit) | 41.1 GB | 19.5 GB |
| `minimax-h3-video@int4` | Reference images | [gabrielrocco](https://huggingface.co/gabrielrocco/MiniMax-H3-Ref2VA-MLX-Serve-4bit) | 45.0 GB | 22.6 GB |

- **The download is about half**, because the text encoder and both decoders are the same files as in Flash. The runner
  stores equal files once.
- **They run on mlx-serve 26.12.6**, which the runner already uses.
- **8-bit versions exist too**, at about 70 GB each. They are left out until someone has more than 64 GB of memory.
- **Speed needs a Turbo LoRA.** `frames-int4` comes with one, and its page says it works beside style LoRAs. `int4` has
  none, so it uses LightX2V's reference LoRAs, for 8 steps (default) or 4. LightX2V made them for a video shift of 6, but
  mlx-serve always uses 12. Whether that looks right must be judged on a real clip.
- **`int4` needs at least one reference image**, because mlx-serve refuses this model without one.
- **Flash stays**, for faster videos without a LoRA.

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
  "source": "https://civitai.com/models/2895989?modelVersionId=3273961",
  "air": "urn:air:ltxv25:lora:civitai:2895989@3273961",
  "trigger": "sks neon style",
  "strength": 0.8,
  "bases": ["ltx-2.5"]
}
```

- **LoRAs stay out of `state.json` and `blobs/`.** `Store.edit` writes back only `deployments`, so anything else in
  that file would be lost. `Store.delete_unused` knows only the files of deployments.
- **The folder name** is made from the LoRA's name: small letters, digits and hyphens, 40 characters at most.
- **`source`, `air` and `trigger` are optional.** `source` is the page it came from.
- **`strength`** is what Remix Studio starts with. You can change it in each project.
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
| Only timing layers (AdaLN) do not fit, on a pruned version | Available there, with a warning that part of it is unused |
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
layers are the same. So you choose it, with `--for` or when the
runner asks (section 5).

**Strength in the file:** a LoRA is meant to be multiplied by `alpha / rank`. Some tools store `alpha` as a layer,
others only in the file's notes. DiffSynth-Studio 2.2.5 reads the first kind and ignores the second. The runner must
read both and pass on the right scale.

**Each job uses a converted copy.** The engines each understand only some names and notes, and skip the rest without a
word. So before a job, the runner writes a copy of the LoRA (`lora_files.write_copy`) with the model's own layer names,
q, k and v joined, and `alpha` stored for each layer. Both engines read that form, and get only the strength you chose
beside it. Your own file is never changed. The numbers are moved, not calculated with.

**The order of q, k and v.** The H3 files we use on NVIDIA hold all of q, then all of k, then all of v. DiffSynth-Studio
2.2.5 joins separate `to_q`, `to_k` and `to_v` layers in the alternating order of MiniMax's own files instead. By our
reading, the attention layers of the Turbo LoRAs therefore landed in the wrong rows on every NVIDIA version, without an
error. The Turbo LoRA now goes through the same converted copy, which avoids this. Found by reading the code. It has not
been seen on a GPU.

**The missing strength affected the Turbo LoRAs we use.** They keep `alpha` only in the notes, and `cuda_stage.py` passed no scale, so
they ran at 1. The converted copy now carries the scale from the file. Before the fix:

| Turbo LoRA | `alpha` | Rank | Right scale | Was too strong by |
|---|---|---|---|---|
| Reference images, 8 steps (default) | 8 | 128 | 0.0625 | 16 times |
| Reference images, 4 steps | 8 | 128 | 0.0625 | 16 times |
| Start/end frames, 8 steps (default) | 8 | 128 | 0.0625 | 16 times |
| Start/end frames, 4 steps | 128 | 128 | 1 | Correct |

[Another conversion](https://huggingface.co/Halpak/MiniMax-H3-Turbo-Lora-ComfyUI) of these LoRAs lists the same scale
of 0.0625 for the 8-step start/end frame file. DiffSynth-Studio's own examples use only the last file in the table,
where the problem does not show. This comes from reading the files and the code. It has not been seen on a GPU.

## 5. Getting LoRAs

```
remix-runner civitai login
remix-runner loras search "3d animation" --for ltx-2.5
remix-runner loras add "https://civitai.com/models/2895989?modelVersionId=3273961"
remix-runner loras add "https://civitai.com/models/2895989?modelVersionId=3273961" --for ltx-2.5
remix-runner loras add my-style.safetensors --for minimax-h3-ref2va --name "My Style" --trigger "sks neon style"
remix-runner loras list
remix-runner loras check my-style.safetensors
remix-runner loras remove my-style
remix-runner civitai logout
remix-runner run-local --model minimax-h3-video@int4 --lora my-style --lora-strength 0.8 --seed 7 --prompt "..."
```

- After `add`, the LoRA can be chosen in Remix Studio with every installed version it fits.
- A running runner notices the change by itself, as it does for models. It needs no restart.

### Choosing the main model

`--for` says which main model the LoRA is for. The choices are the bases in section 2, such as `minimax-h3-ref2va`,
`minimax-h3-fl2va` and `ltx-2.5`. It can be given more than once. It works the same for Civitai links and your own files.

- **Given:** the runner uses it and does not ask. If Civitai's label says something else, it only prints a note.
- **Not given:** the runner asks you to choose from the list. It marks the one that Civitai's label or the file's own
  notes suggest, but you decide.
- **Not given, and nobody can answer**, as in a script or with `--yes`: it stops before downloading, and says to add
  `--for`.

The layers are checked either way (section 4), so an LTX LoRA is still refused for H3. You choose the model, not a
precision: the LoRA then works with every installed version of that model that it fits.

### The Civitai downloader

It is part of the runner, in its own `civitai.py`. It shares no code with ComfyDL or with the Civitai projects of
Remix Studio. It follows Civitai's [API documentation](https://developer.civitai.com/site/reference/), read and tried on
2026-12-31. Civitai also has its own command-line tool, which the runner does not need.

1. **Read the link.** It accepts a page link, a download link, a version number, or an
   [AIR](https://developer.civitai.com/site/guide/air), Civitai's own identifier. An AIR looks like
   `urn:air:ltxv25:lora:civitai:2895989@3273961`: the model number, then `@` and the version. The `urn:air:` in front may
   be missing, and `+` with a file number may follow. An AIR from another source than Civitai is refused.
2. **Ask Civitai for the details:** name, type, base model, trigger words, files, sizes and fingerprints.
3. **Choose the version.** A page can hold versions for different models: the example above has one for LTX-2.5 and one
   for H3. If the link or AIR does not name a version, the runner lists them and asks. With `--for`, it lists only
   the versions for that model, and takes the one if there is just one. A plain number
   is read as a version, but if a model has the same number, the runner asks which one you mean.
4. **Choose the file.** Only `.safetensors` files of the type `Model`. If there are several, the runner lists them and
   asks. This is common: 46 of the 178 H3 versions we looked at have more than one file. A version with only a `.zip` is
   refused with a clear message.
5. **Show what will be downloaded**, with its size and the free disk space, and ask. `--yes` skips this question, but not
   the choice of a main model, version or file.
6. **Download** with the code that already downloads models. It can continue after an interruption.
7. **Check the SHA-256** that Civitai gives, then the layers (section 4). A file that fails is deleted. If Civitai gives
   no SHA-256, the download is refused.

Without `--for`, Civitai's label decides what the runner suggests:

| Civitai's base model | Suggested |
|---|---|
| `MiniMax H3` | Both H3 video bases, with the likely one marked if a name contains `ref2v` or `fl2v` |
| `MiniMax H3 Image` | `minimax-h3-image` |
| `LTXV 2.5` | `ltx-2.5` |
| Others, such as `LTXV2` or `LTXV 2.3` | None. Refused unless you give `--for` and the layers fit |

Civitai's type must be `LORA`. `DoRA` is refused, because mlx-serve does not support it. `LoCon` is refused until tested.

**A file you already have** can be looked up as well. The runner sends its SHA-256 to Civitai, never the file. If Civitai
knows it, the name, base model, trigger words and page are filled in. `--no-lookup` skips this.

**When Civitai says no**

| Answer | What the runner does |
|---|---|
| 401 | Says that the token is missing or wrong, and how to set it |
| 403, or early access | Says that your account may not download this LoRA yet, with the date if Civitai gives one |
| 404 | Says that the version does not exist or is not published |
| 429 | Waits as long as Civitai asks, then tries again |
| 500 and above | Tries again a few times, waiting longer each time |

### The Civitai token

**You need one.** Civitai says that most files need a token, and it marks all three LoRAs we looked at that way. Searching
and reading details work without one. The runner checks this before it starts, not after a failed download.

- You make it in your Civitai account, and type it into `civitai login` yourself. The runner then asks
  Civitai whether it works. `CIVITAI_TOKEN` can be used instead.
- It is stored like the runner's own secret, and never shown or logged.
- It is sent in a header, to `civitai.com` only. It is never put in an address, and never passed on when Civitai
  redirects the download to its file server.

### Whole models from Civitai

Civitai also has complete H3 and LTX models, about 11 to 65 GB each. They are harder than LoRAs, so they come later:

- **NVIDIA:** a changed H3 model in a packing we support could take the place of the main model file. The text encoder
  and decoders stay the same.
- **Mac:** mlx-serve needs its own format. A Civitai model would have to be converted first, and some packings may not
  convert well.
- Each one needs its own settings, such as the number of steps. Civitai does not give these in a form a program can use.

## 6. In Remix Studio

### Adding a LoRA to the workflow

1. Choose a Remix Runner model. If it supports LoRAs, the add menu shows **LoRA** beside Text, Image and Library.
2. Choosing it adds a LoRA step. The step lists the LoRAs on your runners that fit this model.
3. Pick one and set its strength with the slider. The step shows the trigger words, to copy into the prompt.

| Case | What happens |
|---|---|
| The model takes no LoRAs, such as H3 Flash | The menu has no LoRA entry |
| It takes LoRAs, but no runner has one that fits | The step shows the command that adds one from Civitai |
| You switch to a model the LoRA does not fit | The step stays, with a warning. No jobs are made until you remove or disable it |
| Several LoRAs in one step | One job for each, as a library gives one job for each item. Good for comparing |
| The same LoRA at several strengths in one step | One job for each strength |
| Several LoRA steps | All apply to each job, up to 4 |
| The same LoRA in two steps | It applies once, at the strength of the later step |

Jobs are refused instead of leaving the LoRA out, because a video without the style would look like a LoRA that
does not work.

### A new implementation

Remix Studio has LoRA steps for Civitai projects. **None of that code is used here**, because it has not been tested
thoroughly and Civitai jobs keep failing. It stays as it is: this plan neither changes nor removes it.

| Part | New for runner LoRAs |
|---|---|
| Workflow item | A type of its own, `lora`, with a `runnerLora` field: the chosen LoRAs, each with a key, name and strength |
| Checking saved items | Its own function |
| Step | A new `RunnerLoraStep.tsx`, with the runners' list, the strength and the trigger words |
| Combinations | Its own rules in `remixEngine.ts`, as in the table above |
| Jobs | A `loras` field on the job, not `civitaiParams` |
| Results | The LoRAs are kept with the runner's name and seed, so "reuse settings" and exports have them |
| MCP | An item type of its own, `runner_lora`. Civitai's `lora` is unchanged |

The new step uses only the general parts that every step uses, such as `StepCard`, `Slider` and `NumberField`.
Nothing with Civitai in its name is imported. Civitai projects do not get the new step, and runner models never see
a Civitai LoRA.

### What the runner reports

Each model gets one new, optional part. A model without it takes no LoRAs:

```json
"loras": {
  "max": 4,
  "items": [{ "key": "3fa9c1...", "name": "My Style", "strength": 0.8, "trigger": "sks neon style", "partial": false }]
}
```

`key` is the file's SHA-256, so two runners with the same file offer the same LoRA, whatever they call it. An older
Remix Studio ignores this part, so a newer runner still works with it.

### What a job says

```json
"options": { "resolution": "768p", "duration": 5, "loras": [{ "key": "3fa9c1...", "strength": 0.8 }] }
```

**It must be inside `options`.** A runner ignores unknown fields at the top of a task, so an older one would make the
video without the LoRA and report success. It refuses unknown fields inside `options`.

### Which runner gets the job

Today a job goes to any runner with its model. With LoRAs, the runner must have the job's LoRAs too:

- `Runner` stores which LoRAs it offers with which model, and `RunnerTask` which ones it needs. Both have a column
  `loraKeys`, with entries such as `minimax-h3-video@int4#3fa9c1...`.
- The three queries in `task-queue.ts` that match a task to a runner by model must also match by LoRA: two in the
  claim, and one for the wait clock.
- The list in the picker joins the LoRAs of all your runners. It must not be cut down to what all of them have, as
  the other options are, or a LoRA on one machine would vanish when a second one comes online.
- A job whose LoRA was removed waits, then fails, as for any model that is gone. The message names the LoRA.

## 7. What changes

**Runner**

| Part | Change |
|---|---|
| `lora_files.py` (new) | Reading headers, matching layers, writing the converted copy |
| `loras.py` (new) | Storage, and what a version offers |
| `lora_commands.py` (new) | The `loras` and `civitai` commands |
| `civitai.py` (new) | Reading links, details, search, token |
| `deploy.py` | Let its downloader also fetch LoRAs, with the token in a header |
| `protocol.py` | LoRAs in the manifest and in the task options |
| `models/base.py` | `lora_base` on `Version`; `loras` on `GenerateRequest`, each with a path and a strength |
| `worker.py` | Report LoRAs, check the ones a task asks for, hold them while it runs |
| `minimax_h3_video/versions.json`, `manifest.py`, `mlx.py`, `stage.py` | The two new Mac versions, their Turbo LoRA and steps |
| `mlx.py`, `stage.py`, shared with LTX | Pass `lora_paths` and `lora_scales` to mlx-serve |
| `minimax_h3_video/cuda.py`, `cuda_stage.py` | Load them after the Turbo LoRA, and fail if a layer was not applied |
| `cli.py` | `run-local --lora`, and LoRAs in `doctor` |

- **The final strength** is the one chosen in Studio times the file's own `alpha / rank`, which the converted copy holds.
- **LoRAs go on top of Turbo.** On NVIDIA, loading another one adds to the first. Both run beside the packed weights,
  which the H3 LoRA's author also found sharper than merging.
- **Turbo LoRAs are not in this list.** They are part of the model's files and never appear in Remix Studio.

**Remix Studio**

| Part | Change |
|---|---|
| `server/runners/protocol.ts`, `models.ts` | Read the LoRAs, and join them across runners |
| `server/runners/task-queue.ts`, `runner-jobs.ts` | Match by LoRA, and put them in the task |
| Database | New columns on workflow items, jobs, `Runner` and `RunnerTask` |
| `WorkflowPanel.tsx` | The LoRA entry in the add menu, for runner models that support it |
| `RunnerLoraStep.tsx` (new) | The step in section 6 |
| `draft-jobs.ts`, `remixEngine.ts` | Turn LoRA steps into jobs, or say why not |
| Reusing a result's settings, project export and import | Keep the LoRAs |
| MCP tools | Add a LoRA step, and list the LoRAs that fit a model |
| Six languages, docs site | New texts and a guide |

## 8. Phases

Phases 1 to 3 are built. Their checks on real clips are still open. Phase 4 is not started.

**Phase 1: LoRAs on the runner, on Mac.** The Civitai downloader, storage, matching, `run-local --lora`, LTX-2.5 and the
two new H3 versions. LTX-2.5 can be tried first, because `int4` is already installed on this Mac. Check on the way:

- Whether a clip with a LoRA fits in 64 GB. The Flash card lists 38.7 GiB for standard 4-bit H3 with Turbo, for one clip
- Which Turbo LoRA and number of steps suit `int4`
- How well LoRAs made for the standard H3 work with 4 bits

**Phase 2: Remix Studio.** Everything in section 6. The server and the runner change together, and either one still
works with an older version of the other.

**Phase 3: H3 Video on NVIDIA.** First confirm the Turbo LoRA fix on a GPU (section 4). A custom LoRA cannot be judged on
top of a wrong Turbo strength.

**Phase 4: the rest.**

- LTX on NVIDIA: 1080p and 1440p are made in two stages. Whether the LoRA should apply in both
- H3 Image on NVIDIA: whether the general loader understands H3 Image LoRAs
- H3 Image on Mac: the library has only an internal setting, without a strength. It is best to wait for a proper one
- Whole models from Civitai

If there is no room for a model, its code can still be written and tested without it. It is then marked experimental, and
`docs/models.md` says that it has not made a video yet.

## 9. Tests

Without a GPU:

- Each naming style is read correctly, with both kinds of `alpha`
- Each Turbo LoRA gets the scale in section 4
- An LTX LoRA is refused for H3, and a damaged or renamed file is refused
- A pruned version warns about timing layers, and the full version does not
- A Flash version refuses every LoRA, with the reason
- Every kind of Civitai link gives the right version, and a link without one asks, unless `--for` leaves just one
- An AIR is read with and without `urn:air:`, a version and a file number
- A version with several files asks, also with `--yes`
- Each of Civitai's refusals gives the right message, and a 429 waits as long as asked
- A `.zip`, a DoRA, a wrong SHA-256, another base model without `--for`, and a full disk are refused
- With `--for` the runner never asks for the main model. Without it, it always asks, and stops if nobody can answer
- The token is in no log, address or error message, and is not sent to the file server
- `alpha` is in the converted copy once, and is not applied again by either engine
- q, k and v end up in the order the model has
- Two LoRAs with the same name stay apart, and one file with two names is one LoRA
- A task that asks for a LoRA this runner does not have, or for more than the limit, is refused
- An older runner refuses a job with a LoRA instead of ignoring it
- Remix Studio: a job goes only to a runner that has its LoRA, and waits if none has
- Remix Studio: a LoRA on one runner stays in the list when a second runner comes online without it
- Remix Studio: saved Civitai projects open and make jobs exactly as before
- Remix Studio: switching to a model that does not fit warns, and makes no jobs
- A LoRA in use cannot be removed

With a GPU, for each base and precision:

- Strength 0 gives the same clip as no LoRA, as closely as two runs without a LoRA match each other
- Strength 1 shows the style, with sound and motion still intact
- Peak memory with and without the LoRA

## 10. Safety

- Only `.safetensors` files are accepted. Older formats such as `.ckpt` and `.pt` can run code when opened.
- The header's size and offsets are checked before anything is read from them.
- LoRA files and their paths never leave the machine. Remix Studio gets the name, fingerprint, trigger and strength.
- The server cannot send a LoRA or name a path. It can only ask for one that the runner reported.

## 11. Decisions

**Settled**

- You add a LoRA in the workflow, from the menu that adds images and libraries.
- The menu entry shows only for models that support LoRAs.
- Turbo LoRAs are kept apart from custom ones.
- The Civitai LoRA code in Remix Studio is not used, and is left alone.
- The runner has its own Civitai downloader. ComfyDL is not used.
- You can name the main model when adding a LoRA. If you do, it is used. If not, the runner asks.
- The Mac gets versions that support LoRAs, beside Flash.
- Building was approved on 2026-12-31. Testing waits until you say so.

**Assumed unless you change them**

- A LoRA can be used in Remix Studio as soon as it is added to the runner.
- Remix Studio shows the trigger words, and does not change your prompt.
- At most 4 LoRAs in one job.
- LoRAs come first, and whole models from Civitai last.
- The runner comes before Remix Studio, so that a real clip is seen early.

**Open**

- Whether you also want to start Civitai downloads from Remix Studio. This plan starts them on the runner's machine.
  Doing it from Remix Studio is handier when the runner is on another machine, but it lets the server tell a runner what
  to download, which the runner does not allow today.

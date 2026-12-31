"""One image made by DiffSynth-Studio, in a process of its own: python -m ...cuda_stage <work folder>.

Follows the library's low memory recipes in examples/qwen_image_21/model_inference_low_vram.
"""

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path


def check_hooks() -> None:
    """Fail clearly if the parts of the library that we use have changed."""
    from diffsynth.models.qwen_image_21_vae import QwenImage21VAE
    from diffsynth.pipelines import qwen_image_21 as library

    expected = {
        library.QwenImage21Pipeline.__call__: {
            "prompt", "edit_image", "height", "width", "seed", "num_inference_steps", "sigmas", "use_kv_cache",
            "progress_bar_cmd"},
        library.QwenImage21Pipeline.load_lora: {"module", "lora_config", "alpha", "hotload"},
        library.ModelConfig: {"path", "offload_device", "computation_dtype"},
        QwenImage21VAE.encode: {"x"},
        QwenImage21VAE.decode: {"z"},
    }
    for function, names in expected.items():
        if missing := names - set(inspect.signature(function).parameters):
            raise RuntimeError(f"DiffSynth-Studio changed {function.__qualname__}: no {', '.join(sorted(missing))}")


def model_configs(paths: dict, plan: dict) -> list:
    """The three parts of the model, each with where it waits until the GPU needs it."""
    import torch
    from diffsynth.pipelines.qwen_image_21 import ModelConfig

    def config(part: str, where: str = "memory") -> ModelConfig:
        waiting = ("disk", "disk") if where == "disk" else ("cpu", torch.bfloat16)
        ready = ("cuda", torch.bfloat16)
        settings = {"offload": waiting, "onload": waiting, "preparing": ready, "computation": ready}
        # The library knows a model by all of its files together, and one file by itself.
        path = paths[part] if len(paths[part]) > 1 else paths[part][0]
        return ModelConfig(path=path, **{
            f"{phase}_{key}": value
            for phase, pair in settings.items() for key, value in zip(("device", "dtype"), pair, strict=True)
        })

    return [config("dit"), config("text", plan["text_encoder"]), config("vae")]


def load_pipeline(paths: dict, plan: dict, loras: list[dict]):
    import torch
    from diffsynth.pipelines.qwen_image_21 import ModelConfig, QwenImage21Pipeline

    from ..minimax_h3_video.cuda_stage import add_loras

    pipe = QwenImage21Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=model_configs(paths, plan),
        processor_config=ModelConfig(path=paths["processor"]),
        vram_limit=plan["gpu_limit_gb"],
    )
    add_loras(pipe, loras)
    return pipe


def render(pipe, request: dict, send: Callable[[dict], None], finish_step: Callable[[], None] = lambda: None):
    """Generate one image, reporting each stage and step. `finish_step` waits for the GPU."""
    from PIL import Image

    references = []
    for path in request["references"]:
        with Image.open(path) as picture:
            picture.load()
            references.append(picture)
    encode, decode = pipe.vae.encode, pipe.vae.decode
    encoded = 0

    def encode_one(*args, **kwargs):
        nonlocal encoded
        send({"stage": "references", "step": encoded, "total": len(references)})
        result = encode(*args, **kwargs)
        finish_step()
        encoded += 1
        send({"stage": "references", "step": encoded, "total": len(references)})
        if encoded == len(references):  # It reads the prompt after the references.
            send({"stage": "text"})
        return result

    def steps(timesteps):
        total = len(timesteps)
        send({"stage": "denoise", "step": 0, "total": total})
        for step, timestep in enumerate(timesteps, 1):
            yield timestep
            finish_step()
            send({"stage": "denoise", "step": step, "total": total})

    def decode_image(*args, **kwargs):
        send({"stage": "decode"})
        return decode(*args, **kwargs)

    pipe.vae.encode, pipe.vae.decode = encode_one, decode_image
    return pipe(
        prompt=request["prompt"], edit_image=references or None, width=request["width"], height=request["height"],
        seed=request["seed"], num_inference_steps=request["steps"], sigmas=request["sigmas"],
        use_kv_cache=request["plan"]["remember_references"], progress_bar_cmd=steps,
    )


def main(work: Path) -> None:
    from ..stages import connect_stage

    send = connect_stage()
    # Loading the model has no name of its own. It can be the longest part.
    send({"stage": "text"})
    check_hooks()

    import torch

    request = json.loads((work / "request.json").read_text())
    pipe = load_pipeline(request["paths"], request["plan"], request["loras"])
    render(pipe, request, send, torch.cuda.synchronize).save(work / "image.png")
    send({"peak_gpu_bytes": torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))

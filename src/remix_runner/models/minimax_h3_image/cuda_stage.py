"""One whole DiffSynth-Studio generation in a process of its own: python -m ...cuda_stage <work folder>.

Follows the library's recipe for these files, in its docs/en/Model_Details/MiniMax-H3-Image.md.
"""

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path

DIT = "models/dit_8bit_int8"
TEXT_ENCODER = "models/MiniMax-H3/text_encoder_int8_convrot"
VAE = "models/vae_int8"
HEADS = "pdd_fused_heads"
PROCESSOR = "processor"


def check_hooks() -> None:
    """Fail clearly if the parts of the library that we use have changed."""
    from diffsynth.pipelines import minimax_h3_image as library

    expected = {
        library.MiniMaxH3ImagePipeline.__call__: {
            "prompt", "edit_image", "height", "width", "min_generation_area", "seed", "progress_bar_cmd"},
        library.MiniMaxH3ImagePipeline.decode_latents: {"latents"},
        library.MiniMaxH3ImageUnit_ReferenceEncoder.encode_reference_image: {"pipe", "image"},
        library.ModelConfig: {"path", "config_file", "offload_device", "computation_dtype"},
    }
    for function, names in expected.items():
        if missing := names - set(inspect.signature(function).parameters):
            raise RuntimeError(f"DiffSynth-Studio changed {function.__qualname__}: no {', '.join(sorted(missing))}")


def model_configs(files: Path, plan: dict) -> list:
    """The four model files, each with where it waits until the GPU needs it."""
    import torch
    from diffsynth.pipelines.minimax_h3_image import ModelConfig

    def placed(where: str) -> dict:
        if where == "gpu":
            return {}
        waiting = ("disk", "disk") if where == "disk" else ("cpu", torch.bfloat16)
        ready = ("cuda", torch.bfloat16)
        settings = {"offload": waiting, "onload": waiting, "preparing": ready, "computation": ready}
        return {
            f"{phase}_{key}": value
            for phase, pair in settings.items() for key, value in zip(("device", "dtype"), pair, strict=True)
        }

    def config(name: str, where: str, described: bool = False) -> ModelConfig:
        # The JSON file beside some weights tells the library how they were packed.
        description = str(files / f"{name}.json") if described else None
        return ModelConfig(path=str(files / f"{name}.safetensors"), config_file=description, **placed(where))

    return [
        config(DIT, plan["image_model"], described=True),
        config(TEXT_ENCODER, plan["text_encoder"], described=True),
        config(HEADS, plan["image_model"]),
        config(VAE, plan["image_model"]),
    ]


def load_pipeline(files: Path, plan: dict):
    import torch
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline, ModelConfig

    return MiniMaxH3ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=model_configs(files, plan),
        processor_config=ModelConfig(path=str(files / PROCESSOR)),
        vram_limit=plan["gpu_limit_gb"],
    )


def render(pipe, request: dict, send: Callable[[dict], None], finish_step: Callable[[], None] = lambda: None):
    """Generate one image, reporting each stage and step. `finish_step` waits for the GPU."""
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImageUnit_ReferenceEncoder
    from PIL import Image

    references = request["references"]
    encoder = next(unit for unit in pipe.units if isinstance(unit, MiniMaxH3ImageUnit_ReferenceEncoder))
    encode_units, encode_reference, decode = encoder.process, encoder.encode_reference_image, pipe.decode_latents
    encoded = 0

    def encode_all(*args, **kwargs):
        if references:
            send({"stage": "references", "step": 0, "total": len(references)})
        return encode_units(*args, **kwargs)

    def encode_one(*args, **kwargs):
        nonlocal encoded
        result = encode_reference(*args, **kwargs)
        finish_step()
        encoded += 1
        send({"stage": "references", "step": encoded, "total": len(references)})
        return result

    def steps(timesteps):
        total = len(timesteps)
        send({"stage": "denoise", "step": 0, "total": total})
        for step, timestep in enumerate(timesteps, 1):
            yield timestep
            finish_step()
            send({"stage": "denoise", "step": step, "total": total})

    def decode_latents(*args, **kwargs):
        send({"stage": "decode"})
        return decode(*args, **kwargs)

    encoder.process, encoder.encode_reference_image, pipe.decode_latents = encode_all, encode_one, decode_latents
    pictures = []
    for path in references:
        with Image.open(path) as picture:
            picture.load()
            pictures.append(picture)
    return pipe(
        prompt=request["prompt"], edit_image=pictures or None, width=request["width"], height=request["height"],
        seed=request["seed"], progress_bar_cmd=steps,
        # The library would otherwise render anything under 4 megapixels larger, then shrink it.
        min_generation_area=1024,
    )


def main(work: Path) -> None:
    from ..stages import connect_stage

    send = connect_stage()
    # Loading the model has no name of its own. It is by far the longest part of this stage.
    send({"stage": "text"})
    check_hooks()

    import torch

    request = json.loads((work / "request.json").read_text())
    pipe = load_pipeline(Path(request["models"]), request["plan"])
    render(pipe, request, send, torch.cuda.synchronize).save(work / "image.png")
    send({"peak_gpu_bytes": torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))

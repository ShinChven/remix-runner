"""One video made by DiffSynth-Studio, in a process of its own: python -m ...cuda_stage <work folder>.

Follows the library's recipe in examples/ltx2/model_inference_low_vram/LTX-2.5-T2AV-INT8-ConvRot.py.
"""

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path

# Steps that a two-stage clip adds after enlarging. The library fixes them.
ENLARGED_STEPS = 3


def check_hooks() -> None:
    """Fail clearly if the parts of the library that we use have changed."""
    from diffsynth.pipelines import ltx2_audio_video as library

    expected = {
        library.LTX2AudioVideoPipeline.__call__: {
            "prompt", "negative_prompt", "height", "width", "num_frames", "frame_rate", "num_inference_steps", "seed",
            "cfg_scale", "input_images", "input_images_indexes", "use_distilled_pipeline", "use_two_stage_pipeline",
            "tiled", "tile_size_in_frames", "progress_bar_cmd"},
        library.LTX2AudioVideoPipeline.from_pretrained: {"model_configs", "tokenizer_config", "vram_limit"},
        library.ModelConfig: {"path", "offload_device", "computation_dtype"},
    }
    for function, names in expected.items():
        if missing := names - set(inspect.signature(function).parameters):
            raise RuntimeError(f"DiffSynth-Studio changed {function.__qualname__}: no {', '.join(sorted(missing))}")


def load_pipeline(paths: dict, plan: dict):
    import torch
    from diffsynth.pipelines.ltx2_audio_video import LTX2AudioVideoPipeline, ModelConfig

    def config(part: str, where: str = "memory") -> ModelConfig:
        waiting = ("disk", "disk") if where == "disk" else ("cpu", torch.bfloat16)
        ready = ("cuda", torch.bfloat16)
        settings = {"offload": waiting, "onload": waiting, "preparing": ready, "computation": ready}
        return ModelConfig(path=paths[part], **{
            f"{phase}_{key}": value
            for phase, pair in settings.items() for key, value in zip(("device", "dtype"), pair, strict=True)
        })

    return LTX2AudioVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        tokenizer_config=ModelConfig(path=paths["tokenizer"]),
        model_configs=[
            config("text", plan["text_encoder"]), config("text_projection", plan["text_encoder"]),
            config("dit"), config("video_vae"), config("audio_vae"), config("upscaler"),
        ],
        vram_limit=plan["gpu_limit_gb"],
    )


def render(pipe, request: dict, send: Callable[[dict], None], finish_step: Callable[[], None] = lambda: None):
    """Generate the frames and the sound, reporting each stage and step. `finish_step` waits for the GPU."""
    from PIL import Image

    def opened(path: str):
        with Image.open(path) as picture:
            return picture.convert("RGB")

    decode = pipe.video_vae_decoder.decode
    total = request["steps"] + (ENLARGED_STEPS if request["two_stage"] else 0)
    done = 0

    def steps(timesteps):  # Called once for each of the two stages.
        nonlocal done
        send({"stage": "denoise", "step": done, "total": total})
        for timestep in timesteps:
            yield timestep
            finish_step()
            done += 1
            send({"stage": "denoise", "step": done, "total": total})

    def decode_video(*args, **kwargs):
        send({"stage": "decode"})
        return decode(*args, **kwargs)

    pipe.video_vae_decoder.decode = decode_video
    keyframes = request["keyframes"]
    return pipe(
        prompt=request["prompt"], negative_prompt=pipe.default_negative_prompt["LTX-2.5"],
        width=request["width"], height=request["height"], seed=request["seed"],
        num_frames=request["num_frames"], frame_rate=request["fps"], num_inference_steps=request["steps"],
        cfg_scale=1.0, use_distilled_pipeline=True, use_two_stage_pipeline=request["two_stage"],
        input_images=[opened(path) for _, path in keyframes] or None,
        # The library counts from the start only.
        input_images_indexes=[index % request["num_frames"] for index, _ in keyframes],
        tiled=True, tile_size_in_frames=80,
        progress_bar_cmd=steps,
    )


def main(work: Path) -> None:
    from ..minimax_h3_video.cuda_stage import save
    from ..stages import connect_stage

    send = connect_stage()
    # Loading the model has no name of its own. It can be the longest part.
    send({"stage": "text"})
    check_hooks()

    import imageio_ffmpeg
    import torch

    request = json.loads((work / "request.json").read_text())
    pipe = load_pipeline(request["paths"], request["plan"])
    frames, waveform = render(pipe, request, send, torch.cuda.synchronize)
    # (channels, samples) in -1..1 -> the interleaved 16-bit samples a WAV file holds.
    sound = (waveform.float().clamp(-1, 1) * 32767).short().cpu()
    save(frames, sound.T.contiguous().numpy().tobytes(), sound.shape[0], pipe.audio_vocoder.output_sampling_rate,
         request, work, imageio_ffmpeg.get_ffmpeg_exe())
    send({"peak_gpu_bytes": torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))

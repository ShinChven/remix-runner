"""One video made by DiffSynth-Studio, in a process of its own: python -m ...cuda_stage <work folder>.

Follows the library's low memory recipes in examples/minimax_h3/model_inference_low_vram.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import wave
from collections.abc import Callable
from pathlib import Path


def check_hooks() -> None:
    """Fail clearly if the parts of the library that we use have changed."""
    from diffsynth.pipelines import minimax_h3_audio_video as library

    expected = {
        library.MiniMaxH3Pipeline.__call__: {
            "prompt", "height", "width", "num_frames", "num_inference_steps", "seed", "flow_shift",
            "keyframes", "keyframe_indices", "references", "progress_bar_cmd"},
        library.MiniMaxH3Pipeline.load_lora: {"module", "lora_config", "alpha", "hotload"},
        library.ModelConfig: {"path", "offload_device", "computation_dtype"},
    }
    for function, names in expected.items():
        if missing := names - set(inspect.signature(function).parameters):
            raise RuntimeError(f"DiffSynth-Studio changed {function.__qualname__}: no {', '.join(sorted(missing))}")


def add_loras(pipe, loras: list[dict]) -> None:
    """Put the Turbo LoRA and the user's own on top of each other.

    Packed weights cannot take a LoRA merged into them, so each is applied while they run. The library only prints how
    many layers it found, so count them: a LoRA that is left out would go unnoticed.
    """
    from diffsynth.pipelines.minimax_h3_audio_video import ModelConfig

    def attached() -> int:
        return sum(len(layer.lora_A_weights) for layer in pipe.dit.modules() if hasattr(type(layer), "lora_forward"))

    for lora in loras:
        before = attached()
        pipe.load_lora(pipe.dit, ModelConfig(path=lora["path"]), alpha=lora["strength"], hotload=True)
        if attached() - before != lora["layers"]:
            raise RuntimeError(f"Only {attached() - before} of the {lora['layers']} layers of a LoRA were applied")


def load_pipeline(paths: dict, plan: dict, loras: list[dict]):
    import torch
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig

    def config(part: str, where: str = "memory") -> ModelConfig:
        waiting = ("disk", "disk") if where == "disk" else ("cpu", torch.bfloat16)
        ready = ("cuda", torch.bfloat16)
        settings = {"offload": waiting, "onload": waiting, "preparing": ready, "computation": ready}
        return ModelConfig(path=paths[part], **{
            f"{phase}_{key}": value
            for phase, pair in settings.items() for key, value in zip(("device", "dtype"), pair, strict=True)
        })

    pipe = MiniMaxH3Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[config("dit"), config("text", plan["text_encoder"]), config("video_vae"), config("audio_vae")],
        processor_config=ModelConfig(path=paths["processor"]),
        vram_limit=plan["gpu_limit_gb"],
    )
    add_loras(pipe, loras)
    return pipe


def render(pipe, request: dict, send: Callable[[dict], None], finish_step: Callable[[], None] = lambda: None):
    """Generate the frames and the sound, reporting each stage and step. `finish_step` waits for the GPU."""
    from PIL import Image

    def opened(path: str):
        with Image.open(path) as picture:
            return picture.convert("RGB")

    decode = pipe.video_vae.decode_video

    def steps(timesteps):
        total = len(timesteps)
        send({"stage": "denoise", "step": 0, "total": total})
        for step, timestep in enumerate(timesteps, 1):
            yield timestep
            finish_step()
            send({"stage": "denoise", "step": step, "total": total})

    def decode_video(*args, **kwargs):
        send({"stage": "decode"})
        return decode(*args, **kwargs)

    pipe.video_vae.decode_video = decode_video
    keyframes = request["keyframes"]
    return pipe(
        prompt=request["prompt"], width=request["width"], height=request["height"], seed=request["seed"],
        num_frames=request["num_frames"], num_inference_steps=request["steps"], flow_shift=request["flow_shift"],
        keyframes=[opened(path) for _, path in keyframes] or None,
        keyframe_indices=[index for index, _ in keyframes] or None,
        references=[{"type": "image", "image": opened(path)} for path in request["references"]] or None,
        progress_bar_cmd=steps,
    )


def save(frames: list, audio: bytes | None, channels: int, rate: int, request: dict, work: Path, ffmpeg: str) -> None:
    """Cut the clip to the length that was asked for: the model only makes certain numbers of frames."""
    wanted = frames[:request["duration"] * request["fps"]]
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{request['width']}x{request['height']}", "-r", str(request["fps"]),
               "-i", str(work / "video.rgb")]
    with (work / "video.rgb").open("wb") as out:
        for frame in wanted:
            out.write(frame.tobytes())
    if audio:
        with wave.open(str(work / "audio.wav"), "wb") as out:
            out.setnchannels(channels)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(audio)
        command += ["-i", str(work / "audio.wav"), "-c:a", "aac", "-b:a", "192k"]
    command += ["-t", str(request["duration"]), "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(work / "video.mp4")]
    done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"ffmpeg could not save the video: {done.stderr.strip().splitlines()[-1:]}")


def main(work: Path) -> None:
    from ..stages import connect_stage

    send = connect_stage()
    # Loading the model has no name of its own. It can be the longest part.
    send({"stage": "text"})
    check_hooks()

    import imageio_ffmpeg
    import torch

    request = json.loads((work / "request.json").read_text())
    pipe = load_pipeline(request["paths"], request["plan"], request["loras"])
    frames, waveform = render(pipe, request, send, torch.cuda.synchronize)
    # (channels, samples) in -1..1 -> the interleaved 16-bit samples a WAV file holds.
    sound = (waveform.float().clamp(-1, 1) * 32767).short().cpu()
    save(frames, sound.T.contiguous().numpy().tobytes(), sound.shape[0], pipe.audio_vae.sample_rate, request, work,
         imageio_ffmpeg.get_ffmpeg_exe())
    send({"peak_gpu_bytes": torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))

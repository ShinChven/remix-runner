"""NVIDIA backend. Runs DiffSynth-Studio in a process of its own, as MiniMax H3 Video does.

It has not run on a real GPU yet, so it is marked experimental and its limits are estimates.
"""

from __future__ import annotations

import threading
from pathlib import Path

from ...errors import ModelNotReady
from ...hardware import detect, nvidia_gpu
from ...protocol import Hardware
from ..base import GenerateRequest, GenerateResult, ProgressCallback, Version
from ..minimax_h3_video.cuda import Precision, keyframes, library_problem, machine_problems, run_gpu
from ..minimax_h3_video.pictures import check_frames
from .manifest import DURATIONS, FPS, STEPS, check_steps, frames_to_render, stall_seconds

# Lightricks gives 16 GB as the smallest card. INT8 needs Ampere (RTX 30, A100) or newer.
INT8 = Precision(15, (8, 0), ("comfy-kitchen", "av", "torchaudio"))
# From this short side, a clip is made at half size first and then enlarged, as in the library's recipe.
TWO_STAGE_FROM = 1024
# Left free on the GPU for the work itself.
GPU_RESERVE_GB = 4

PARTS = {
    "dit": "diffusion_models/", "text": "text_encoders/", "text_projection": "text_encoder_post_modules",
    "video_vae": "vae/ltx-2.5-video-vae", "audio_vae": "vae/ltx-2.5-audio-vae", "upscaler": "latent_upscale_models/",
}


def check_machine(version: Version, hardware: Hardware) -> list[str]:
    return machine_problems(version, hardware, INT8)


def model_paths(version: Version, files: Path) -> dict[str, str]:
    """The files of a version, by what the library does with them."""
    paths = [item.path for item in version.files]
    found = {part: str(files / next(path for path in paths if path.startswith(start))) for part, start in PARTS.items()}
    return found | {"tokenizer": str(files / "tokenizer")}


def memory_plan(paths: dict[str, str], gpu_memory_gb: float, memory_gb: int) -> dict:
    """Where the text encoder waits until the GPU needs it: "memory" or "disk", and how much of the GPU to fill."""
    size = sum(Path(paths[part]).stat().st_size for part in PARTS) / 1024**3
    return {
        "text_encoder": "memory" if memory_gb >= size + 8 else "disk",
        "gpu_limit_gb": round(gpu_memory_gb - GPU_RESERVE_GB, 1),
    }


def generate(
    version: Version, files: Path, request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event
) -> GenerateResult:
    if problem := library_problem(INT8):
        raise ModelNotReady(problem)
    frames = check_frames(version, request)
    check_steps(request.steps)
    duration = request.duration or DURATIONS[0]
    gpu = nvidia_gpu()
    if gpu is None:
        raise ModelNotReady("The NVIDIA GPU is gone: nvidia-smi found none")
    paths = model_paths(version, files)

    def job(work: Path) -> dict:
        return {
            "num_frames": frames_to_render(duration), "duration": duration, "fps": FPS, "steps": STEPS,
            "two_stage": min(request.width, request.height) >= TWO_STAGE_FROM,
            "paths": paths, "keyframes": keyframes(frames, request, work),
            "plan": memory_plan(paths, gpu.memory_gb, detect().memory_gb),
        }

    return run_gpu(request, progress, cancel, gpu, stage=f"{__package__}.cuda_stage", job=job,
                   stall_seconds=stall_seconds(request, duration))

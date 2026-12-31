"""NVIDIA backend. Runs DiffSynth-Studio in a process of its own, so that ending it frees the GPU.

It has not run on a real GPU yet, so it is marked experimental and its limits are estimates.
"""

from __future__ import annotations

import threading
from pathlib import Path

from ...errors import ModelNotReady
from ...hardware import detect, nvidia_gpu
from ...lora_files import write_copies
from ...protocol import Hardware
from ..base import GenerateRequest, GenerateResult, ProgressCallback, Version
from ..minimax_h3_image.cuda import stage_environment
from ..minimax_h3_image.manifest import render_size
from ..minimax_h3_video.cuda import Precision, library_problem, machine_problems
from .common import check_request, make_image
from .manifest import TURBO_SIGMAS, is_turbo, steps_to_take

# The parts are streamed to the GPU as they are needed, so it does not have to hold them all.
BF16 = Precision(11, (7, 5), ())
# Left free on the GPU for the work itself.
GPU_RESERVE_GB = 4
# What the model remembers of a reference between steps: two numbers of 2 bytes for each of the 4096 values in each of
# the 32 blocks, for every 16x16 pixels. The text encoder's view of it adds a quarter.
MEMORY_PER_PIXEL = 2 * 2 * 4096 * 32 / 16**2 * 1.25
# What must stay for the model beside that. Below it, the references are worked through again in every step.
LEAST_FOR_MODEL_GB = 3


def check_machine(version: Version, hardware: Hardware) -> list[str]:
    return machine_problems(version, hardware, BF16)


def model_paths(version: Version, files: Path) -> dict:
    """The files of a version, by what the library does with them."""
    weights = [item.path for item in version.files if item.path.endswith(".safetensors")]
    folders = {"dit": "transformer/", "text": "text_encoder/", "vae": "vae/"}
    found = {part: [str(files / path) for path in sorted(weights) if path.startswith(folder)]
             for part, folder in folders.items()}
    return {**found, "processor": str(files / "processor")}


def memory_plan(paths: dict, gpu_memory_gb: float, memory_gb: int, reference_pixels: int) -> dict:
    """Where the text encoder waits until the GPU needs it, how much of the GPU to fill, and whether to remember the
    references between steps."""
    size = sum(Path(path).stat().st_size for part in ("dit", "text", "vae") for path in paths[part]) / 1024**3
    remembered = reference_pixels * MEMORY_PER_PIXEL / 1024**3
    room = gpu_memory_gb - GPU_RESERVE_GB
    keep = room - remembered >= LEAST_FOR_MODEL_GB
    return {
        "text_encoder": "memory" if memory_gb >= size + 8 else "disk",
        "gpu_limit_gb": round(room - remembered if keep else room, 1),
        "remember_references": keep,
    }


def generate(
    version: Version, files: Path, request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event
) -> GenerateResult:
    if problem := library_problem(BF16):
        raise ModelNotReady(problem)
    check_request(request)
    steps = steps_to_take(version, request.steps)
    gpu = nvidia_gpu()
    if gpu is None:
        raise ModelNotReady("The NVIDIA GPU is gone: nvidia-smi found none")
    paths = model_paths(version, files)
    width, height = render_size(request.width, request.height)

    def job(work: Path) -> dict:
        return {
            "steps": steps, "sigmas": TURBO_SIGMAS if is_turbo(version) else None, "paths": paths,
            "loras": write_copies(version, request.loras, work, cancel),
            "references": [str(path.absolute()) for path in request.references],
            # The library scales every reference to the area of the result.
            "plan": memory_plan(paths, gpu.memory_gb, detect().memory_gb, len(request.references) * width * height),
        }

    return make_image(request, progress, cancel, stage=f"{__package__}.cuda_stage",
                      env=lambda work: stage_environment(gpu), job=job)

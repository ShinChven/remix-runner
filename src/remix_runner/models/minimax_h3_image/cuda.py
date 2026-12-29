"""NVIDIA backend. Runs DiffSynth-Studio in a process of its own, so that ending it frees the GPU.

Written against DiffSynth-Studio's source and never run on a real GPU yet, so the version is
marked experimental.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import threading
import time
from pathlib import Path

from ...errors import ModelNotReady
from ...hardware import Gpu, detect, nvidia_gpu
from ...logs import event
from ...protocol import Hardware, Stage
from ..base import GenerateRequest, GenerateResult, Progress, ProgressCallback, Version
from ..stages import run_stage, work_folder
from .common import check_request, save
from .manifest import render_size

LIBRARY, LIBRARY_VERSION = "diffsynth", "2.2.5"
INSTALL = "Run: uv sync --extra cuda"
# INT8 runs on 8-bit tensor cores, which came with compute capability 8.0. A T4 has 7.5.
MIN_COMPUTE = (8, 0)
# What a 24 GB card has left for programs: an L4 reports 22.5.
MIN_GPU_GB = 22
# All parts together need about 50 GB on the GPU. Below this they are streamed from memory.
RESIDENT_GPU_GB = 72
# Streaming keeps the image model, 20 GB, in memory. From here the text encoder, 27 GB, fits too.
ROOMY_MEMORY_GB = 60
# Left free while streaming, as in the library's recipe for 24 GB cards.
GPU_RESERVE_GB = 4


def check_machine(version: Version, hardware: Hardware) -> list[str]:
    if hardware.platform != version.platform:
        return [f"It needs {version.platform} with an NVIDIA GPU, but this machine is {hardware.platform}"]
    gpu = nvidia_gpu()
    if gpu is None:
        return ["It needs an NVIDIA GPU, but nvidia-smi found none"]
    problems = []
    if gpu.compute < MIN_COMPUTE:
        problems.append(
            f"It needs a GPU with compute capability {_dotted(MIN_COMPUTE)} or newer, "
            f"but the {gpu.name} has {_dotted(gpu.compute)}"
        )
    if gpu.memory_gb < MIN_GPU_GB:
        problems.append(f"It needs a GPU with 24 GB of memory, but the {gpu.name} has {gpu.memory_gb:.0f} GB")
    if hardware.memory_gb < version.min_memory_gb:
        problems.append(f"It needs {version.min_memory_gb} GB of memory, but this machine has {hardware.memory_gb} GB")
    if problem := library_problem():
        problems.append(problem)
    return problems


def _dotted(compute: tuple[int, int]) -> str:
    return ".".join(map(str, compute))


def library_problem() -> str | None:
    try:
        found = importlib.metadata.version(LIBRARY)
        # Decodes part of the weights on the GPU, and the library does not ask for it itself.
        importlib.metadata.version("cupy-cuda12x")
    except importlib.metadata.PackageNotFoundError as error:
        return f"{error.name} is not installed. {INSTALL}"
    if found != LIBRARY_VERSION:
        return f"It needs {LIBRARY} {LIBRARY_VERSION}, but {found} is installed. {INSTALL}"
    return None


def memory_plan(gpu: Gpu, memory_gb: int) -> dict:
    """Where each part of the model waits until the GPU needs it: "gpu", "memory" or "disk"."""
    if gpu.memory_gb >= RESIDENT_GPU_GB:
        return {"image_model": "gpu", "text_encoder": "gpu", "gpu_limit_gb": None}
    return {
        "image_model": "memory",
        "text_encoder": "memory" if memory_gb >= ROOMY_MEMORY_GB else "disk",
        "gpu_limit_gb": round(gpu.memory_gb - GPU_RESERVE_GB, 1),
    }


def stage_environment(gpu: Gpu) -> dict[str, str]:
    # DIFFSYNTH_* variables could swap in other weights or kernels.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("DIFFSYNTH_", "PYTHON"))}
    return env | {
        "CUDA_VISIBLE_DEVICES": gpu.id,
        # The files are already here and checked, so nothing may be downloaded.
        "DIFFSYNTH_SKIP_DOWNLOAD": "true", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }


def generate(
    version: Version, files: Path, request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event
) -> GenerateResult:
    if problem := library_problem():
        raise ModelNotReady(problem)
    check_request(request)
    gpu = nvidia_gpu()
    if gpu is None:
        raise ModelNotReady("The NVIDIA GPU is gone: nvidia-smi found none")
    width, height = render_size(request.width, request.height)
    began: list[tuple[Stage, float]] = []

    def on_message(message: dict) -> None:
        if stage := message.get("stage"):
            if not began or began[-1][0] != stage:
                began.append((stage, time.monotonic()))
            progress(Progress(stage, message.get("step"), message.get("total")))
        if "peak_gpu_bytes" in message:
            event("stage finished", stage="decode", peak_gpu_gb=round(message["peak_gpu_bytes"] / 1e9, 2))

    with work_folder() as work:
        (work / "request.json").write_text(json.dumps({
            "prompt": request.prompt, "models": str(files), "width": width, "height": height, "seed": request.seed,
            "references": [str(path.absolute()) for path in request.references],
            "plan": memory_plan(gpu, detect().memory_gb),
        }))
        run_stage(
            [sys.executable, "-P", "-m", f"{__package__}.cuda_stage", str(work)],
            name="GPU", env=stage_environment(gpu), cancel=cancel,
            stall_seconds=request.stall_seconds, on_message=on_message, redact=(request.prompt,),
        )
        ends = [at for _, at in began[1:]] + [time.monotonic()]
        save(work / "image.png", request)
    seconds = {stage: round(end - at, 1) for (stage, at), end in zip(began, ends, strict=True)}
    return GenerateResult(request.output, request.width, request.height, request.seed, seconds)

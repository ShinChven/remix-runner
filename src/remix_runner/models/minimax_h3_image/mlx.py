"""Apple Silicon backend. Starts the stages of h3-image-mlx one by one, each in its own process."""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import threading
import time
from pathlib import Path

from ...errors import ModelNotReady
from ...hardware import detect
from ...logs import event
from ...protocol import Hardware, Stage
from ..base import GenerateRequest, GenerateResult, Progress, ProgressCallback, Version
from ..stages import keep_awake, run_stage, work_folder
from .common import STEPS, check_request, save
from .manifest import render_size

LIBRARY, LIBRARY_VERSION = "h3-image-mlx", "0.1.0a10"
# Library stage name -> name we report.
STAGES: dict[str, Stage] = {"text": "text", "references": "references", "dit": "denoise", "vae": "decode"}


def check_machine(version: Version, hardware: Hardware) -> list[str]:
    problems = []
    if hardware.platform != version.platform:
        problems.append(f"It needs {version.platform}, but this machine is {hardware.platform}")
        return problems
    if hardware.memory_gb < version.min_memory_gb:
        problems.append(f"It needs {version.min_memory_gb} GB of memory, but this machine has {hardware.memory_gb} GB")
    if problem := library_problem():
        problems.append(problem)
    return problems


def library_problem() -> str | None:
    try:
        found = importlib.metadata.version(LIBRARY)
    except importlib.metadata.PackageNotFoundError:
        return f"{LIBRARY} is not installed. Run: uv sync --extra mlx"
    if found != LIBRARY_VERSION:
        return f"It needs {LIBRARY} {LIBRARY_VERSION}, but {found} is installed. Run: uv sync --extra mlx"
    return None


def stage_environment(memory_gb: int) -> dict[str, str]:
    # The library reads H3_* variables that could swap in other weights or settings.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("H3_", "PYTHON"))}
    # Without a budget the library keeps so small a buffer cache that 2K images take much longer.
    # It never uses more than about 0.5 MB per token of this.
    env["H3_GPU_BUDGET_MB"] = str(memory_gb * 1024 // 4)
    return env


def generate(
    version: Version, files: Path, request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event
) -> GenerateResult:
    if problem := library_problem():
        raise ModelNotReady(problem)
    check_request(request)
    hardware = detect()
    width, height = render_size(request.width, request.height)
    references = [str(path.absolute()) for path in request.references]
    seconds: dict[Stage, float] = {}

    with work_folder() as work, keep_awake():
        (work / "request.json").write_text(json.dumps({
            "prompt": request.prompt, "models": str(files), "width": width, "height": height,
            "seed": request.seed, "references": references, "backend": "auto", "dit_mode": "auto",
            "precision": version.id,
        }))
        for library_stage, stage in STAGES.items():
            if stage == "references" and not references:
                continue
            total = {"denoise": STEPS, "references": len(references)}.get(stage)
            progress(Progress(stage, 0 if total else None, total))

            def on_message(message: dict, stage=stage, total=total):
                if "step" in message:
                    progress(Progress(stage, message["step"], total))
                if "peak_gpu_bytes" in message:
                    event("stage finished", stage=stage, peak_gpu_gb=round(message["peak_gpu_bytes"] / 1e9, 2))

            began = time.monotonic()
            run_stage(
                [sys.executable, "-P", "-m", f"{__package__}.stage", library_stage, str(work)],
                name=stage, env=stage_environment(hardware.memory_gb), cancel=cancel,
                stall_seconds=request.stall_seconds, on_message=on_message, redact=(request.prompt,),
            )
            seconds[stage] = round(time.monotonic() - began, 1)
        save(work / "image.png", request)
    return GenerateResult(request.output, request.width, request.height, request.seed, seconds)

"""Apple Silicon backend. Runs mlx-serve for one job, in a process of its own, so that ending it frees the GPU."""

from __future__ import annotations

import threading
from pathlib import Path

from ...lora_files import write_copies
from ...protocol import Hardware
from ..base import GenerateRequest, GenerateResult, ProgressCallback, Version
from ..minimax_h3_video.mlx import stage_environment
from ..minimax_h3_video.pictures import as_png
from .common import check_request, make_image
from .manifest import steps_to_take


def check_machine(version: Version, hardware: Hardware) -> list[str]:
    if hardware.platform != version.platform:
        return [f"It needs {version.platform}, but this machine is {hardware.platform}"]
    return []


def generate(
    version: Version, files: Path, request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event
) -> GenerateResult:
    check_request(request)
    steps = steps_to_take(version, request.steps)
    engine = next(item.path for item in version.files if item.path.startswith("engine/"))

    def job(work: Path) -> dict:
        return {
            "engine": str(files / engine), "model": str(files), "steps": steps,
            "loras": write_copies(version, request.loras, work, cancel),
            "references": [str(as_png(path, work / f"reference-{number}.png"))
                           for number, path in enumerate(request.references, 1)],
        }

    return make_image(request, progress, cancel, stage=f"{__package__}.stage", env=stage_environment, job=job)

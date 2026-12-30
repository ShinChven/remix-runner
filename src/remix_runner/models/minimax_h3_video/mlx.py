"""Apple Silicon backend. Runs mlx-serve for one job, in a process of its own, so that ending it frees the GPU."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from ...errors import GenerationFailed, InvalidRequest, ModelNotReady
from ...logs import event
from ...protocol import Hardware, Stage
from ..base import GenerateRequest, GenerateResult, Progress, ProgressCallback, Version
from ..stages import keep_awake, run_stage, work_folder
from .manifest import DURATIONS, FPS, STEPS, check_clip, frames_to_render
from .pictures import as_png, check_pictures

# The service does not have Homebrew on its PATH.
FFMPEG_FOLDERS = ("/opt/homebrew/bin", "/usr/local/bin")


def check_machine(version: Version, hardware: Hardware) -> list[str]:
    if hardware.platform != version.platform:
        return [f"It needs {version.platform}, but this machine is {hardware.platform}"]
    problems = []
    if not find_ffmpeg():
        problems.append("ffmpeg is not installed. Run: brew install ffmpeg")
    return problems


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg") or shutil.which("ffmpeg", path=os.pathsep.join(FFMPEG_FOLDERS))


def stage_environment(work: Path) -> dict[str, str]:
    # The engine reads variables that change how it renders, and writes logs to the home folder.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("MLX_", "H3_", "LTX_", "PYTHON"))}
    return {**env, "HOME": str(work)}


def stall_seconds(request: GenerateRequest, duration: int) -> float:
    """The engine only reports whole steps. A step of a large clip can take an hour."""
    size = request.width * request.height * frames_to_render(duration) / (640 * 352 * 124)
    return request.stall_seconds * max(1.0, size)


def generate(
    version: Version, files: Path, request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event
) -> GenerateResult:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ModelNotReady("ffmpeg is not installed. Run: brew install ffmpeg")
    frames = check_pictures(version, request)
    duration, steps = request.duration or DURATIONS[0], request.steps or STEPS[0]
    if steps not in STEPS:
        raise InvalidRequest(f"The model makes a clip in {', '.join(map(str, sorted(STEPS)))} steps, not {steps}")
    check_clip(request.width, request.height, duration)
    return run_engine(
        version, files, request, progress, cancel, ffmpeg=ffmpeg, frames=frames, duration=duration,
        body={"num_frames": frames_to_render(duration), "steps": steps},
        stall_seconds=stall_seconds(request, duration),
    )


def run_engine(
    version: Version, files: Path, request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event,
    *, ffmpeg: str, frames: dict[str, Path], duration: int, body: dict, stall_seconds: float,
) -> GenerateResult:
    """Make one checked clip with mlx-serve. `body` holds what is the model's own in the request to it."""
    engine = next(item.path for item in version.files if item.path.startswith("engine/"))
    seconds: dict[Stage, float] = {}
    current: Stage | None = None
    began = 0.0

    def enter(stage: Stage | None) -> None:
        nonlocal current, began
        now = time.monotonic()
        if current:
            seconds[current] = round(seconds.get(current, 0) + now - began, 1)
        current, began = stage, now

    def on_message(message: dict) -> None:
        if stage := message.get("stage"):
            if stage != current:
                enter(stage)
            elif "step" not in message:
                return  # The engine repeats a stage for each of its parts.
            progress(Progress(stage, message.get("step"), message.get("total")))
        if peak := message.get("peak_memory_bytes"):
            event("video finished", peak_memory_gb=round(peak / 1e9, 2))

    with work_folder() as work, keep_awake():
        (work / "request.json").write_text(json.dumps({
            "engine": str(files / engine), "model": str(files), "ffmpeg": ffmpeg, "fps": FPS, "duration": duration,
            "body": {
                "prompt": request.prompt, "width": request.width, "height": request.height, "seed": request.seed,
                "stream": True, **body,
            },
            "references": [str(as_png(path, work / f"reference-{number}.png"))
                           for number, path in enumerate(request.references, 1)],
            "frames": {
                field: str(as_png(path, work / f"{field}.png", (request.width, request.height)))
                for field, path in frames.items()
            },
        }))
        run_stage(
            [sys.executable, "-P", "-m", f"{__package__}.stage", str(work)],
            name="video", env=stage_environment(work), cancel=cancel, stall_seconds=stall_seconds,
            on_message=on_message, redact=(request.prompt,),
        )
        enter(None)
        partial = request.output.with_name(f".{request.output.name}.part")
        try:
            shutil.copyfile(work / "video.mp4", partial)
            partial.replace(request.output)
        except OSError as error:
            raise GenerationFailed(f"Could not save the video: {error}") from error
        finally:
            partial.unlink(missing_ok=True)
    return GenerateResult(request.output, request.width, request.height, request.seed, seconds)

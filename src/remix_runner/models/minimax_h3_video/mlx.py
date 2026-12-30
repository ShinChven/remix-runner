"""Apple Silicon backend. Runs mlx-serve for one job, in a process of its own, so that ending it frees the GPU."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from PIL import Image, ImageOps

from ...errors import GenerationFailed, InvalidRequest, ModelNotReady
from ...logs import event
from ...protocol import Hardware, Stage
from ..base import GenerateRequest, GenerateResult, Progress, ProgressCallback, Version
from ..minimax_h3_image.common import check_inputs
from ..stages import keep_awake, run_stage, work_folder
from .manifest import DURATIONS, FPS, FRAME_VERSIONS, MAX_REFERENCES, STEPS, check_clip, frames_to_render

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
    env = {key: value for key, value in os.environ.items() if not key.startswith(("MLX_", "H3_", "PYTHON"))}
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
    frames = _check_pictures(version, request)
    duration, steps = request.duration or DURATIONS[0], request.steps or STEPS[0]
    if steps not in STEPS:
        raise InvalidRequest(f"The model makes a clip in {', '.join(map(str, sorted(STEPS)))} steps, not {steps}")
    check_clip(request.width, request.height, duration)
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
                "num_frames": frames_to_render(duration), "steps": steps, "stream": True,
            },
            "references": [str(_as_png(path, work / f"reference-{number}.png"))
                           for number, path in enumerate(request.references, 1)],
            "frames": {
                field: str(_as_png(path, work / f"{field}.png", (request.width, request.height)))
                for field, path in frames.items()
            },
        }))
        run_stage(
            [sys.executable, "-P", "-m", f"{__package__}.stage", str(work)],
            name="video", env=stage_environment(work), cancel=cancel, stall_seconds=stall_seconds(request, duration),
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


def _check_pictures(version: Version, request: GenerateRequest) -> dict[str, Path]:
    """Refuses pictures this version cannot use. Returns the frames under the names mlx-serve gives them."""
    named = {"first_frame_image": request.first_frame, "last_frame_image": request.last_frame}
    frames = {field: path for field, path in named.items() if path}
    if version.id in FRAME_VERSIONS:
        if request.references:
            raise InvalidRequest(f"{version.name} takes a start and an end frame, not reference images")
        # The prompt may call the frames <Picture 1> and <Picture 2>.
        check_inputs(dataclasses.replace(request, references=tuple(frames.values())), len(named))
    else:
        if frames:
            raise InvalidRequest(f"{version.name} takes reference images, not a start or end frame")
        check_inputs(request, MAX_REFERENCES)
    return frames


def _as_png(source: Path, target: Path, fill: tuple[int, int] | None = None) -> Path:
    """The engine reads PNG and JPEG but not WebP, so every picture becomes a PNG.

    A frame is also cropped around its middle to `fill`, the shape of the video, so that it is not stretched.
    """
    with Image.open(source) as image:
        picture = image.convert("RGB")
    if fill:
        picture = ImageOps.fit(picture, fill, Image.Resampling.LANCZOS)
    picture.save(target, format="PNG", compress_level=1)
    return target

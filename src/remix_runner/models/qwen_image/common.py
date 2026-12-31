"""What both backends share: checking a request, and running the stage that makes the image."""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from ...errors import InvalidRequest
from ...logs import event
from ...protocol import Stage
from ..base import GenerateRequest, GenerateResult, Progress, ProgressCallback
from ..minimax_h3_image.common import check_inputs, save
from ..minimax_h3_image.manifest import render_size
from ..stages import keep_awake, run_stage, work_folder
from .manifest import MAX_REFERENCES, MAX_SIDE


def check_request(request: GenerateRequest) -> None:
    check_inputs(request, MAX_REFERENCES)
    if not all(256 <= side <= MAX_SIDE for side in render_size(request.width, request.height)):
        raise InvalidRequest(f"Each side must be from 256 to {MAX_SIDE} pixels")


def own_prompt(prompt: str) -> str:
    """Remix Studio's name for a reference, in the form this model was trained on."""
    return re.sub(r"<Picture (\d+)>", r"<image\1>", prompt)


def stall_seconds(request: GenerateRequest) -> float:
    """Only whole steps are reported. They get slower with the size and with every reference."""
    size = request.width * request.height / 1024**2
    return request.stall_seconds * max(1.0, size) * (1 + len(request.references) / 2)


def make_image(
    request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event,
    *, stage: str, env: Callable[[Path], dict[str, str]], job: Callable[[Path], dict],
) -> GenerateResult:
    """Make one checked image in the module `stage`. `job` prepares what it needs beside the request itself."""
    began: list[tuple[Stage, float]] = []
    width, height = render_size(request.width, request.height)
    prompt = own_prompt(request.prompt)

    def on_message(message: dict) -> None:
        if stage := message.get("stage"):
            if not began or began[-1][0] != stage:
                began.append((stage, time.monotonic()))
            progress(Progress(stage, message.get("step"), message.get("total")))
        for name in ("peak_memory", "peak_gpu"):
            if peak := message.get(f"{name}_bytes"):
                event("image finished", **{f"{name}_gb": round(peak / 1e9, 2)})

    with work_folder() as work, keep_awake():
        (work / "request.json").write_text(json.dumps({
            "prompt": prompt, "width": width, "height": height, "seed": request.seed, **job(work),
        }))
        run_stage(
            [sys.executable, "-P", "-m", stage, str(work)],
            name="image", env=env(work), cancel=cancel, stall_seconds=stall_seconds(request),
            on_message=on_message, redact=(request.prompt, prompt),
        )
        ends = [at for _, at in began[1:]] + [time.monotonic()]
        save(work / "image.png", request)
    seconds: dict[Stage, float] = {}
    for (name, at), end in zip(began, ends, strict=True):
        seconds[name] = round(seconds.get(name, 0) + end - at, 1)
    return GenerateResult(request.output, request.width, request.height, request.seed, seconds)

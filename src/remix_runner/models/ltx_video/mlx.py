"""Apple Silicon backend. Runs mlx-serve for one job, as MiniMax H3 Video does."""

from __future__ import annotations

import threading
from pathlib import Path

from ...errors import ModelNotReady
from ..base import GenerateRequest, GenerateResult, ProgressCallback, Version
from ..minimax_h3_video import mlx as engine
from ..minimax_h3_video.pictures import check_frames
from .manifest import DURATIONS, STEPS, check_clip, check_steps, frames_to_render, stall_seconds

check_machine = engine.check_machine


def generate(
    version: Version, files: Path, request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event
) -> GenerateResult:
    ffmpeg = engine.find_ffmpeg()
    if not ffmpeg:
        raise ModelNotReady("ffmpeg is not installed. Run: brew install ffmpeg")
    frames = check_frames(version, request)
    check_steps(request.steps)
    duration = request.duration or DURATIONS[0]
    check_clip(request.width, request.height, duration)
    body = {"num_frames": frames_to_render(duration), "steps": STEPS}
    if any(item.path == "vae_diffusion_decoder.safetensors" for item in version.files):
        body["decoder"] = "diffusion"  # LTX's own decoder: sharper. Only the 8-bit model comes with it.
    return engine.run_engine(
        version, files, request, progress, cancel, ffmpeg=ffmpeg, frames=frames, duration=duration, body=body,
        stall_seconds=stall_seconds(request, duration),
    )

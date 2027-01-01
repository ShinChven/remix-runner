"""Apple Silicon backend. Runs mflux for one image, in a process of its own, so that ending it frees the GPU."""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import threading
import time
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from ...errors import GenerationFailed, InvalidRequest, ModelNotReady
from ...logs import event
from ...protocol import Hardware, Stage
from ..base import GenerateRequest, GenerateResult, Progress, ProgressCallback, Version
from ..stages import keep_awake, run_stage, work_folder
from .manifest import plan

LIBRARY, LIBRARY_VERSION = "mflux", "0.25.0"
INSTALL = "In the runner's folder, run: uv tool install --python 3.12 --editable '.[mlx,upscale]'"
# How far, in pixels, the colours of a picture reach into its transparent parts.
BLEED = 8


def check_machine(version: Version, hardware: Hardware) -> list[str]:
    if hardware.platform != version.platform:
        return [f"It needs {version.platform}, but this machine is {hardware.platform}"]
    problems = []
    if hardware.memory_gb < version.min_memory_gb:
        problems.append(f"It needs {version.min_memory_gb} GB of memory, but this machine has {hardware.memory_gb} GB")
    if problem := library_problem():
        problems.append(problem)
    return problems


def library_problem() -> str | None:
    try:
        found = importlib.metadata.version(LIBRARY)
    except importlib.metadata.PackageNotFoundError:
        return f"{LIBRARY} is not installed. {INSTALL}"
    if found != LIBRARY_VERSION:
        return f"It needs {LIBRARY} {LIBRARY_VERSION}, but {found} is installed. {INSTALL}"
    return None


def stage_environment(work: Path) -> dict[str, str]:
    # The library reads variables that change how it renders, and keeps caches in the home folder.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("MFLUX_", "MLX_", "HF_", "PYTHON"))}
    return {**env, "HOME": str(work), "HF_HUB_OFFLINE": "1"}


def generate(
    version: Version, files: Path, request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event
) -> GenerateResult:
    if problem := library_problem():
        raise ModelNotReady(problem)
    if len(request.references) != 1 or request.scale is None:
        raise InvalidRequest(f"{version.name} enlarges one image at a time")
    source = request.references[0]
    size, passes = plan(source, request.scale)
    began: list[tuple[Stage, float]] = []

    def on_message(message: dict) -> None:
        if stage := message.get("stage"):
            began.append((stage, time.monotonic()))
            progress(Progress(stage, message.get("step"), message.get("total")))
        if peak := message.get("peak_gpu_bytes"):
            event("image finished", peak_gpu_gb=round(peak / 1e9, 2))

    with work_folder() as work, keep_awake():
        profile, alpha = prepare(source, work / "input.png")
        (work / "request.json").write_text(json.dumps({
            "models": str(files), "seed": request.seed,
            "passes": [step.to_json() for step in passes],
        }))
        run_stage(
            [sys.executable, "-P", "-m", f"{__package__}.stage", str(work)],
            name="upscale", env=stage_environment(work), cancel=cancel, stall_seconds=request.stall_seconds,
            on_message=on_message,
        )
        ends = [at for _, at in began[1:]] + [time.monotonic()]
        save(work / "image.png", request.output, size, profile, alpha)
    seconds: dict[Stage, float] = {}
    for (stage, at), end in zip(began, ends, strict=True):
        seconds[stage] = round(seconds.get(stage, 0) + end - at, 1)
    return GenerateResult(request.output, *size, request.seed, seconds)


def prepare(source: Path, target: Path) -> tuple[bytes | None, Image.Image | None]:
    """Write the picture as the model takes it: upright and opaque. Returns its colour profile and transparency."""
    try:
        with Image.open(source, formats=("PNG", "JPEG", "WEBP")) as opened:
            image = ImageOps.exif_transpose(opened)
            # The profile of a CMYK or grayscale picture does not describe the RGB one made from it.
            profile = image.info.get("icc_profile") if image.mode in ("RGB", "RGBA", "P") else None
            alpha = image.convert("RGBA").getchannel("A") if image.has_transparency_data else None
            opaque = hide_transparency(image, alpha) if alpha else image.convert("RGB")
            opaque.save(target, format="PNG")
    except (OSError, SyntaxError, ValueError) as error:
        raise InvalidRequest("The image is damaged and cannot be read") from error
    return profile, alpha


def hide_transparency(image: Image.Image, alpha: Image.Image) -> Image.Image:
    """Let the visible colours run into the transparent parts. What is hidden there is often black, and would leave a
    dark line around the picture."""
    around = image.convert("RGBA").convert("RGBa").filter(ImageFilter.GaussianBlur(BLEED)).convert("RGBA")
    return Image.composite(image.convert("RGBA").convert("RGB"), around.convert("RGB"), alpha)


def save(
    rendered: Path, output: Path, size: tuple[int, int], profile: bytes | None, alpha: Image.Image | None
) -> None:
    """Put back what the model does not handle, and never leave a half-written result."""
    partial = output.with_name(f".{output.name}.part")
    try:
        with Image.open(rendered) as image:
            if image.size != size:
                raise GenerationFailed(f"The result is {image.width}x{image.height}, not {size[0]}x{size[1]}")
            result = image.convert("RGB")
        if alpha:
            result.putalpha(alpha.resize(size, Image.Resampling.LANCZOS))
        result.save(partial, format="PNG", icc_profile=profile)
        partial.replace(output)
    except OSError as error:
        raise GenerationFailed(f"Could not save the image: {error}") from error
    finally:
        partial.unlink(missing_ok=True)

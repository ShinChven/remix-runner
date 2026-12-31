"""NVIDIA backend. Runs DiffSynth-Studio in a process of its own, so that ending it frees the GPU.

None of these versions has run on a real GPU yet, so all are marked experimental and their limits are estimates.
"""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ...errors import GenerationFailed, InvalidRequest, ModelNotReady
from ...hardware import Gpu, detect, nvidia_gpu
from ...logs import event
from ...lora_files import time_width, write_copies, write_copy
from ...protocol import Hardware, Stage
from ..base import GenerateRequest, GenerateResult, Progress, ProgressCallback, Version
from ..minimax_h3_image.cuda import stage_environment
from ..stages import run_stage, work_folder
from .manifest import DURATIONS, FPS, frames_to_render, takes_frames
from .pictures import as_png, check_pictures

LIBRARY, LIBRARY_VERSION = "diffsynth", "2.2.5"
INSTALL = "Run: uv sync --extra cuda"
# The Turbo LoRAs were trained for these step counts, at this video shift. The first is the default.
STEPS = (8, 4)
FLOW_SHIFT = 6.0


@dataclass(frozen=True)
class Precision:
    # The smallest card, as nvidia-smi counts it: an "8 GB" card reports a little under or over 8.
    min_gpu_gb: float
    # The oldest compute capability: 7.5 is Turing (T4, RTX 20), 8.0 is Ampere (A100, RTX 30).
    min_compute: tuple[int, int]
    # The packages it uses beside the library, such as what reads the packed weights.
    needs: tuple[str, ...]


PRECISIONS = {
    "nf4": Precision(7.5, (7, 5), ("bitsandbytes",)),
    "fp8": Precision(11, (7, 5), ("comfy-kitchen",)),
    "int8": Precision(11, (8, 0), ("comfy-kitchen",)),
    "int8-full": Precision(15, (8, 0), ("comfy-kitchen",)),
    "bf16": Precision(22, (7, 5), ("comfy-kitchen",)),
}


def precision_of(version: Version) -> str:
    return version.id.removeprefix("frames-").removesuffix("-cuda")


def library_problem(precision: Precision) -> str | None:
    try:
        found = importlib.metadata.version(LIBRARY)
        for package in precision.needs:
            importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError as error:
        return f"{error.name} is not installed. {INSTALL}"
    if found != LIBRARY_VERSION:
        return f"It needs {LIBRARY} {LIBRARY_VERSION}, but {found} is installed. {INSTALL}"
    return None


def check_machine(version: Version, hardware: Hardware) -> list[str]:
    return machine_problems(version, hardware, PRECISIONS[precision_of(version)])


def machine_problems(version: Version, hardware: Hardware, precision: Precision) -> list[str]:
    if hardware.platform != version.platform:
        return [f"It needs {version.platform} with an NVIDIA GPU, but this machine is {hardware.platform}"]
    gpu = nvidia_gpu()
    if gpu is None:
        return ["It needs an NVIDIA GPU, but nvidia-smi found none"]
    problems = []
    if gpu.compute < precision.min_compute:
        needed, has = (".".join(map(str, compute)) for compute in (precision.min_compute, gpu.compute))
        problems.append(f"It needs a GPU with compute capability {needed} or newer, but the {gpu.name} has {has}")
    if gpu.memory_gb < precision.min_gpu_gb:
        problems.append(
            f"It needs a GPU with about {precision.min_gpu_gb:.0f} GB of memory or more, "
            f"but the {gpu.name} has {gpu.memory_gb:.0f} GB"
        )
    if hardware.memory_gb < version.min_memory_gb:
        problems.append(
            f"It needs {version.min_memory_gb} GB of system memory, but this machine has {hardware.memory_gb} GB"
        )
    if problem := library_problem(precision):
        problems.append(problem)
    return problems


def model_paths(version: Version, files: Path) -> dict:
    """The files of a version, by what the library does with them."""
    paths = [item.path for item in version.files]
    weights = [path for path in paths if path.endswith(".safetensors") and "_turbo_" not in path]
    turbo = {int(path.split("_turbo_")[1].split("step")[0]): path for path in paths if "_turbo_" in path}
    processor = next(path for path in paths if path.endswith("/processor/tokenizer.json"))

    def of(*words: str) -> str:
        return str(files / next(path for path in weights if any(word in path for word in words)))

    return {
        "dit": of("diffusion_models/", "-pruned-"),
        "text": of("text"),
        "video_vae": of("video_vae"),
        "audio_vae": of("audio_vae"),
        "turbo": {steps: str(files / path) for steps, path in turbo.items()},
        "processor": str((files / processor).parent),
    }


def memory_plan(paths: dict, gpu_memory_gb: float, memory_gb: int, frames: bool) -> dict:
    """Where the parts wait until the GPU needs them: "memory" or "disk", and how much of the GPU to fill."""
    size = sum(Path(paths[part]).stat().st_size for part in ("dit", "text", "video_vae", "audio_vae")) / 1024**3
    return {
        "text_encoder": "memory" if memory_gb >= size + 8 else "disk",
        # Left free for the work itself, as in the library's recipes. References need more.
        "gpu_limit_gb": round(gpu_memory_gb - (2 if frames else 5), 1),
    }


def stall_seconds(request: GenerateRequest, duration: int) -> float:
    """Loading, one step, or decoding a large clip on a small card can take very long."""
    size = request.width * request.height * frames_to_render(duration) / (640 * 352 * 124)
    return request.stall_seconds * max(1.0, size)


def generate(
    version: Version, files: Path, request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event
) -> GenerateResult:
    precision = PRECISIONS[precision_of(version)]
    if problem := library_problem(precision):
        raise ModelNotReady(problem)
    frames = check_pictures(version, request)
    duration, steps = request.duration or DURATIONS[0], request.steps or STEPS[0]
    if steps not in STEPS:
        raise InvalidRequest(f"The model makes a clip in {' or '.join(map(str, sorted(STEPS)))} steps, not {steps}")
    gpu = nvidia_gpu()
    if gpu is None:
        raise ModelNotReady("The NVIDIA GPU is gone: nvidia-smi found none")
    paths = model_paths(version, files)
    turbo = paths.pop("turbo")[steps]

    def job(work: Path) -> dict:
        return {
            "loras": [turbo_copy(version, Path(turbo), work, cancel),
                      *write_copies(version, request.loras, work, cancel)],
            "num_frames": frames_to_render(duration), "duration": duration, "fps": FPS, "steps": steps,
            "flow_shift": FLOW_SHIFT, "paths": paths, "keyframes": keyframes(frames, request, work),
            "references": [str(as_png(path, work / f"reference-{number}.png"))
                           for number, path in enumerate(request.references, 1)],
            "plan": memory_plan(paths, gpu.memory_gb, detect().memory_gb, takes_frames(version.id)),
        }

    return run_gpu(request, progress, cancel, gpu, stage=f"{__package__}.cuda_stage", job=job,
                   stall_seconds=stall_seconds(request, duration))


def turbo_copy(version: Version, turbo: Path, work: Path, cancel: threading.Event) -> dict:
    """The Turbo LoRA in the form the library reads right.

    The library ignores the strength in the file's notes. It also joins the separate q, k and v layers for MiniMax's own
    model files, which hold them in another order than the files used here, and would mix them up without a word.
    """
    path = work / "turbo.safetensors"
    layers = write_copy(turbo, path, version.lora_base, time_width(version), complete=True, cancel=cancel)
    return {"path": str(path), "strength": 1.0, "layers": layers}


def keyframes(frames: dict[str, Path], request: GenerateRequest, work: Path) -> list[tuple[int, str]]:
    """The start and end frame as (frame number, PNG in the shape of the video)."""
    return [
        (index, str(as_png(frames[field], work / f"{field}.png", (request.width, request.height))))
        for index, field in ((0, "first_frame_image"), (-1, "last_frame_image")) if field in frames
    ]


def run_gpu(
    request: GenerateRequest, progress: ProgressCallback, cancel: threading.Event, gpu: Gpu,
    *, stage: str, job: Callable[[Path], dict], stall_seconds: float,
) -> GenerateResult:
    """Make one checked clip in the module `stage`. `job` prepares what it needs beside the request itself."""
    began: list[tuple[Stage, float]] = []

    def on_message(message: dict) -> None:
        if stage := message.get("stage"):
            if not began or began[-1][0] != stage:
                began.append((stage, time.monotonic()))
            progress(Progress(stage, message.get("step"), message.get("total")))
        if "peak_gpu_bytes" in message:
            event("video finished", peak_gpu_gb=round(message["peak_gpu_bytes"] / 1e9, 2))

    with work_folder() as work:
        (work / "request.json").write_text(json.dumps({
            "prompt": request.prompt, "width": request.width, "height": request.height, "seed": request.seed,
            **job(work),
        }))
        run_stage(
            [sys.executable, "-P", "-m", stage, str(work)],
            name="GPU", env=stage_environment(gpu), cancel=cancel,
            stall_seconds=stall_seconds, on_message=on_message, redact=(request.prompt,),
        )
        ends = [at for _, at in began[1:]] + [time.monotonic()]
        partial = request.output.with_name(f".{request.output.name}.part")
        try:
            shutil.copyfile(work / "video.mp4", partial)
            partial.replace(request.output)
        except OSError as error:
            raise GenerationFailed(f"Could not save the video: {error}") from error
        finally:
            partial.unlink(missing_ok=True)
    seconds = {stage: round(end - at, 1) for (stage, at), end in zip(began, ends, strict=True)}
    return GenerateResult(request.output, request.width, request.height, request.seed, seconds)

"""What this machine is."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from dataclasses import dataclass

from .protocol import Hardware


@dataclass(frozen=True)
class Gpu:
    id: str
    name: str
    memory_gb: float
    compute: tuple[int, int]


def on_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ


def nvidia_gpu() -> Gpu | None:
    """The first NVIDIA GPU, or the first of CUDA_VISIBLE_DEVICES when that is set."""
    chosen = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    try:
        found = subprocess.run(
            ["nvidia-smi", f"--id={chosen}", "--query-gpu=uuid,name,memory.total,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        )
        id, name, megabytes, compute = (part.strip() for part in found.stdout.splitlines()[0].split(","))
        major, minor = compute.split(".")
        return Gpu(id, name, int(megabytes) / 1024, (int(major), int(minor)))
    except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
        return None


def detect() -> Hardware:
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    device = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        found = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        device = found.stdout.strip() or device
    elif gpu := nvidia_gpu():
        device = gpu.name
    system = {"darwin": "macos"}.get(sys.platform, sys.platform)
    return Hardware(
        platform=f"{system}-{platform.machine()}", device=device, memory_gb=round(memory / 1024**3)
    )

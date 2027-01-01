"""What every model must provide: its versions, its manifest, a readiness check and generate()."""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ..errors import InvalidRequest
from ..protocol import Hardware, ModelManifest, Stage


@dataclass(frozen=True)
class ModelFile:
    path: str
    bytes: int
    sha256: str
    sources: dict[str, str]

    def __post_init__(self):
        parts = PurePosixPath(self.path)
        if parts.is_absolute() or ".." in parts.parts:
            raise ValueError(f"Unsafe model file path: {self.path}")


@dataclass(frozen=True)
class Version:
    model_id: str
    id: str
    name: str
    backend: str
    revision: str
    platform: str
    min_memory_gb: int
    experimental: bool
    files: tuple[ModelFile, ...]
    # The weights its LoRAs must be made for: a key of lora_files.BASES. None when it takes no LoRAs.
    lora_base: str | None = None
    # Whether H3's time layers were shrunk. LoRA layers for the full ones do not fit it.
    pruned: bool = False

    @property
    def key(self) -> str:
        return f"{self.model_id}@{self.id}"

    @property
    def total_bytes(self) -> int:
        return sum(f.bytes for f in self.files)


def load_versions(model_id: str, path: Path) -> dict[str, Version]:
    """Read a versions.json catalogue. Files shared between versions are listed once."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    files = {name: ModelFile(**entry) for name, entry in raw["files"].items()}
    return {
        version_id: Version(
            model_id=model_id, id=version_id, **{**entry, "files": tuple(files[n] for n in entry["files"])}
        )
        for version_id, entry in raw["versions"].items()
    }


@dataclass(frozen=True)
class LoraUse:
    """A LoRA for one job. `path` is the user's own file, which must not be changed."""

    path: Path
    strength: float
    name: str


@dataclass(frozen=True)
class GenerateRequest:
    prompt: str
    width: int
    height: int
    seed: int
    output: Path
    # In prompt order: the first is <Picture 1>.
    references: tuple[Path, ...] = ()
    # Pictures the video starts and ends on.
    first_frame: Path | None = None
    last_frame: Path | None = None
    stall_seconds: float = 1800
    # Length of a video. None for an image.
    duration: int | None = None
    # Steps to render in. None for the model's own choice.
    steps: int | None = None
    # At most loras.MAX_LORAS, all made for the version's `lora_base`.
    loras: tuple[LoraUse, ...] = ()
    # How far to enlarge the only reference, as the manifest offers it: "4x" or "4K". None for other models.
    scale: str | None = None


@dataclass(frozen=True)
class Progress:
    stage: Stage
    step: int | None = None
    total: int | None = None


@dataclass(frozen=True)
class GenerateResult:
    path: Path
    width: int
    height: int
    seed: int
    stage_seconds: dict[Stage, float] = field(default_factory=dict)


ProgressCallback = Callable[[Progress], None]


class Model(ABC):
    id: str
    versions: dict[str, Version]

    @abstractmethod
    def manifest(self, version: Version, *, small_images: bool = False) -> ModelManifest:
        """What this version offers, as sent to the server. `small_images` adds a size for quick tests."""

    @abstractmethod
    def check_machine(self, version: Version, hardware: Hardware) -> list[str]:
        """Reasons this version cannot run here. Empty when it can."""

    @abstractmethod
    def output_size(self, aspect_ratio: str, size: str) -> tuple[int, int]:
        """Final width and height in pixels. `size` is a quality for images and a resolution for videos.

        Raises InvalidRequest for an unknown choice.
        """

    @abstractmethod
    def generate(
        self,
        version: Version,
        files: Path,
        request: GenerateRequest,
        progress: ProgressCallback,
        cancel: threading.Event,
    ) -> GenerateResult:
        """Render one image or video into request.output. Raises Cancelled soon after `cancel` is set."""


class Upscaler(Model):
    """A model that enlarges one file. Its size follows from that file, and its manifest has the task "upscale"."""

    def output_size(self, aspect_ratio, size):
        raise InvalidRequest("The size of an enlarged file follows from the file, not from an aspect ratio")

    @abstractmethod
    def upscaled_size(self, source: Path, scale: str) -> tuple[int, int]:
        """Final width and height in pixels. Raises InvalidRequest for a file it cannot enlarge that much."""

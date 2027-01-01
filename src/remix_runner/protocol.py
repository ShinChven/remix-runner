"""Message formats shared with the Remix Studio server (docs/design/PLAN.md, sections 4 and 6).

The server follows the same formats. JSON uses camelCase names, Python uses snake_case.

- Messages this runner sends, and the parts of a task that decide what gets rendered, refuse
  unknown fields: guessing could produce the wrong result.
- Server envelopes ignore unknown fields, so the server can add some without breaking runners.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel

PROTOCOL_VERSION = 1

MediaType = Literal["image", "video", "audio"]
OutputType = Literal["image", "video"]
InputRole = Literal["reference", "first_frame", "last_frame"]
Stage = Literal["inputs", "text", "references", "denoise", "decode", "upload"]

Name = Annotated[str, Field(min_length=1, max_length=200)]
Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,99}$")]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Seed = Annotated[int, Field(ge=0, le=2**32 - 1)]
# Below 0 a LoRA works the other way round, which some are made for.
Strength = Annotated[float, Field(ge=-4, le=4, allow_inf_nan=False)]


class Strict(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, extra="forbid", frozen=True
    )

    def to_json(self) -> dict:
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


class Envelope(Strict):
    model_config = ConfigDict(extra="ignore")


# Section 4: going online


class Hardware(Strict):
    platform: Name
    device: Name
    memory_gb: int = Field(ge=1)


class ModelOptions(Strict):
    """The same names as Remix Studio's ModelConfig.options."""

    aspect_ratios: list[Name] = []
    qualities: list[Name] = []
    supports_reference_images: bool = False
    resolutions: list[Name] | None = None
    durations: list[int] | None = None


class MediaLimit(Strict):
    max_files: int = Field(ge=1)
    roles: list[InputRole] = Field(min_length=1)
    min_seconds: float | None = None
    max_seconds: float | None = None
    max_total_seconds: float | None = None


class InputLimits(Strict):
    """A media type that is not listed is not accepted."""

    max_files: int = Field(ge=0)
    image: MediaLimit | None = None
    video: MediaLimit | None = None
    audio: MediaLimit | None = None


class LoraOffer(Strict):
    """A LoRA this runner has for a model."""

    # The SHA-256 of the file, so that runners with the same file offer the same LoRA.
    key: Sha256
    name: Name
    strength: Strength
    trigger: Annotated[str, Field(max_length=1000)] | None = None
    # Part of it does not fit this version, and is left out.
    partial: bool = False


class LoraSupport(Strict):
    max: int = Field(ge=1)
    items: list[LoraOffer] = []


class ModelManifest(Strict):
    id: Slug
    name: Name
    category: Literal["image", "video"]
    version: Slug
    revision: Name
    backend: Literal["mlx", "cuda"]
    options: ModelOptions
    input_limits: InputLimits
    outputs: list[OutputType] = Field(min_length=1)
    # "upscale": enlarges one file. It takes no prompt, and its qualities (images) or resolutions (videos)
    # are scales such as "4x", or a size to reach such as "4K". None for a model that makes something from a prompt.
    task: Literal["upscale"] | None = None
    # None when the version takes no LoRAs.
    loras: LoraSupport | None = None


class SessionRequest(Strict):
    """Body of POST /sessions."""

    protocol: Literal[1] = PROTOCOL_VERSION
    installation_id: Name
    runner_version: Name
    hardware: Hardware
    slots: int = Field(default=1, ge=1)
    models: list[ModelManifest]


class Timings(Envelope):
    """Set by the admin; sent when a runner goes online and with each heartbeat reply."""

    heartbeat_seconds: int = Field(default=20, ge=5, le=60)
    lease_seconds: int = Field(default=90, ge=30, le=600)
    claim_wait_seconds: int = Field(default=25, ge=5, le=50)

    @model_validator(mode="after")
    def lease_covers_three_heartbeats(self) -> Self:
        if self.lease_seconds < 3 * self.heartbeat_seconds:
            raise ValueError("the lease must last at least 3 heartbeats")
        return self


class SessionReply(Envelope):
    session_id: Name
    timings: Timings
    # Why this runner gets no work, for its owner to read.
    notice: str | None = None


class HeldTask(Strict):
    id: Name
    attempt: int = Field(ge=1)


class HeartbeatRequest(Strict):
    """Body of POST /sessions/:id/heartbeat. Extends the lease of every task listed."""

    tasks: list[HeldTask] = []


class HeartbeatReply(Envelope):
    timings: Timings
    cancelled: list[HeldTask] = []
    notice: str | None = None


# Section 6: tasks


class TaskInput(Strict):
    index: int = Field(ge=0)
    type: MediaType
    role: InputRole
    mime_type: Name
    bytes: int = Field(ge=1)
    sha256: Sha256
    duration_seconds: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def media_has_duration(self) -> Self:
        if self.type != "image" and self.duration_seconds is None:
            raise ValueError(f"{self.type} inputs must give durationSeconds")
        return self


class TaskLora(Strict):
    key: Sha256
    strength: Strength


class TaskOptions(Strict):
    aspect_ratio: Name | None = None
    quality: Name | None = None
    resolution: Name | None = None
    duration: int | None = Field(default=None, ge=1)
    seed: Seed | None = None
    # Here and not beside `prompt`, because a runner too old for LoRAs refuses unknown options.
    loras: list[TaskLora] = []


class TaskOutput(Strict):
    type: OutputType


class Task(Envelope):
    """Reply to POST /tasks/claim."""

    id: Name
    attempt: int = Field(ge=1)
    model: Slug
    version: Slug
    # Empty for a model that enlarges.
    prompt: str
    options: TaskOptions
    inputs: list[TaskInput] = []
    output: TaskOutput

    @model_validator(mode="after")
    def inputs_are_in_order(self) -> Self:
        if [item.index for item in self.inputs] != list(range(len(self.inputs))):
            raise ValueError("inputs must be numbered 0, 1, 2, ... in order")
        return self


class InputLink(Envelope):
    """Reply to GET /tasks/:id/inputs/:n when the server answers with a signed link."""

    url: str
    expires_at: str


class ProgressEvent(Strict):
    kind: Literal["progress"] = "progress"
    seq: int = Field(ge=1)
    time: str
    stage: Stage
    step: int | None = Field(default=None, ge=0)
    total: int | None = Field(default=None, ge=1)
    cached: bool | None = None


class LogEvent(Strict):
    kind: Literal["log"] = "log"
    seq: int = Field(ge=1)
    time: str
    level: Literal["info", "warning", "error"]
    message: str = Field(max_length=2000)


class EventsRequest(Strict):
    """Body of POST /tasks/:id/events. Sequence numbers let the server drop duplicates."""

    attempt: int = Field(ge=1)
    events: list[Annotated[ProgressEvent | LogEvent, Field(discriminator="kind")]]


class CompleteRequest(Strict):
    """Body of POST /tasks/:id/complete."""

    attempt: int = Field(ge=1)
    seed: Seed
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    stage_seconds: dict[Stage, float]


class FailRequest(Strict):
    """Body of POST /tasks/:id/fail."""

    attempt: int = Field(ge=1)
    code: Slug
    message: str = Field(max_length=2000)
    retryable: bool

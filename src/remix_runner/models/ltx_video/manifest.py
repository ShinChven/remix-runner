"""Options, output sizes and clip lengths for LTX-2.5 Video."""

from __future__ import annotations

from ...errors import InvalidRequest
from ...protocol import InputLimits, MediaLimit, ModelManifest, ModelOptions
from ..base import GenerateRequest, Version
from ..minimax_h3_video.manifest import ASPECT_RATIOS, MAX_CLIP_BYTES

FPS = 24
# The model needs 32. Large clips on NVIDIA start at half size, so both halves have to fit it too.
GRID = 64
# The first of each is the default. Names give the short side, which the grid moves a little.
RESOLUTIONS = ("720p", "360p", "480p", "1080p", "1440p")
DURATIONS = (5, *(seconds for seconds in range(1, 21) if seconds != 5))
# The distilled model has one fixed schedule.
STEPS = 8


def output_size(aspect_ratio: str, resolution: str) -> tuple[int, int]:
    if aspect_ratio not in ASPECT_RATIOS:
        raise InvalidRequest(f"Unknown aspect ratio '{aspect_ratio}'. Use {', '.join(ASPECT_RATIOS)}")
    if resolution not in RESOLUTIONS:
        raise InvalidRequest(f"Unknown resolution '{resolution}'. Use {', '.join(RESOLUTIONS)}")
    across, down = map(int, aspect_ratio.split(":"))
    short = round(int(resolution.removesuffix("p")) / GRID) * GRID
    # From the rounded side, so that small sizes keep their shape.
    long = round(short * max(across, down) / min(across, down) / GRID) * GRID
    return (long, short) if across >= down else (short, long)


def frames_to_render(seconds: int) -> int:
    """The model only makes 8n + 1 frames. This is the smallest such number that covers the clip."""
    return -(-(seconds * FPS - 1) // 8) * 8 + 1


def check_steps(steps: int | None) -> None:
    if steps not in (None, STEPS):
        raise InvalidRequest(f"The model always makes a clip in {STEPS} steps, not {steps}")


def check_clip(width: int, height: int, seconds: int) -> None:
    """Refuse at once what mlx-serve would refuse, and say what does fit."""
    def fits(length: int) -> bool:
        return width * height * 3 * frames_to_render(length) <= MAX_CLIP_BYTES

    if not fits(seconds):
        longest = max((length for length in DURATIONS if fits(length)), default=0)
        raise InvalidRequest(f"mlx-serve cannot return {seconds} seconds at {width}x{height}. "
                             f"The longest clip at this size is {longest} seconds")


def stall_seconds(request: GenerateRequest, duration: int) -> float:
    """Only whole steps are reported, and a step of a large clip can take very long."""
    size = request.width * request.height * frames_to_render(duration) / (640 * 384 * 121)
    return request.stall_seconds * max(1.0, size)


def build(version: Version) -> ModelManifest:
    return ModelManifest(
        id=version.model_id,
        name=f"{version.name}, experimental" if version.experimental else version.name,
        category="video",
        version=version.id,
        revision=version.revision,
        backend=version.backend,
        options=ModelOptions(
            aspect_ratios=list(ASPECT_RATIOS), resolutions=list(RESOLUTIONS), durations=list(DURATIONS),
            supports_reference_images=True,  # Remix Studio lets pictures be attached. Their roles are below.
        ),
        input_limits=InputLimits(
            max_files=2, image=MediaLimit(max_files=2, roles=["first_frame", "last_frame"])
        ),
        outputs=["video"],
    )

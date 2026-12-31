"""Options, output sizes and clip lengths for MiniMax H3 Video."""

from __future__ import annotations

from ...errors import InvalidRequest
from ...protocol import InputLimits, MediaLimit, ModelManifest, ModelOptions
from ..base import Version

MAX_REFERENCES = 9
FPS = 24

GRID = 32
# mlx-serve sends the frames uncompressed, and refuses a clip above this.
MAX_CLIP_BYTES = 768 * 1024 * 1024

ASPECT_RATIOS = (
    "16:9", "9:16", "1:1", "5:4", "4:5", "4:3", "3:4", "3:2", "2:3", "2:1", "1:2", "21:9", "9:21", "3:1", "1:3",
)
# The first of each is the default. 768p is the size the model is made for. Names give the short side.
RESOLUTIONS = ("768p", "360p", "480p", "540p", "720p", "1080p", "1440p")
DURATIONS = (5, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
# The step counts that Flash, or the Turbo LoRA of a version, was trained for. The first is the default.
STEPS = (6, 4, 8)
REFERENCE_TURBO_STEPS = (8, 4)


def takes_frames(version_id: str) -> bool:
    """Whether the version takes a start and an end frame in place of reference images."""
    return version_id == "flash-frames-int8" or version_id.startswith("frames-")


def steps_on_mac(version_id: str) -> tuple[int, ...]:
    return REFERENCE_TURBO_STEPS if version_id == "int4" else STEPS


def output_size(aspect_ratio: str, resolution: str) -> tuple[int, int]:
    """Both sides are on the model's 32-pixel grid, so the ratios are close but not exact."""
    if aspect_ratio not in ASPECT_RATIOS:
        raise InvalidRequest(f"Unknown aspect ratio '{aspect_ratio}'. Use {', '.join(ASPECT_RATIOS)}")
    if resolution not in RESOLUTIONS:
        raise InvalidRequest(f"Unknown resolution '{resolution}'. Use {', '.join(RESOLUTIONS)}")
    across, down = map(int, aspect_ratio.split(":"))
    side = int(resolution.removesuffix("p"))
    short = round(side / GRID) * GRID
    long = side * max(across, down) // min(across, down) // GRID * GRID
    long = max(long, short)
    return (long, short) if across >= down else (short, long)


def check_clip(width: int, height: int, seconds: int) -> None:
    """Refuse at once what mlx-serve would refuse, and say what does fit."""
    def fits(length: int) -> bool:
        return width * height * 3 * frames_to_render(length) <= MAX_CLIP_BYTES

    if not fits(seconds):
        longest = max((length for length in DURATIONS if fits(length)), default=0)
        raise InvalidRequest(f"mlx-serve cannot return {seconds} seconds at {width}x{height}. "
                             f"The longest clip at this size is {longest} seconds")


def frames_to_render(seconds: int) -> int:
    """The model only makes 17n + 5 frames. This is the smallest such number that covers the clip."""
    return -(-(seconds * FPS - 5) // 17) * 17 + 5


def build(version: Version) -> ModelManifest:
    frames = takes_frames(version.id)
    count, roles = (2, ["first_frame", "last_frame"]) if frames else (MAX_REFERENCES, ["reference"])
    return ModelManifest(
        id=version.model_id,
        name=f"{version.name}, experimental" if version.experimental else version.name,
        category="video",
        version=version.id,
        revision=version.revision,
        backend=version.backend,
        options=ModelOptions(
            aspect_ratios=list(ASPECT_RATIOS), resolutions=list(RESOLUTIONS), durations=list(DURATIONS),
            supports_reference_images=True,
        ),
        input_limits=InputLimits(
            max_files=count, image=MediaLimit(max_files=count, roles=roles)
        ),
        outputs=["video"],
    )

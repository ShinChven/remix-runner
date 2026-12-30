"""Options, output sizes and clip lengths for MiniMax H3 Video."""

from __future__ import annotations

from ...errors import InvalidRequest
from ...protocol import InputLimits, MediaLimit, ModelManifest, ModelOptions
from ..base import Version

MAX_REFERENCES = 9
FPS = 24

# Both sides are on the model's 32-pixel grid, so the ratios are close but not exact.
_LANDSCAPE = {
    "16:9": {"360p": (640, 352), "480p": (832, 480)},
    "4:3": {"360p": (544, 416), "480p": (736, 544)},
    "1:1": {"360p": (480, 480), "480p": (640, 640)},
}
ASPECT_RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1")
RESOLUTIONS = ("360p", "480p")
DURATIONS = (3, 5, 8, 10)


def output_size(aspect_ratio: str, resolution: str) -> tuple[int, int]:
    if aspect_ratio not in ASPECT_RATIOS:
        raise InvalidRequest(f"Unknown aspect ratio '{aspect_ratio}'. Use {', '.join(ASPECT_RATIOS)}")
    if resolution not in RESOLUTIONS:
        raise InvalidRequest(f"Unknown resolution '{resolution}'. Use {', '.join(RESOLUTIONS)}")
    if aspect_ratio in _LANDSCAPE:
        return _LANDSCAPE[aspect_ratio][resolution]
    width, height = _LANDSCAPE[":".join(reversed(aspect_ratio.split(":")))][resolution]
    return height, width


def frames_to_render(seconds: int) -> int:
    """The model only makes 17n + 5 frames. This is the smallest such number that covers the clip."""
    return -(-(seconds * FPS - 5) // 17) * 17 + 5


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
            supports_reference_images=True,
        ),
        input_limits=InputLimits(
            max_files=MAX_REFERENCES, image=MediaLimit(max_files=MAX_REFERENCES, roles=["reference"])
        ),
        outputs=["video"],
    )

"""Options and output sizes for MiniMax-H3-Image."""

from __future__ import annotations

from ...errors import InvalidRequest
from ...protocol import InputLimits, MediaLimit, ModelManifest, ModelOptions
from ..base import Version

MAX_REFERENCES = 16
GRID = 32

# The model takes 1:3 to 3:1, and the Mac library up to 4096 pixels a side. No size here has
# more pixels than 3:2 at 4K, so none needs more memory.
_LANDSCAPE = {
    "1:1": {"0.5K": (512, 512), "2K": (2048, 2048), "4K": (2880, 2880)},
    "5:4": {"0.5K": (560, 448), "2K": (2240, 1792), "4K": (3200, 2560)},
    "4:3": {"0.5K": (592, 444), "2K": (2432, 1824), "4K": (3328, 2496)},
    "3:2": {"0.5K": (624, 416), "2K": (2496, 1664), "4K": (3552, 2368)},
    "16:9": {"0.5K": (672, 378), "2K": (2720, 1530), "4K": (3840, 2160)},
    "2:1": {"0.5K": (704, 352), "2K": (2880, 1440), "4K": (4096, 2048)},
    "21:9": {"0.5K": (784, 336), "2K": (3136, 1344), "4K": (4032, 1728)},
    "3:1": {"0.5K": (864, 288), "2K": (3552, 1184), "4K": (4032, 1344)},
}
ASPECT_RATIOS = (
    "1:1", "5:4", "4:5", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "2:1", "1:2", "21:9", "9:21", "3:1", "1:3",
)
QUALITIES = ("2K", "4K")
# Too small for good pictures, but quick. The server only hears of it when the owner turns it on.
SMALL = "0.5K"


def output_size(aspect_ratio: str, quality: str) -> tuple[int, int]:
    if aspect_ratio not in ASPECT_RATIOS:
        raise InvalidRequest(f"Unknown aspect ratio '{aspect_ratio}'. Use {', '.join(ASPECT_RATIOS)}")
    if quality not in (*QUALITIES, SMALL):
        raise InvalidRequest(f"Unknown quality '{quality}'. Use {', '.join(QUALITIES)}")
    if aspect_ratio in _LANDSCAPE:
        return _LANDSCAPE[aspect_ratio][quality]
    width, height = _LANDSCAPE[":".join(reversed(aspect_ratio.split(":")))][quality]
    return height, width


def render_size(width: int, height: int) -> tuple[int, int]:
    """The smallest size on the model's 32-pixel grid that covers the output."""
    return -(-width // GRID) * GRID, -(-height // GRID) * GRID


def build(version: Version, small_images: bool = False) -> ModelManifest:
    return ModelManifest(
        id=version.model_id,
        # Remix Studio shows this name wherever a model is chosen.
        name=f"{version.name}, experimental" if version.experimental else version.name,
        category="image",
        version=version.id,
        revision=version.revision,
        backend=version.backend,
        options=ModelOptions(
            aspect_ratios=list(ASPECT_RATIOS), qualities=[*QUALITIES, *([SMALL] if small_images else [])],
            supports_reference_images=True,
        ),
        input_limits=InputLimits(
            max_files=MAX_REFERENCES, image=MediaLimit(max_files=MAX_REFERENCES, roles=["reference"])
        ),
        outputs=["image"],
    )

"""Options and output sizes for Qwen-Image-2.1."""

from __future__ import annotations

from ...errors import InvalidRequest
from ...protocol import InputLimits, MediaLimit, ModelManifest, ModelOptions
from ..base import Version

MAX_REFERENCES = 10
# mlx-serve makes no side longer than this. The model itself goes up to 2752.
MAX_SIDE = 2048
# The shapes the model is made for.
_LANDSCAPE = {
    "1:1": {"0.5K": (512, 512), "1K": (1024, 1024), "2K": (2048, 2048)},
    "4:3": {"0.5K": (576, 432), "1K": (1152, 864), "2K": (2048, 1536)},
    "3:2": {"0.5K": (624, 416), "1K": (1248, 832), "2K": (2016, 1344)},
    "16:9": {"0.5K": (672, 378), "1K": (1344, 756), "2K": (2048, 1152)},
}
ASPECT_RATIOS = ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16")
QUALITIES = ("1K", "2K")
# Too small for good pictures, but quick. The server only hears of it when the owner turns it on.
SMALL = "0.5K"
STEPS = 40
# Turbo was made for exactly these amounts of noise. Its Mac files hold them too.
TURBO_SIGMAS = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568)


def is_turbo(version: Version) -> bool:
    return version.id.startswith("turbo-")


def output_size(aspect_ratio: str, quality: str) -> tuple[int, int]:
    if aspect_ratio not in ASPECT_RATIOS:
        raise InvalidRequest(f"Unknown aspect ratio '{aspect_ratio}'. Use {', '.join(ASPECT_RATIOS)}")
    if quality not in (*QUALITIES, SMALL):
        raise InvalidRequest(f"Unknown quality '{quality}'. Use {', '.join(QUALITIES)}")
    if aspect_ratio in _LANDSCAPE:
        return _LANDSCAPE[aspect_ratio][quality]
    width, height = _LANDSCAPE[":".join(reversed(aspect_ratio.split(":")))][quality]
    return height, width


def steps_to_take(version: Version, asked: int | None) -> int:
    if is_turbo(version):
        if asked not in (None, len(TURBO_SIGMAS)):
            raise InvalidRequest(f"{version.name} always works in {len(TURBO_SIGMAS)} steps, not {asked}")
        return len(TURBO_SIGMAS)
    if asked is not None and not 1 <= asked <= 100:
        raise InvalidRequest(f"{version.name} works in 1 to 100 steps, not {asked}")
    return asked or STEPS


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

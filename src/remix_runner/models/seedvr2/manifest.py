"""Scales and output sizes for SeedVR2."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from ...errors import InvalidRequest
from ...protocol import InputLimits, MediaLimit, ModelManifest, ModelOptions
from ..base import Version

# What can be asked for. The first is the default, and 4K fills MAX_PIXELS in the shape of the source.
SCALES = {"4x": 4, "2x": 2}
CHOICES = [*SCALES, "4K"]
# At 2x and less the model tends to sharpen too much, which some softness makes up for.
SOFTNESS = {4: 0.0, 2: 0.25, 1: 0.25}
# The largest result tried so far, 4096x4096. Memory hardly grows with the size, but time does.
MAX_PIXELS = 4096 * 4096
# 4K has to be worth it, and nothing good comes from a tiny picture.
MIN_4K_FACTOR, MAX_4K_FACTOR = 1.1, 16
MIN_SIDE = 64
# Where Pillow keeps the way a camera was held. From 5 on, width and height are swapped.
ORIENTATION = 0x0112


@dataclass(frozen=True)
class Pass:
    """One run of the model."""

    scale: int
    # Bring the picture to this size first.
    resize: tuple[int, int] | None = None

    def to_json(self) -> dict:
        return {**asdict(self), "softness": SOFTNESS[self.scale]}


def upscaled_size(source: Path, scale: str) -> tuple[int, int]:
    return plan(source, scale)[0]


def plan(source: Path, scale: str) -> tuple[tuple[int, int], list[Pass]]:
    """The final size, and how to get there."""
    if scale not in CHOICES:
        raise InvalidRequest(f"Unknown scale {scale}. Use {' or '.join(CHOICES)}")
    try:
        with Image.open(source, formats=("PNG", "JPEG", "WEBP")) as image:
            width, height = image.size
            sideways = image.getexif().get(ORIENTATION, 1) >= 5
            deep = image.mode.startswith(("I", "F"))
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise InvalidRequest("The image is not a readable PNG, JPEG or WebP file") from error
    if sideways:
        width, height = height, width
    if deep:
        raise InvalidRequest("16-bit grayscale images are not supported. Save the image with 8 bits first")
    if min(width, height) < MIN_SIDE:
        raise InvalidRequest(f"The image is too small. Each side needs at least {MIN_SIDE} pixels")
    factor = math.sqrt(MAX_PIXELS / (width * height))
    if scale == "4K":
        return _plan_4k(width, height, factor)
    times = SCALES[scale]
    if times > factor:
        fits = [name for name, known in SCALES.items() if known <= factor]
        fits += ["4K"] if factor >= MIN_4K_FACTOR else []
        raise InvalidRequest(
            f"The image is {width}x{height}, too large to enlarge {scale}: the result can have at most "
            f"{MAX_PIXELS / 1e6:.1f} megapixels. Use {fits[0] if fits else 'a smaller image'}"
        )
    return (width * times, height * times), [Pass(times)]


def _plan_4k(width: int, height: int, factor: float) -> tuple[tuple[int, int], list[Pass]]:
    if factor < MIN_4K_FACTOR:
        raise InvalidRequest(f"The image is {width}x{height}, which is already about 4K or larger")
    if factor > MAX_4K_FACTOR:
        raise InvalidRequest(f"The image is {width}x{height}, too small for 4K. Use 4x")
    # Even sides, so that the second pass can start from exactly half.
    half = (round(width * factor / 2), round(height * factor / 2))
    size = (half[0] * 2, half[1] * 2)
    if factor <= 2:
        return size, [Pass(1, size)]
    # Two smaller steps come out sharper and with more detail than one large one.
    return size, [Pass(4), Pass(2, half)]


def build(version: Version) -> ModelManifest:
    return ModelManifest(
        id=version.model_id,
        # Remix Studio shows this name wherever a model is chosen.
        name=f"{version.name}, experimental" if version.experimental else version.name,
        category="image",
        version=version.id,
        revision=version.revision,
        backend=version.backend,
        options=ModelOptions(qualities=CHOICES, supports_reference_images=True),
        input_limits=InputLimits(max_files=1, image=MediaLimit(max_files=1, roles=["reference"])),
        outputs=["image"],
        task="upscale",
    )

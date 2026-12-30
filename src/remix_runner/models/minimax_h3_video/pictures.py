"""The pictures a video job may bring, checked and prepared the same way for every backend."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from PIL import Image, ImageOps

from ...errors import InvalidRequest
from ..base import GenerateRequest, Version
from ..minimax_h3_image.common import check_inputs
from .manifest import MAX_REFERENCES, takes_frames


def check_pictures(version: Version, request: GenerateRequest) -> dict[str, Path]:
    """Refuses pictures this version cannot use. Returns the frames as first_frame_image and last_frame_image."""
    if takes_frames(version.id):
        return check_frames(version, request)
    if request.first_frame or request.last_frame:
        raise InvalidRequest(f"{version.name} takes reference images, not a start or end frame")
    check_inputs(request, MAX_REFERENCES)
    return {}


def check_frames(version: Version, request: GenerateRequest) -> dict[str, Path]:
    """The same for a version that only takes a start and an end frame."""
    if request.references:
        raise InvalidRequest(f"{version.name} takes a start and an end frame, not reference images")
    named = {"first_frame_image": request.first_frame, "last_frame_image": request.last_frame}
    frames = {field: path for field, path in named.items() if path}
    # The prompt may call the frames <Picture 1> and <Picture 2>.
    check_inputs(dataclasses.replace(request, references=tuple(frames.values())), len(named))
    return frames


def as_png(source: Path, target: Path, fill: tuple[int, int] | None = None) -> Path:
    """mlx-serve reads PNG and JPEG but not WebP, so every picture becomes a PNG.

    A frame is also cropped around its middle to `fill`, the shape of the video, so that it is not stretched.
    """
    with Image.open(source) as image:
        picture = image.convert("RGB")
    if fill:
        picture = ImageOps.fit(picture, fill, Image.Resampling.LANCZOS)
    picture.save(target, format="PNG", compress_level=1)
    return target

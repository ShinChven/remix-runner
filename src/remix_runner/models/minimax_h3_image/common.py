"""What both backends share: checking a request, and saving the result."""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image

from ...errors import GenerationFailed, InvalidRequest
from ..base import GenerateRequest
from .manifest import GRID, MAX_REFERENCES, render_size

STEPS = 6
# The text encoder's pixel budget for one reference, whose short side is scaled to at least 1024.
MAX_REFERENCE_PIXELS = 12_845_056


def check_request(request: GenerateRequest) -> None:
    check_inputs(request, MAX_REFERENCES)
    if not all(256 <= side <= 4096 for side in render_size(request.width, request.height)):
        raise InvalidRequest("Each side must be from 256 to 4096 pixels")


def check_inputs(request: GenerateRequest, max_references: int) -> None:
    """The prompt, seed and references. MiniMax H3 Video has the same rules."""
    if not request.prompt.strip():
        raise InvalidRequest("The prompt is empty")
    if not 0 <= request.seed < 2**32:
        raise InvalidRequest("The seed must be from 0 to 4294967295")
    count = len(request.references)
    if count > max_references:
        raise InvalidRequest(f"Use at most {max_references} reference images, not {count}")
    for number in map(int, re.findall(r"<Picture (\d+)>", request.prompt)):
        if not 1 <= number <= count:
            raise InvalidRequest(f"The prompt mentions <Picture {number}>, but there are {count} reference images")
    for number, path in enumerate(request.references, 1):
        _check_reference(number, path)


def _check_reference(number: int, path: Path) -> None:
    try:
        with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as image:
            image.load()
            size = image.size
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise InvalidRequest(f"Reference image {number} is not a readable PNG, JPEG or WebP file") from error
    if min(size) < GRID:
        raise InvalidRequest(f"Reference image {number} is too small. Each side needs at least {GRID} pixels")
    if max(size) / min(size) * 1024**2 > MAX_REFERENCE_PIXELS:
        raise InvalidRequest(f"Reference image {number} is too long and narrow for this model")


def save(rendered: Path, request: GenerateRequest) -> None:
    """Trim the edges evenly to the requested size, and never leave a half-written result."""
    partial = request.output.with_name(f".{request.output.name}.part")
    try:
        with Image.open(rendered) as image:
            left, top = (image.width - request.width) // 2, (image.height - request.height) // 2
            box = (left, top, left + request.width, top + request.height)
            image.convert("RGB").crop(box).save(partial, format="PNG")
        partial.replace(request.output)
    except OSError as error:
        raise GenerationFailed(f"Could not save the image: {error}") from error
    finally:
        partial.unlink(missing_ok=True)

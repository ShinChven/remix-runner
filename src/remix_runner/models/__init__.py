"""Every model the runner knows. To add one, add its folder and list it here."""

from __future__ import annotations

from ..errors import RunnerError
from .base import Model, Version
from .ltx_video import MODEL as LTX_VIDEO
from .minimax_h3_image import MODEL as MINIMAX_H3_IMAGE
from .minimax_h3_video import MODEL as MINIMAX_H3_VIDEO
from .qwen_image import MODEL as QWEN_IMAGE
from .seedvr2 import MODEL as SEEDVR2

MODELS: dict[str, Model] = {m.id: m for m in (MINIMAX_H3_IMAGE, MINIMAX_H3_VIDEO, LTX_VIDEO, QWEN_IMAGE, SEEDVR2)}


def all_versions() -> list[tuple[Model, Version]]:
    return [(model, version) for model in MODELS.values() for version in model.versions.values()]


def find_version(key: str) -> tuple[Model, Version]:
    """Look up 'model-id@version'."""
    model_id, _, version_id = key.partition("@")
    model = MODELS.get(model_id)
    if model and version_id in model.versions:
        return model, model.versions[version_id]
    known = ", ".join(version.key for _, version in all_versions())
    raise RunnerError(f"Unknown model version '{key}'. Available: {known}")

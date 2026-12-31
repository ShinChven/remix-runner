"""Qwen-Image-2.1: text-to-image, and editing with up to 10 reference images."""

from __future__ import annotations

from pathlib import Path

from ..base import Model, load_versions
from . import cuda, manifest, mlx

BACKENDS = {"mlx": mlx, "cuda": cuda}


class QwenImage(Model):
    id = "qwen-image-2.1"

    def __init__(self):
        self.versions = load_versions(self.id, Path(__file__).with_name("versions.json"))

    def manifest(self, version, *, small_images=False):
        return manifest.build(version, small_images)

    def check_machine(self, version, hardware):
        return BACKENDS[version.backend].check_machine(version, hardware)

    def output_size(self, aspect_ratio, quality):
        return manifest.output_size(aspect_ratio, quality)

    def generate(self, version, files, request, progress, cancel):
        return BACKENDS[version.backend].generate(version, files, request, progress, cancel)


MODEL = QwenImage()

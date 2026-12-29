"""MiniMax-H3-Image: text-to-image, and editing with up to 16 reference images."""

from __future__ import annotations

from pathlib import Path

from ..base import Model, load_versions
from . import common, cuda, manifest, mlx

BACKENDS = {"mlx": mlx, "cuda": cuda}


class MiniMaxH3Image(Model):
    id = "minimax-h3-image"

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

    def test(self, version, files, output, progress, cancel):
        return common.test(lambda request: self.generate(version, files, request, progress, cancel), output)


MODEL = MiniMaxH3Image()

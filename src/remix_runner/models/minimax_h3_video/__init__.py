"""MiniMax H3 Video: text to video with sound, guided by reference images or by a start and an end frame."""

from __future__ import annotations

from pathlib import Path

from ..base import Model, load_versions
from . import cuda, manifest, mlx

BACKENDS = {"mlx": mlx, "cuda": cuda}


class MiniMaxH3Video(Model):
    id = "minimax-h3-video"

    def __init__(self):
        self.versions = load_versions(self.id, Path(__file__).with_name("versions.json"))

    def manifest(self, version, *, small_images=False):
        return manifest.build(version)

    def check_machine(self, version, hardware):
        return BACKENDS[version.backend].check_machine(version, hardware)

    def output_size(self, aspect_ratio, size):
        return manifest.output_size(aspect_ratio, size)

    def generate(self, version, files, request, progress, cancel):
        return BACKENDS[version.backend].generate(version, files, request, progress, cancel)


MODEL = MiniMaxH3Video()

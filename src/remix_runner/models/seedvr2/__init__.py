"""SeedVR2: enlarges an image and adds plausible fine detail."""

from __future__ import annotations

from pathlib import Path

from ..base import Upscaler, load_versions
from . import manifest, mlx


class SeedVR2(Upscaler):
    id = "seedvr2-3b"

    def __init__(self):
        self.versions = load_versions(self.id, Path(__file__).with_name("versions.json"))

    def manifest(self, version, *, small_images=False):
        return manifest.build(version)

    def check_machine(self, version, hardware):
        return mlx.check_machine(version, hardware)

    def upscaled_size(self, source, scale):
        return manifest.upscaled_size(source, scale)

    def generate(self, version, files, request, progress, cancel):
        return mlx.generate(version, files, request, progress, cancel)


MODEL = SeedVR2()

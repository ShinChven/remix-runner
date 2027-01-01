"""One image enlarged by mflux, in a process of its own: python -m ...stage <work folder>."""

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path

from PIL import Image

# The library fills up the sides of its result to a multiple of this with black, which shows along the edges.
GRID = 16


def check_hooks() -> None:
    """Fail clearly if the parts of the library that we use have changed."""
    from mflux.models.seedvr2.variants.upscale import seedvr2 as library

    expected = {
        library.SeedVR2.__init__: {"quantize", "model_path", "model_config"},
        library.SeedVR2.generate_image: {"seed", "image_path", "resolution", "softness"},
        library.VAEUtil.encode: {"vae", "image", "tiling_config"},
        library.VAEUtil.decode: {"vae", "latent", "tiling_config"},
    }
    for function, names in expected.items():
        if missing := names - set(inspect.signature(function).parameters):
            raise RuntimeError(f"mflux changed {function.__qualname__}: no {', '.join(sorted(missing))}")


def fill_up(image: Image.Image, grid: int) -> Image.Image:
    """Repeat the last column and row until both sides are a multiple of `grid`."""
    width, height = image.size
    full = (-(-width // grid) * grid, -(-height // grid) * grid)
    if full == image.size:
        return image
    filled = Image.new("RGB", full)
    filled.paste(image)
    if full[0] > width:
        filled.paste(image.crop((width - 1, 0, width, height)).resize((full[0] - width, height)), (width, 0))
    if full[1] > height:
        filled.paste(filled.crop((0, height - 1, full[0], height)).resize((full[0], full[1] - height)), (0, height))
    return filled


def run_pass(image: Image.Image, step: dict, enlarge: Callable[[Image.Image, int, float], Image.Image]) -> Image.Image:
    """One step of the plan. `enlarge` takes a picture, the shorter side to reach and the softness."""
    if step["resize"]:
        image = image.resize(tuple(step["resize"]), Image.Resampling.LANCZOS)
    filled = fill_up(image, GRID // step["scale"])
    result = enlarge(filled, min(filled.size) * step["scale"], step["softness"])
    return result.convert("RGB").crop((0, 0, image.width * step["scale"], image.height * step["scale"]))


def main(work: Path) -> None:
    from ..stages import connect_stage

    send = connect_stage()
    asked = json.loads((work / "request.json").read_text())
    passes = asked["passes"]
    number = 1

    def begin(stage: str) -> None:
        send({"stage": stage, **({"step": number, "total": len(passes)} if len(passes) > 1 else {})})

    begin("references")
    check_hooks()

    import mlx.core as mx
    from mflux.models.common.config import ModelConfig
    from mflux.models.seedvr2.variants.upscale import seedvr2 as library

    encode, decode = library.VAEUtil.encode, library.VAEUtil.decode

    class ReportingVAE:
        """The library's own steps, saying when each begins. Work is only done once something asks for the result."""

        @staticmethod
        def encode(**kwargs):
            latent = encode(**kwargs)
            mx.eval(latent)
            begin("denoise")
            return latent

        @staticmethod
        def decode(**kwargs):
            begin("decode")
            return decode(**kwargs)

    library.VAEUtil = ReportingVAE
    model = library.SeedVR2(quantize=None, model_path=asked["models"], model_config=ModelConfig.seedvr2_3b())

    def enlarge(picture: Image.Image, short_side: int, softness: float) -> Image.Image:
        picture.save(work / "pass.png")
        return model.generate_image(
            seed=asked["seed"], image_path=work / "pass.png", resolution=short_side, softness=softness,
        ).image

    with Image.open(work / "input.png") as opened:
        image = opened.convert("RGB")
    for number, step in enumerate(passes, start=1):
        if number > 1:
            mx.clear_cache()
            begin("references")
        image = run_pass(image, step, enlarge)
    image.save(work / "image.png")
    send({"peak_gpu_bytes": mx.get_peak_memory()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""One h3-image-mlx stage in a process of its own: python -m ...stage <stage> <work folder>.

The library's own stage runner does the work. Its denoiser already takes a progress callback
that the public API does not expose, so this passes one in.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path


def check_hooks() -> None:
    """Fail clearly if the private parts of the library that we use have changed."""
    from h3_image_mlx import _stage, dit, ref_vae

    if "progress" not in inspect.signature(dit.denoise).parameters:
        raise RuntimeError("h3-image-mlx no longer reports denoising progress")
    if list(inspect.signature(_stage.main).parameters) != ["stage", "work"]:
        raise RuntimeError("h3-image-mlx changed how a stage is started")
    if list(inspect.signature(ref_vae.encode_reference).parameters) != ["w", "path", "stats"]:
        raise RuntimeError("h3-image-mlx changed how references are encoded")


def main(stage: str, work: Path) -> None:
    from ..stages import connect_stage

    send = connect_stage()
    check_hooks()

    import mlx.core as mx
    from h3_image_mlx import _stage, dit, ref_vae

    denoise, encode_reference = dit.denoise, ref_vae.encode_reference
    encoded = 0

    def denoise_with_progress(*args, **kwargs):
        return denoise(*args, **kwargs, progress=lambda step, seconds: send({"step": step}))

    def encode_with_progress(*args, **kwargs):
        nonlocal encoded
        result = encode_reference(*args, **kwargs)
        mx.eval(result)
        encoded += 1
        send({"step": encoded})
        return result

    # _stage.main imports both by name when it runs, so it picks these up.
    dit.denoise, ref_vae.encode_reference = denoise_with_progress, encode_with_progress
    _stage.main(stage, work)
    send({"peak_gpu_bytes": mx.get_peak_memory()})


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))

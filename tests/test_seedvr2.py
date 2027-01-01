import importlib.util
import sys

import pytest
from PIL import Image, ImageCms

from remix_runner import cli
from remix_runner.errors import Cancelled, GenerationFailed, InvalidRequest
from remix_runner.models import find_version
from remix_runner.models.base import GenerateRequest
from remix_runner.models.seedvr2 import mlx
from remix_runner.models.seedvr2.manifest import plan
from remix_runner.models.seedvr2.stage import fill_up
from remix_runner.protocol import Hardware

MODEL, FP16 = find_version("seedvr2-3b@fp16")
needs_library = pytest.mark.skipif(importlib.util.find_spec("mflux") is None, reason="needs the upscale extra")


def picture(path, size=(100, 80), mode="RGB", **options):
    Image.new(mode, size, options.pop("color", 0)).save(path, **options)
    return path


def test_manifest_offers_scales_and_one_image():
    offer = MODEL.manifest(FP16).to_json()
    assert offer["task"] == "upscale"
    assert offer["options"]["qualities"] == ["4x", "2x", "4K"] and offer["options"]["aspectRatios"] == []
    assert offer["inputLimits"] == {"maxFiles": 1, "image": {"maxFiles": 1, "roles": ["reference"]}}


def test_only_upscalers_name_a_task():
    model, version = find_version("minimax-h3-image@int8")
    assert "task" not in model.manifest(version).to_json()


def test_size_follows_from_the_picture(tmp_path):
    assert MODEL.upscaled_size(picture(tmp_path / "a.png"), "4x") == (400, 320)
    assert MODEL.upscaled_size(picture(tmp_path / "odd.png", (101, 77)), "2x") == (202, 154)
    assert MODEL.upscaled_size(picture(tmp_path / "most.png", (1024, 1024)), "4x") == (4096, 4096)
    exif = Image.Exif()
    exif[0x0112] = 6
    assert MODEL.upscaled_size(picture(tmp_path / "sideways.jpg", exif=exif), "2x") == (160, 200)


def test_pictures_it_cannot_enlarge(tmp_path):
    text = tmp_path / "text.png"
    text.write_text("not an image")
    for path, scale, message in [
        (text, "4x", "not a readable"),
        (tmp_path / "missing.png", "4x", "not a readable"),
        (picture(tmp_path / "small.png", (100, 40)), "4x", "too small"),
        (picture(tmp_path / "large.png", (1500, 1000)), "4x", "Use 2x"),
        (picture(tmp_path / "huge.png", (3000, 2000)), "2x", "Use 4K"),
        (picture(tmp_path / "full.png", (4000, 4000)), "2x", "Use a smaller image"),
        (picture(tmp_path / "full.png", (4000, 4000)), "4K", "already about 4K"),
        (picture(tmp_path / "tiny.png", (100, 100)), "4K", "too small for 4K"),
        (picture(tmp_path / "deep.png", mode="I;16"), "4x", "16-bit"),
        (picture(tmp_path / "ok.png"), "3x", "Unknown scale"),
    ]:
        with pytest.raises(InvalidRequest, match=message):
            MODEL.upscaled_size(path, scale)


def test_wrong_machine_is_refused():
    linux = Hardware(platform="linux-x86_64", device="NVIDIA A100", memory_gb=80)
    assert "macos-arm64" in MODEL.check_machine(FP16, linux)[0]
    small = Hardware(platform="macos-arm64", device="Apple M1", memory_gb=16)
    assert "memory" in MODEL.check_machine(FP16, small)[0]


@needs_library
def test_library_hooks_still_exist():
    from remix_runner.models.seedvr2.stage import check_hooks

    assert mlx.library_problem() is None
    check_hooks()


FAKE_STAGE = """
import json, os, sys, time
from pathlib import Path
from PIL import Image
from remix_runner.models.seedvr2.stage import run_pass
work = Path(sys.argv[1])
asked = json.loads((work / "request.json").read_text())
assert not any(name.startswith("MFLUX_") for name in os.environ)
def enlarge(picture, short_side, softness):
    scale = short_side // min(picture.size)
    assert all(side * scale % 16 == 0 for side in picture.size)
    assert softness == {4: 0.0, 2: 0.25, 1: 0.25}[scale]
    return picture.resize((picture.width * scale, picture.height * scale))
image = Image.open(work / "input.png")
assert image.mode == "RGB"
for step in asked["passes"]:
    for stage in ("references", "denoise", "decode"):
        print(json.dumps({"stage": stage}), flush=True)
        time.sleep(0.3 if stage == "denoise" else 0)
    if asked["seed"] == 13:
        raise ValueError("out of luck")
    image = run_pass(image, step, enlarge)
image.save(work / "image.png")
"""


@pytest.fixture
def fake_library(monkeypatch, tmp_path):
    script = tmp_path / "fake_stage.py"
    script.write_text(FAKE_STAGE)
    real = mlx.run_stage
    monkeypatch.setattr(mlx, "run_stage", lambda command, **options: real(
        [sys.executable, str(script), *command[4:]], **options))
    monkeypatch.setattr(mlx, "library_problem", lambda: None)
    monkeypatch.setenv("MFLUX_SOMETHING", "1")


def enlarge(tmp_path, source, cancel, scale="4x", seed=7, progress=lambda p: None):
    request = GenerateRequest("", 0, 0, seed, tmp_path / "out.png", (source,), scale=scale)
    return mlx.generate(FP16, tmp_path, request, progress, cancel)


def test_stages_and_size(fake_library, tmp_path, cancel):
    seen = []
    result = enlarge(tmp_path, picture(tmp_path / "in.png"), cancel, progress=seen.append)
    assert [p.stage for p in seen] == ["references", "denoise", "decode"] == list(result.stage_seconds)
    assert (result.width, result.height) == (400, 320)
    with Image.open(result.path) as image:
        assert image.size == (400, 320) and image.mode == "RGB"


def test_transparency_colour_profile_and_rotation_survive(fake_library, tmp_path, cancel):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    source = Image.new("RGBA", (100, 80), (255, 0, 0, 255))
    source.paste((0, 255, 0, 0), (0, 0, 50, 80))
    exif = Image.Exif()
    exif[0x0112] = 3  # Upside down: the transparent half belongs on the right.
    source.save(tmp_path / "in.png", icc_profile=profile, exif=exif)
    with Image.open(enlarge(tmp_path, tmp_path / "in.png", cancel, scale="2x").path) as image:
        assert image.size == (200, 160) and image.info["icc_profile"] == profile
        assert image.getpixel((10, 80)) == (255, 0, 0, 255) and image.getpixel((190, 80))[3] == 0


def test_edges_are_filled_with_the_picture_itself():
    source = Image.new("RGB", (101, 77), (200, 100, 50))
    image = fill_up(source, 8)
    assert image.size == (104, 80) and image.getextrema() == ((200, 200), (100, 100), (50, 50))


def test_hidden_black_does_not_reach_the_visible_part(tmp_path):
    source = Image.new("RGBA", (96, 80), (0, 0, 0, 0))
    source.paste((240, 230, 220, 255), (0, 0, 48, 80))
    source.save(tmp_path / "in.png")
    mlx.prepare(tmp_path / "in.png", tmp_path / "full.png")
    with Image.open(tmp_path / "full.png") as image:
        assert image.getpixel((47, 40)) == (240, 230, 220)
        assert all(abs(a - b) < 12 for a, b in zip(image.getpixel((55, 40)), (240, 230, 220), strict=True))


def test_an_odd_size_comes_out_exact(fake_library, tmp_path, cancel):
    result = enlarge(tmp_path, picture(tmp_path / "in.png", (101, 77)), cancel, scale="2x")
    with Image.open(result.path) as image:
        assert image.size == (202, 154) == (result.width, result.height)


@pytest.mark.parametrize(("size", "result", "passes"), [
    # Two steps come out sharper than one, and start the second from exactly half.
    ((554, 554), (4096, 4096), [(4, None), (2, (2048, 2048))]),
    ((960, 540), (5462, 3072), [(4, None), (2, (2731, 1536))]),
    # Large enough for one.
    ((3000, 2000), (5016, 3344), [(1, (5016, 3344))]),
])
def test_4k_fills_the_same_number_of_pixels_in_any_shape(tmp_path, size, result, passes):
    found, steps = plan(picture(tmp_path / "in.png", size), "4K")
    assert found == result and [(step.scale, step.resize) for step in steps] == passes
    assert abs(result[0] * result[1] / 4096**2 - 1) < 0.001


def test_4k_runs_twice_and_adds_up_its_stages(fake_library, tmp_path, cancel):
    seen = []
    result = enlarge(tmp_path, picture(tmp_path / "in.png", (601, 433)), cancel, scale="4K", progress=seen.append)
    assert [p.stage for p in seen] == ["references", "denoise", "decode"] * 2
    assert list(result.stage_seconds) == ["references", "denoise", "decode"] and result.stage_seconds["denoise"] >= 0.5
    with Image.open(result.path) as image:
        assert image.size == (result.width, result.height) == MODEL.upscaled_size(tmp_path / "in.png", "4K")


def test_a_failure_leaves_nothing_behind(fake_library, tmp_path, cancel):
    with pytest.raises(GenerationFailed, match="out of luck"):
        enlarge(tmp_path, picture(tmp_path / "in.png"), cancel, seed=13)
    assert not list(tmp_path.glob("*out.png*"))


def test_cancel(fake_library, tmp_path, cancel):
    with pytest.raises(Cancelled):
        enlarge(tmp_path, picture(tmp_path / "in.png"), cancel,
                progress=lambda p: cancel.set() if p.stage == "denoise" else None)
    assert not (tmp_path / "out.png").exists()


@pytest.mark.parametrize(("extra", "message"), [
    (["--prompt", "sharper", "--image", "a.png"], "takes no prompt"),
    ([], "enlarges one file"),
    (["--image", "a.png", "--image", "b.png"], "enlarges one file"),
    (["--image", "a.png", "--quality", "3x"], "Use 4x or 2x or 4K"),
])
def test_run_local_says_what_is_wrong(extra, message):
    args = cli.build_parser().parse_args(["run-local", "--model", FP16.key, *extra])
    with pytest.raises(InvalidRequest, match=message):
        cli.cmd_run_local(args, None, None, None)


def test_run_local_still_needs_a_prompt_to_make_something():
    args = cli.build_parser().parse_args(["run-local"])
    with pytest.raises(InvalidRequest, match="--prompt"):
        cli.cmd_run_local(args, None, None, None)

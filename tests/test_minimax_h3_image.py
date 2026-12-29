import importlib.util
import os
import subprocess
import sys

import pytest
from PIL import Image

from remix_runner.errors import Cancelled, GenerationFailed, InvalidRequest
from remix_runner.models import find_version, stages
from remix_runner.models.base import GenerateRequest
from remix_runner.models.minimax_h3_image import common, mlx
from remix_runner.models.minimax_h3_image.manifest import ASPECT_RATIOS, QUALITIES, SMALL, output_size, render_size
from remix_runner.protocol import Hardware

MODEL, INT8 = find_version("minimax-h3-image@int8")
needs_library = pytest.mark.skipif(importlib.util.find_spec("h3_image_mlx") is None, reason="needs the mlx extra")


def test_sizes():
    assert output_size("16:9", "2K") == (2720, 1530)
    assert output_size("9:16", "4K") == (2160, 3840)
    assert render_size(2720, 1530) == (2720, 1536)
    assert render_size(3840, 2160) == (3840, 2176)
    for ratio in ASPECT_RATIOS:
        across, down = map(int, ratio.split(":"))
        for quality in (*QUALITIES, SMALL):
            width, height = output_size(ratio, quality)
            assert width * down == height * across
            assert all(256 <= side <= 4096 for side in render_size(width, height))
            assert width * height <= 3552 * 2368
    with pytest.raises(InvalidRequest):
        output_size("4:1", "2K")
    with pytest.raises(InvalidRequest):
        output_size("1:1", "1K")


def test_catalogue_shares_the_decoder_and_tokenizer():
    _, bf16 = find_version("minimax-h3-image@bf16")
    shared = {f.sha256 for f in INT8.files} & {f.sha256 for f in bf16.files}
    assert len(shared) == 3
    assert bf16.experimental and not INT8.experimental


@needs_library
def test_catalogue_matches_the_pinned_library():
    from h3_image_mlx.models import manifest_for

    for name in ("int8", "bf16"):
        _, version = find_version(f"minimax-h3-image@{name}")
        theirs = {(f["path"], f["bytes"], f["sha256"]) for f in manifest_for(name)["files"]}
        assert {(f.path, f.bytes, f.sha256) for f in version.files} == theirs


@needs_library
def test_library_hooks_still_exist():
    from remix_runner.models.minimax_h3_image.stage import check_hooks

    assert mlx.library_problem() is None
    check_hooks()


def test_wrong_machine_is_refused():
    linux = Hardware(platform="linux-x86_64", device="NVIDIA A100", memory_gb=80)
    assert "macos-arm64" in MODEL.check_machine(INT8, linux)[0]
    small = Hardware(platform="macos-arm64", device="Apple M1", memory_gb=8)
    assert "memory" in MODEL.check_machine(INT8, small)[0]


def request(tmp_path, prompt="A cup", size=(512, 500), references=()):
    return GenerateRequest(prompt, *size, 7, tmp_path / "out.png", tuple(references))


def test_bad_requests(tmp_path):
    picture = tmp_path / "ok.png"
    Image.new("RGB", (64, 64)).save(picture)
    text = tmp_path / "text.png"
    text.write_text("not an image")
    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (64, 20)).save(tiny)
    narrow = tmp_path / "narrow.png"
    Image.new("RGB", (1300, 100)).save(narrow)
    bad = [
        request(tmp_path, prompt="  "),
        request(tmp_path, prompt="Edit <Picture 2>", references=[picture]),
        request(tmp_path, size=(5000, 512)),
        request(tmp_path, references=[picture] * 17),
        request(tmp_path, references=[text]),
        request(tmp_path, references=[narrow]),
        request(tmp_path, references=[tiny]),
        request(tmp_path, references=[tmp_path / "missing.png"]),
    ]
    for item in bad:
        with pytest.raises(InvalidRequest):
            common.check_request(item)
    common.check_request(request(tmp_path, prompt="Edit <Picture 1>", references=[picture]))


FAKE_STAGE = """
import json, os, sys
from pathlib import Path
from PIL import Image
stage, work = sys.argv[1], Path(sys.argv[2])
asked = json.loads((work / "request.json").read_text())
assert "H3_DIT" not in os.environ
if stage == "dit":
    for step in range(1, 7):
        print(json.dumps({"step": step}), flush=True)
if stage == "references":
    for step in range(1, len(asked["references"]) + 1):
        print(json.dumps({"step": step}), flush=True)
if stage == "vae":
    image = Image.new("RGB", (asked["width"], asked["height"]), "red")
    image.paste("blue", (0, 6, image.width, image.height - 6))
    image.save(work / "image.png")
if "crash" in asked["prompt"]:
    raise ValueError("cannot read " + asked["prompt"])
"""


@pytest.fixture
def fake_library(monkeypatch, tmp_path):
    script = tmp_path / "fake_stage.py"
    script.write_text(FAKE_STAGE)
    real = mlx.run_stage

    def run(command, **options):
        real([sys.executable, str(script), *command[4:]], **options)

    monkeypatch.setattr(mlx, "run_stage", run)
    monkeypatch.setattr(mlx, "library_problem", lambda: None)
    monkeypatch.setenv("H3_DIT", "/somewhere/else")


def test_stages_steps_and_trimming(fake_library, tmp_path, cancel):
    picture = tmp_path / "ok.png"
    Image.new("RGB", (64, 64)).save(picture)
    seen = []
    result = mlx.generate(INT8, tmp_path, request(tmp_path, references=[picture]), seen.append, cancel)
    assert [(p.stage, p.step, p.total) for p in seen] == [
        ("text", None, None), ("references", 0, 1), ("references", 1, 1),
        *(("denoise", step, 6) for step in range(7)), ("decode", None, None),
    ]
    assert list(result.stage_seconds) == ["text", "references", "denoise", "decode"]
    with Image.open(result.path) as image:
        assert image.size == (512, 500)  # Rendered 512x512, with 6 rows trimmed from each edge.
        assert image.getpixel((0, 0)) == image.getpixel((0, 499)) == (0, 0, 255)


def test_errors_never_show_the_prompt(fake_library, tmp_path, cancel):
    with pytest.raises(GenerationFailed) as caught:
        mlx.generate(INT8, tmp_path, request(tmp_path, prompt="crash my secret"), lambda p: None, cancel)
    assert "secret" not in str(caught.value) and "[hidden]" in str(caught.value)


def test_cancel_between_steps_leaves_nothing_behind(fake_library, tmp_path, cancel):
    def stop_at_two(progress):
        if progress.step == 2:
            cancel.set()

    with pytest.raises(Cancelled):
        mlx.generate(INT8, tmp_path, request(tmp_path), stop_at_two, cancel)
    assert not (tmp_path / "out.png").exists()


def test_work_folders_of_killed_runners_are_cleared(monkeypatch, tmp_path):
    monkeypatch.setattr(stages.tempfile, "gettempdir", lambda: str(tmp_path))
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait()
    old, ours = (tmp_path / f"{stages.WORK_PREFIX}{pid}-abc" for pid in (ended.pid, os.getpid()))
    old.mkdir()
    ours.mkdir()
    stages.clear_leftovers()
    assert not old.exists() and ours.exists()

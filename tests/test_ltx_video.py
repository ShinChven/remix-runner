"""LTX-2.5 Video. The Mac side runs against a fake mlx-serve, the NVIDIA side without a GPU or the model library."""

import base64
import dataclasses
import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from test_minimax_h3_video import files, needs_ffmpeg  # noqa: F401 (a fixture)

from remix_runner import hardware
from remix_runner.errors import InvalidRequest
from remix_runner.models import find_version
from remix_runner.models.base import GenerateRequest
from remix_runner.models.ltx_video import cuda, cuda_stage, mlx
from remix_runner.models.ltx_video.manifest import (
    ASPECT_RATIOS,
    DURATIONS,
    RESOLUTIONS,
    STEPS,
    frames_to_render,
    output_size,
)
from remix_runner.models.minimax_h3_video import cuda as shared_cuda
from remix_runner.models.minimax_h3_video import mlx as shared_mlx
from remix_runner.protocol import Hardware

MODEL, INT8 = find_version("ltx-2.5-video@int8")
_, INT4 = find_version("ltx-2.5-video@int4")
_, NVIDIA = find_version("ltx-2.5-video@int8-cuda")
A100 = hardware.Gpu("GPU-1", "NVIDIA A100-SXM4-40GB", 40.0, (8, 0))


@pytest.fixture
def picture(tmp_path):
    path = tmp_path / "tall.webp"
    Image.new("RGB", (64, 200), "red").save(path)
    return path


def request(tmp_path, size=(128, 64), duration=3, **more):
    return GenerateRequest("A cup", *size, 7, tmp_path / "out.mp4", duration=duration, **more)


def test_sizes_and_lengths():
    for ratio in ASPECT_RATIOS:
        across, down = map(int, ratio.split(":"))
        for resolution in RESOLUTIONS:
            width, height = output_size(ratio, resolution)
            assert width % 64 == height % 64 == 0
            assert width / height == pytest.approx(across / down, rel=0.09)
    assert output_size("16:9", RESOLUTIONS[0]) == (1280, 704) and output_size("9:16", "1080p") == (1088, 1920)
    for bad in (("7:1", "480p"), ("1:1", "4K")):
        with pytest.raises(InvalidRequest):
            output_size(*bad)
    assert frames_to_render(5) == 121 and sorted(DURATIONS) == list(range(1, 21))
    for seconds in DURATIONS:
        assert frames_to_render(seconds) % 8 == 1 and 0 <= frames_to_render(seconds) - seconds * 24 < 8


@pytest.mark.parametrize("version", MODEL.versions.values(), ids=lambda v: v.id)
def test_every_version_offers_a_start_and_an_end_frame(version):
    offer = MODEL.manifest(version).to_json()
    assert offer["category"] == "video" and offer["outputs"] == ["video"] and "experimental" in offer["name"]
    assert offer["inputLimits"] == {"maxFiles": 2, "image": {"maxFiles": 2, "roles": ["first_frame", "last_frame"]}}
    assert len({item.path for item in version.files}) == len(version.files)
    assert any(item.path.startswith("LICENSE") for item in version.files)


@needs_ffmpeg
@pytest.mark.parametrize("version, decoder", [(INT8, "diffusion"), (INT4, None)], ids=["int8", "int4"])
def test_a_mac_clip(files, tmp_path, cancel, picture, version, decoder):  # noqa: F811
    seen = []
    asked = request(tmp_path, first_frame=picture, last_frame=picture)
    result = mlx.generate(version, files, asked, seen.append, cancel)
    assert result.path.stat().st_size and [p.step for p in seen if p.stage == "denoise"] == list(range(STEPS + 1))
    sent = json.loads((files / "asked.json").read_text())
    assert (sent["num_frames"], sent["steps"], sent.get("decoder")) == (73, 8, decoder)
    for field in ("first_frame_image", "last_frame_image"):
        with Image.open(io.BytesIO(base64.b64decode(sent[field]))) as frame:
            assert frame.size == (128, 64) and frame.format == "PNG"


def test_bad_requests_are_refused_on_both(tmp_path, monkeypatch, picture):
    monkeypatch.setattr(shared_mlx, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(cuda, "library_problem", lambda precision: None)
    good = request(tmp_path)
    for version in (INT8, NVIDIA):
        for bad, message in (
            (dataclasses.replace(good, references=(picture,)), "not reference images"),
            (dataclasses.replace(good, steps=4), "always makes a clip in 8 steps"),
            (dataclasses.replace(good, prompt=" "), "prompt"),
        ):
            with pytest.raises(InvalidRequest, match=message):
                MODEL.generate(version, tmp_path, bad, lambda p: None, threading.Event())
    large = request(tmp_path, size=output_size("16:9", "1080p"), duration=20)
    with pytest.raises(InvalidRequest, match="longest clip at this size is 5 seconds"):
        MODEL.generate(INT8, tmp_path, large, lambda p: None, threading.Event())


@pytest.mark.parametrize("card, memory_gb, compute, fits", [
    ("RTX 4070 12 GB", 12.0, (8, 9), False),
    ("Tesla T4", 15.0, (7, 5), False),
    ("RTX 4080 16 GB", 16.0, (8, 9), True),
    ("RTX 4090", 24.0, (8, 9), True),
])
def test_which_cards_can_run_it(monkeypatch, card, memory_gb, compute, fits):
    monkeypatch.setattr(shared_cuda, "nvidia_gpu", lambda: hardware.Gpu("GPU-1", card, memory_gb, compute))
    monkeypatch.setattr(shared_cuda, "library_problem", lambda precision: None)
    machine = Hardware(platform="linux-x86_64", device="NVIDIA", memory_gb=64)
    assert (MODEL.check_machine(NVIDIA, machine) == []) is fits


def test_a_missing_package_is_named(monkeypatch):
    def version(name):
        if name == "torchaudio":
            raise shared_cuda.importlib.metadata.PackageNotFoundError(name)
        return shared_cuda.LIBRARY_VERSION

    monkeypatch.setattr(shared_cuda.importlib.metadata, "version", version)
    assert "torchaudio is not installed" in shared_cuda.library_problem(cuda.INT8)


@pytest.mark.parametrize("size, two_stage", [((1280, 704), False), ((1920, 1088), True)])
def test_an_nvidia_job_reaches_the_stage(monkeypatch, tmp_path, cancel, picture, size, two_stage):
    monkeypatch.setattr(cuda, "nvidia_gpu", lambda: A100)
    monkeypatch.setattr(cuda, "library_problem", lambda precision: None)
    monkeypatch.setattr(cuda, "memory_plan", lambda *args: {})
    asked = {}

    def run_stage(command, **kwargs):
        assert command[-2] == "remix_runner.models.ltx_video.cuda_stage"
        work = Path(command[-1])
        asked.update(json.loads((work / "request.json").read_text()))
        kwargs["on_message"]({"stage": "denoise", "step": 1, "total": 8})
        (work / "video.mp4").write_bytes(b"video")

    monkeypatch.setattr(shared_cuda, "run_stage", run_stage)
    result = MODEL.generate(NVIDIA, tmp_path, request(tmp_path, size=size, last_frame=picture), lambda p: None, cancel)
    assert result.path.read_bytes() == b"video"
    assert [index for index, _ in asked["keyframes"]] == [-1]
    assert asked["two_stage"] is two_stage and asked["num_frames"] == 73
    assert len(set(asked["paths"].values())) == 7 and "distilled" in asked["paths"]["dit"]


def test_memory_plan(tmp_path):
    paths = {}
    for part in cuda.PARTS:
        paths[part] = str(tmp_path / part)
        with open(paths[part], "wb") as out:
            out.truncate(7 * 1024**3)
    assert cuda.memory_plan(paths, 24.0, 64) == {"text_encoder": "memory", "gpu_limit_gb": 20.0}
    assert cuda.memory_plan(paths, 16.0, 32) == {"text_encoder": "disk", "gpu_limit_gb": 12.0}


@pytest.mark.parametrize("two_stage, total", [(False, 8), (True, 11)])
def test_steps_are_counted_over_both_stages(picture, two_stage, total):
    class Pipe:
        default_negative_prompt = {"LTX-2.5": "blurry"}
        video_vae_decoder = SimpleNamespace(decode=lambda: "frames")

        def __call__(self, *, progress_bar_cmd, **asked):
            self.asked = asked
            for stage in (range(8), range(3))[:1 + asked["use_two_stage_pipeline"]]:
                list(progress_bar_cmd(stage))
            return self.video_vae_decoder.decode()

    pipe, sent = Pipe(), []
    job = {"prompt": "a", "width": 64, "height": 64, "seed": 1, "num_frames": 121, "fps": 24, "steps": 8,
           "two_stage": two_stage, "keyframes": [[0, str(picture)], [-1, str(picture)]]}
    assert cuda_stage.render(pipe, job, sent.append) == "frames"
    assert pipe.asked["input_images_indexes"] == [0, 120] and len(pipe.asked["input_images"]) == 2
    counted = [m["step"] for m in sent if m["stage"] == "denoise"]
    assert counted == sorted(counted) and counted[-1] == total and sent[-1] == {"stage": "decode"}
    assert {m["total"] for m in sent if m["stage"] == "denoise"} == {total}

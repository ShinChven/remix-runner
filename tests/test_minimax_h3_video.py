import base64
import dataclasses
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time

import pytest
from lora_data import h3_lora, write
from PIL import Image

from remix_runner.errors import Cancelled, GenerationFailed, InvalidRequest
from remix_runner.lora_files import read
from remix_runner.models import find_version
from remix_runner.models.base import GenerateRequest, LoraUse
from remix_runner.models.minimax_h3_video import mlx
from remix_runner.models.minimax_h3_video.manifest import (
    ASPECT_RATIOS,
    DURATIONS,
    MAX_CLIP_BYTES,
    RESOLUTIONS,
    STEPS,
    frames_to_render,
    output_size,
)
from remix_runner.protocol import Hardware

MODEL, FLASH = find_version("minimax-h3-video@flash-int8")
_, FRAMES = find_version("minimax-h3-video@flash-frames-int8")
needs_ffmpeg = pytest.mark.skipif(not mlx.find_ffmpeg() or os.name != "posix", reason="needs ffmpeg")

FAKE_ENGINE = """#!{python}
import base64, json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

model = Path(sys.argv[sys.argv.index("--model") + 1])
(model / "engine.json").write_text(json.dumps({{
    "pid": os.getpid(), "args": sys.argv[1:], "home": os.environ["HOME"], "swapped": "MLX_SERVE_DIAG" in os.environ}}))

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["content-length"])))
        (model / "asked.json").write_text(json.dumps(asked))
        if "refuse" in asked["prompt"]:
            self.send_response(400); self.end_headers()
            self.wfile.write(json.dumps({{"error": {{"message": "cannot make " + asked["prompt"]}}}}).encode())
            return
        self.send_response(200); self.end_headers()
        def say(**message):
            self.wfile.write(b"data: " + json.dumps(message).encode() + b"\\n\\n"); self.wfile.flush()
        say(type="progress", stage="Encoding prompt", step=0, total=asked["steps"])
        for step in range(1, asked["steps"] + 1):
            say(type="progress", stage="Generating", step=step, total=asked["steps"])
            if "slow" in asked["prompt"]: time.sleep(60)
            if "crash" in asked["prompt"]:
                print("out of memory", flush=True); os._exit(3)
        say(type="progress", stage="Decoding video", step=asked["steps"], total=asked["steps"])
        w, h, n = asked["width"], asked["height"], asked["num_frames"]
        say(type="complete", width=w, height=h, frames=n, audio_sample_rate=32000, audio_channels=2,
            data=base64.b64encode(b"\\x20\\x80\\xf0" * (w * h * n)).decode(),
            audio_data=base64.b64encode(b"\\0" * (n * 32000 // 24 * 4)).decode())

HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
"""


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A model folder whose engine archive holds a fake mlx-serve."""
    folder = tmp_path / "model"
    program = tmp_path / "build" / "mlx-serve-macos-arm64" / "mlx-serve"
    program.parent.mkdir(parents=True)
    program.write_text(FAKE_ENGINE.format(python=sys.executable))
    program.chmod(0o755)
    archive = folder / next(f.path for f in FLASH.files if f.path.startswith("engine/"))
    archive.parent.mkdir(parents=True)
    with tarfile.open(archive, "w:gz") as out:
        out.add(program.parent, "mlx-serve-macos-arm64")
    monkeypatch.setenv("MLX_SERVE_DIAG", "1")
    return folder


def request(tmp_path, prompt="A cup", size=(64, 32), duration=3, references=()):
    return GenerateRequest(prompt, *size, 7, tmp_path / "out.mp4", tuple(references), duration=duration)


def engine_option(files, name):
    args = json.loads((files / "engine.json").read_text())["args"]
    return args[args.index(name) + 1]


def is_running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_sizes_and_lengths():
    for ratio in ASPECT_RATIOS:
        across, down = map(int, ratio.split(":"))
        for resolution in RESOLUTIONS:
            width, height = output_size(ratio, resolution)
            assert width % 32 == height % 32 == 0
            assert width / height == pytest.approx(across / down, rel=0.05)
    assert output_size("9:16", "480p") == (480, 832)
    assert output_size("16:9", RESOLUTIONS[0]) == (1344, 768)  # What the model is made for.
    assert output_size("16:9", "1080p") == (1920, 1088) and output_size("16:9", "1440p") == (2560, 1440)
    for bad in (("7:1", "480p"), ("1:1", "4K")):
        with pytest.raises(InvalidRequest):
            output_size(*bad)
    assert frames_to_render(5) == 124
    for seconds in DURATIONS:
        frames = frames_to_render(seconds)
        assert (frames - 5) % 17 == 0 and 0 <= frames - seconds * 24 < 17


def test_the_offer_is_a_video_model():
    offer = MODEL.manifest(FLASH).to_json()
    assert offer["category"] == "video" and offer["outputs"] == ["video"]
    assert offer["options"]["resolutions"] == list(RESOLUTIONS) and offer["options"]["durations"] == list(DURATIONS)
    assert offer["inputLimits"] == {"maxFiles": 9, "image": {"maxFiles": 9, "roles": ["reference"]}}


def test_the_start_and_end_frame_version_takes_two_frames():
    offer = MODEL.manifest(FRAMES).to_json()
    assert offer["inputLimits"] == {"maxFiles": 2, "image": {"maxFiles": 2, "roles": ["first_frame", "last_frame"]}}
    assert offer["options"]["supportsReferenceImages"]  # Remix Studio lets pictures be attached.
    own = {item.path for item in FRAMES.files} - {item.path for item in FLASH.files}
    shared = {item.sha256 for item in FRAMES.files} & {item.sha256 for item in FLASH.files}
    assert not own and len(shared) == len(FRAMES.files) - 3  # Only the model, text encoder and settings differ.


@needs_ffmpeg
def test_frames_are_cropped_to_the_video_and_sent_as_frames(files, tmp_path, cancel):
    picture = tmp_path / "tall.png"
    Image.new("RGB", (64, 200), "red").save(picture)
    asked = dataclasses.replace(request(tmp_path, prompt="From <Picture 1> to <Picture 2>"),
                                first_frame=picture, last_frame=picture)
    mlx.generate(FRAMES, files, asked, lambda p: None, cancel)

    sent = json.loads((files / "asked.json").read_text())
    assert "ref_images" not in sent
    for field in ("first_frame_image", "last_frame_image"):
        with Image.open(io.BytesIO(base64.b64decode(sent[field]))) as frame:
            assert frame.size == (64, 32)


def test_each_version_refuses_the_other_kind_of_picture(tmp_path, monkeypatch):
    monkeypatch.setattr(mlx, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    picture = tmp_path / "ok.png"
    Image.new("RGB", (64, 64)).save(picture)
    for version, asked, message in (
        (FRAMES, request(tmp_path, references=[picture]), "not reference images"),
        (FLASH, dataclasses.replace(request(tmp_path), last_frame=picture), "not a start or end frame"),
        (FRAMES, dataclasses.replace(request(tmp_path, prompt="<Picture 2>"), first_frame=picture), "Picture 2"),
    ):
        with pytest.raises(InvalidRequest, match=message):
            mlx.generate(version, tmp_path, asked, lambda p: None, threading.Event())


def test_what_the_machine_needs(monkeypatch):
    mac = Hardware(platform="macos-arm64", device="Apple M1 Max", memory_gb=64)
    monkeypatch.setattr(mlx, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    assert MODEL.check_machine(FLASH, mac) == []
    assert MODEL.check_machine(FLASH, mac.model_copy(update={"memory_gb": 16})) == []  # The owner decides.
    assert "macos-arm64" in MODEL.check_machine(FLASH, mac.model_copy(update={"platform": "linux-x86_64"}))[0]
    monkeypatch.setattr(mlx, "find_ffmpeg", lambda: None)
    assert "brew install ffmpeg" in MODEL.check_machine(FLASH, mac)[0]


@needs_ffmpeg
def test_a_clip_with_sound_is_saved_at_the_length_asked_for(files, tmp_path, cancel):
    picture = tmp_path / "ok.webp"
    Image.new("RGB", (64, 64), "red").save(picture)
    seen = []
    asked = request(tmp_path, prompt="Move <Picture 1>", references=[picture])
    result = mlx.generate(FLASH, files, asked, seen.append, cancel)

    assert [(p.stage, p.step, p.total) for p in seen] == [
        ("text", None, None), *(("denoise", step, STEPS[0]) for step in range(STEPS[0] + 1)), ("decode", None, None),
    ]
    assert list(result.stage_seconds) == ["text", "denoise", "decode"]

    sent = json.loads((files / "asked.json").read_text())
    assert engine_option(files, "--timeout") == "0"  # One step of a large clip takes longer than its default.
    assert sent["num_frames"] == 73 and sent["seed"] == 7 and len(sent["ref_images"]) == 1
    assert sent["ref_images"][0].startswith("iVBOR")  # A PNG: the engine cannot read WebP.
    engine = json.loads((files / "engine.json").read_text())
    assert engine["args"][engine["args"].index("--host") + 1] == "127.0.0.1"
    assert engine["home"] != os.environ["HOME"] and not engine["swapped"]
    assert not is_running(engine["pid"])

    probe = subprocess.run(
        [mlx.find_ffmpeg().removesuffix("ffmpeg") + "ffprobe", "-v", "error", "-of", "json", "-show_streams",
         "-show_format", str(result.path)], capture_output=True, text=True, check=True)
    found = json.loads(probe.stdout)
    video, audio = sorted(found["streams"], key=lambda stream: stream["codec_type"], reverse=True)
    assert (video["width"], video["height"], video["nb_frames"]) == (64, 32, "72")
    assert audio["codec_name"] == "aac" and float(found["format"]["duration"]) == pytest.approx(3, abs=0.1)


@needs_ffmpeg
@pytest.mark.parametrize(("prompt", "message"), [
    ("refuse my secret", r"refused the job: cannot make \[hidden\]"),
    ("crash my secret", "out of memory"),
])
def test_engine_errors_are_clear_and_never_show_the_prompt(files, tmp_path, cancel, prompt, message):
    with pytest.raises(GenerationFailed, match=message) as caught:
        mlx.generate(FLASH, files, request(tmp_path, prompt=prompt), lambda p: None, cancel)
    assert "secret" not in str(caught.value) and not (tmp_path / "out.mp4").exists()


@needs_ffmpeg
def test_cancel_ends_the_engine(files, tmp_path, cancel):
    def stop(progress):
        if progress.stage == "denoise":
            cancel.set()

    began = time.monotonic()
    with pytest.raises(Cancelled):
        mlx.generate(FLASH, files, request(tmp_path, prompt="slow"), stop, cancel)
    assert time.monotonic() - began < 20
    pid = json.loads((files / "engine.json").read_text())["pid"]
    deadline = time.monotonic() + 5
    while is_running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not is_running(pid) and not (tmp_path / "out.mp4").exists()


def test_bad_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(mlx, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    picture = tmp_path / "ok.png"
    Image.new("RGB", (64, 64)).save(picture)
    for bad in (request(tmp_path, prompt=" "), request(tmp_path, prompt="Move <Picture 1>"),
                request(tmp_path, references=[picture] * 10), dataclasses.replace(request(tmp_path), seed=-1),
                dataclasses.replace(request(tmp_path), steps=5)):
        with pytest.raises(InvalidRequest):
            mlx.generate(FLASH, tmp_path, bad, lambda p: None, threading.Event())


def test_a_clip_too_large_for_the_engine_is_refused_with_the_length_that_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(mlx, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    size = output_size("16:9", "1080p")
    assert size[0] * size[1] * 3 * frames_to_render(5) <= MAX_CLIP_BYTES
    with pytest.raises(InvalidRequest, match="15 seconds at 1920x1088. The longest clip at this size is 5 seconds"):
        mlx.generate(FLASH, tmp_path, request(tmp_path, size=size, duration=15), lambda p: None, threading.Event())


def test_a_large_clip_gets_more_time_before_it_counts_as_stuck(tmp_path):
    assert mlx.stall_seconds(request(tmp_path, size=(640, 352)), 5) == 1800
    assert mlx.stall_seconds(request(tmp_path, size=(1920, 1088)), 5) > 4 * 3600


def folder_of(version, folder):
    """Stand-ins for the files of a version beside the engine that is already there."""
    for item in version.files:
        path = folder / item.path
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(item.path)


@needs_ffmpeg
@pytest.mark.parametrize("name, steps, turbo", [
    ("int4", None, "turbo_8step"), ("int4", 4, "turbo_4step"), ("frames-int4", None, "turbo_lora"),
])
def test_the_standard_model_uses_its_turbo_lora_and_the_users_own(files, tmp_path, cancel, monkeypatch, name, steps,
                                                                 turbo):
    _, version = find_version(f"minimax-h3-video@{name}")
    folder_of(version, files)
    lora = write(tmp_path / "neon.safetensors", h3_lora(alpha=0.5))
    picture = tmp_path / "ok.png"
    Image.new("RGB", (64, 64)).save(picture)
    seen = {}
    run_stage = mlx.run_stage

    def watch(command, **options):
        run_stage(command, **options)
        asked = json.loads((mlx.Path(command[-1]) / "request.json").read_text())
        [path] = asked["body"]["lora_paths"]
        seen.update(asked["body"], scale=read(mlx.Path(path)).parts[0].scale,
                    turbo_file=(mlx.Path(asked["model"]) / mlx.TURBO).read_text())

    monkeypatch.setattr(mlx, "run_stage", watch)
    asked = dataclasses.replace(
        request(tmp_path, references=[picture] if name == "int4" else ()), steps=steps,
        loras=(LoraUse(lora, 0.8, "Neon"),))
    mlx.generate(version, files, asked, lambda p: None, cancel)
    # The file's own strength is in the copy, and only the user's is sent beside it: neither applies twice.
    assert seen["lora_scales"] == [0.8] and seen["scale"] == 0.5
    assert seen["turbo"] is True and turbo in seen["turbo_file"]


def test_the_standard_reference_model_needs_a_picture(tmp_path, monkeypatch):
    monkeypatch.setattr(mlx, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    _, version = find_version("minimax-h3-video@int4")
    with pytest.raises(InvalidRequest, match="at least one reference image"):
        mlx.generate(version, tmp_path, request(tmp_path), lambda p: None, threading.Event())

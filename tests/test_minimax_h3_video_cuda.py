"""The NVIDIA video backend, as far as it can be checked without a GPU or the model library."""

import json
import os
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from remix_runner import hardware
from remix_runner.errors import InvalidRequest
from remix_runner.models import find_version
from remix_runner.models.base import GenerateRequest
from remix_runner.models.minimax_h3_video import cuda, cuda_stage, mlx
from remix_runner.protocol import Hardware

MODEL, _ = find_version("minimax-h3-video@nf4-cuda")
CUDA_VERSIONS = [v for v in MODEL.versions.values() if v.backend == "cuda"]
A100 = hardware.Gpu("GPU-1", "NVIDIA A100-SXM4-40GB", 40.0, (8, 0))


def machine(memory_gb=128):
    return Hardware(platform="linux-x86_64", device="NVIDIA", memory_gb=memory_gb)


def version(name):
    return find_version(f"minimax-h3-video@{name}")[1]


def gpu(monkeypatch, found):
    monkeypatch.setattr(cuda, "nvidia_gpu", lambda: found)
    monkeypatch.setattr(cuda, "library_problem", lambda precision: None)


def test_every_precision_comes_in_both_modes():
    ids = {v.id for v in CUDA_VERSIONS}
    assert ids == {f"{prefix}{name}-cuda" for prefix in ("", "frames-") for name in cuda.PRECISIONS}
    assert all(v.experimental for v in CUDA_VERSIONS)


@pytest.mark.parametrize("found", CUDA_VERSIONS, ids=lambda v: v.id)
def test_each_version_has_the_files_the_backend_reads(found, tmp_path):
    paths = cuda.model_paths(found, tmp_path)
    frames = found.id.startswith("frames-")
    assert ("fl2va" in paths["dit"]) is frames and ("ref2va" in paths["dit"]) is not frames
    assert len({paths[part] for part in ("dit", "text", "video_vae", "audio_vae")}) == 4
    assert set(paths["loras"]) == set(cuda.STEPS)
    assert paths["processor"].endswith("processor")
    assert len({item.path for item in found.files}) == len(found.files)


@pytest.mark.parametrize("name", [v.id for v in CUDA_VERSIONS])
def test_manifest_takes_frames_or_references(name):
    manifest = MODEL.manifest(version(name))
    roles = manifest.input_limits.image.roles
    assert roles == (["first_frame", "last_frame"] if name.startswith("frames-") else ["reference"])
    assert "experimental" in manifest.name and "NVIDIA" in manifest.name


@pytest.mark.parametrize("card, memory_gb, compute, fits", [
    ("RTX 3070 8 GB", 8.0, (8, 6), {"nf4"}),
    ("RTX 4070 12 GB", 12.0, (8, 9), {"nf4", "fp8", "int8"}),
    ("Tesla T4", 15.0, (7, 5), {"nf4", "fp8"}),
    ("RTX 4080 16 GB", 16.0, (8, 9), {"nf4", "fp8", "int8", "int8-full"}),
    ("RTX 5090", 31.8, (12, 0), set(cuda.PRECISIONS)),
    ("A100", 40.0, (8, 0), set(cuda.PRECISIONS)),
])
def test_each_card_gets_the_versions_that_fit(monkeypatch, card, memory_gb, compute, fits):
    gpu(monkeypatch, hardware.Gpu("GPU-1", card, memory_gb, compute))
    runs = {cuda.precision_of(v) for v in CUDA_VERSIONS if not MODEL.check_machine(v, machine())}
    assert runs == fits


def test_too_little_system_memory_is_named(monkeypatch):
    gpu(monkeypatch, A100)
    assert "54 GB of system memory" in MODEL.check_machine(version("bf16-cuda"), machine(32))[0]


@pytest.mark.parametrize("name, pictures, keyframes", [
    ("frames-int8-cuda", {"first_frame": True}, [0]),
    ("frames-int8-cuda", {"last_frame": True}, [-1]),
    ("frames-int8-cuda", {"first_frame": True, "last_frame": True}, [0, -1]),
    ("int8-cuda", {"references": True}, []),
])
def test_job_reaches_the_stage(monkeypatch, tmp_path, cancel, name, pictures, keyframes):
    gpu(monkeypatch, A100)
    picture = tmp_path / "picture.webp"
    Image.new("RGB", (64, 64), "red").save(picture)
    asked = {}

    def run_stage(command, **kwargs):
        work = __import__("pathlib").Path(command[-1])
        asked.update(json.loads((work / "request.json").read_text()))
        kwargs["on_message"]({"stage": "denoise", "step": 1, "total": 8})
        (work / "video.mp4").write_bytes(b"video")

    monkeypatch.setattr(cuda, "run_stage", run_stage)
    monkeypatch.setattr(cuda, "memory_plan", lambda *args: {})
    given = {key: (picture,) if key == "references" else picture for key in pictures}
    request = GenerateRequest("a boat", 640, 352, 7, tmp_path / "out.mp4", duration=3, **given)
    result = MODEL.generate(version(name), tmp_path, request, lambda progress: None, cancel)
    assert result.path.read_bytes() == b"video"
    assert [index for index, _ in asked["keyframes"]] == keyframes
    assert len(asked["references"]) == ("references" in pictures)
    assert asked["steps"] == 8 and asked["paths"]["lora"].endswith("8step_v1.0_768p_bf16.safetensors")


def test_other_step_counts_are_refused(monkeypatch, tmp_path, cancel):
    gpu(monkeypatch, A100)
    request = GenerateRequest("a boat", 640, 352, 7, tmp_path / "out.mp4", steps=6)
    with pytest.raises(InvalidRequest, match="4 or 8 steps"):
        MODEL.generate(version("nf4-cuda"), tmp_path, request, lambda progress: None, cancel)


def lora_file(path, notes, ranks=(128, 128)):
    header = {"__metadata__": notes} if notes else {}
    for number, rank in enumerate(ranks):
        for part, shape in (("A", [rank, 64]), ("B", [64, rank])):
            header[f"transformer_blocks.{number}.attn.to_q.lora_{part}.default.weight"] = {
                "dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text)
    return str(path)


# The notes of the real files: 8 for three of the Turbo LoRAs, 128 for start/end frames in 4 steps.
@pytest.mark.parametrize("alpha, strength", [("8", 0.0625), ("128", 1.0)])
def test_turbo_lora_is_loaded_at_the_strength_its_file_gives(monkeypatch, tmp_path, alpha, strength):
    loaded = []
    pipe = SimpleNamespace(dit="dit", load_lora=lambda module, config, **options: loaded.append((module, options)))
    library = SimpleNamespace(
        ModelConfig=lambda **settings: settings,
        MiniMaxH3Pipeline=SimpleNamespace(from_pretrained=lambda **settings: pipe),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "diffsynth", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffsynth.pipelines", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffsynth.pipelines.minimax_h3_audio_video", library)
    paths = dict.fromkeys(("dit", "text", "video_vae", "audio_vae", "processor"), "file")
    paths["lora"] = lora_file(tmp_path / "turbo.safetensors", {"alpha": alpha})
    cuda_stage.load_pipeline(paths, {"text_encoder": "memory", "gpu_limit_gb": 20})
    assert loaded == [("dit", {"alpha": strength, "hotload": True})]


@pytest.mark.parametrize("notes, ranks", [(None, (128,)), ({"alpha": "8"}, (128, 64)), ({"alpha": "8"}, ())])
def test_lora_without_a_clear_strength_is_refused(tmp_path, notes, ranks):
    with pytest.raises(RuntimeError, match="turbo.safetensors does not say"):
        cuda_stage.lora_strength(lora_file(tmp_path / "turbo.safetensors", notes, ranks))


def test_memory_plan_keeps_the_text_encoder_in_memory_when_it_fits(tmp_path):
    paths = {}
    for part in ("dit", "text", "video_vae", "audio_vae"):
        paths[part] = str(tmp_path / part)
        with open(paths[part], "wb") as out:
            out.truncate(10 * 1024**3)
    assert cuda.memory_plan(paths, 24.0, 64, True) == {"text_encoder": "memory", "gpu_limit_gb": 22.0}
    assert cuda.memory_plan(paths, 24.0, 32, False) == {"text_encoder": "disk", "gpu_limit_gb": 19.0}


@pytest.mark.skipif(not mlx.find_ffmpeg() or os.name != "posix" or not shutil.which("ffprobe"), reason="needs ffmpeg")
def test_frames_and_sound_become_an_mp4_of_the_asked_length(tmp_path):
    request = {"width": 64, "height": 32, "fps": 24, "duration": 1}
    frames = [Image.new("RGB", (64, 32), "blue")] * 39
    cuda_stage.save(frames, b"\0\0" * 2 * 40000, 2, 32000, request, tmp_path, mlx.find_ffmpeg())
    found = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,nb_frames", "-of", "json",
         str(tmp_path / "video.mp4")], capture_output=True, text=True, check=True)
    streams = {s["codec_type"]: s for s in json.loads(found.stdout)["streams"]}
    assert set(streams) == {"video", "audio"} and streams["video"]["nb_frames"] == "24"

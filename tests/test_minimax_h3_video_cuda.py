"""The NVIDIA video backend, as far as it can be checked without a GPU or the model library."""

import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
from lora_data import h3_lora, write
from PIL import Image

from remix_runner import hardware, lora_files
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


def turbo_file(path, notes, extra=None):
    """One attention layer as LightX2V stores it."""
    tensors = h3_lora(rank=128)
    if extra:
        tensors |= {name.replace("transformer_blocks.0.attn.to_q", extra): value for name, value in tensors.items()
                    if ".to_q." in name}
    return write(path, tensors, notes)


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
    assert set(paths["turbo"]) == set(cuda.STEPS)
    assert found.lora_base == ("minimax-h3-fl2va" if frames else "minimax-h3-ref2va")
    assert found.pruned is ("full" not in found.id)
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
    turbo = []
    monkeypatch.setattr(cuda, "turbo_copy", lambda version, path, *rest: turbo.append(path.name) or {"path": "turbo"})
    given = {key: (picture,) if key == "references" else picture for key in pictures}
    request = GenerateRequest("a boat", 640, 352, 7, tmp_path / "out.mp4", duration=3, **given)
    result = MODEL.generate(version(name), tmp_path, request, lambda progress: None, cancel)
    assert result.path.read_bytes() == b"video"
    assert [index for index, _ in asked["keyframes"]] == keyframes
    assert len(asked["references"]) == ("references" in pictures)
    assert asked["steps"] == 8 and asked["loras"] == [{"path": "turbo"}] and "turbo" not in asked["paths"]
    assert turbo[0].endswith("8step_v1.0_768p_bf16.safetensors")


def test_other_step_counts_are_refused(monkeypatch, tmp_path, cancel):
    gpu(monkeypatch, A100)
    request = GenerateRequest("a boat", 640, 352, 7, tmp_path / "out.mp4", steps=6)
    with pytest.raises(InvalidRequest, match="4 or 8 steps"):
        MODEL.generate(version("nf4-cuda"), tmp_path, request, lambda progress: None, cancel)


def test_loras_go_on_top_of_the_turbo_lora(monkeypatch, tmp_path):
    pairs = []

    class Layer:
        def __init__(self):
            self.lora_A_weights = []

        def lora_forward(self):
            pass

    layers = [Layer(), Layer()]

    def load_lora(module, config, **options):
        pairs.append((config["path"], options))
        for layer in layers[:1 if config["path"] == "bad" else 2]:
            layer.lora_A_weights.append(1)

    pipe = SimpleNamespace(dit=SimpleNamespace(modules=lambda: layers), load_lora=load_lora)
    library = SimpleNamespace(
        ModelConfig=lambda **settings: settings,
        MiniMaxH3Pipeline=SimpleNamespace(from_pretrained=lambda **settings: pipe),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "diffsynth", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffsynth.pipelines", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffsynth.pipelines.minimax_h3_audio_video", library)
    paths = dict.fromkeys(("dit", "text", "video_vae", "audio_vae", "processor"), "file")
    plan = {"text_encoder": "memory", "gpu_limit_gb": 20}
    turbo, own = ({"path": "turbo", "strength": 1.0, "layers": 2}, {"path": "own", "strength": 0.8, "layers": 2})
    cuda_stage.load_pipeline(paths, plan, [turbo, own])
    assert pairs == [("turbo", {"alpha": 1.0, "hotload": True}), ("own", {"alpha": 0.8, "hotload": True})]
    with pytest.raises(RuntimeError, match="Only 1 of the 2 layers"):
        cuda_stage.load_pipeline(paths, plan, [{**own, "path": "bad"}])


# The notes of the real files: 8 for three of the Turbo LoRAs, 128 for start/end frames in 4 steps.
@pytest.mark.parametrize("alpha, strength", [("8", 0.0625), ("128", 1.0)])
def test_turbo_copy_carries_the_strength_its_file_gives(tmp_path, cancel, alpha, strength):
    source = turbo_file(tmp_path / "source.safetensors", {"alpha": alpha})
    copy = cuda.turbo_copy(version("int8-cuda"), source, tmp_path, cancel)
    assert copy["strength"] == 1.0 and copy["layers"] == 1
    [part] = lora_files.read(tmp_path / "turbo.safetensors").parts
    assert part.name == "blocks.0.attn.qkv_proj" and part.rank == 384
    assert part.scale == strength


def test_a_turbo_lora_that_does_not_fit_completely_is_refused(tmp_path, cancel):
    source = turbo_file(tmp_path / "source.safetensors", {"alpha": "8"}, extra="transformer_blocks.99.attn.to_q")
    with pytest.raises(lora_files.LoraError, match="completely"):
        cuda.turbo_copy(version("int8-cuda"), source, tmp_path, cancel)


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

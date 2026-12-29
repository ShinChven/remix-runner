"""The NVIDIA backend, as far as it can be checked without a GPU.

The last tests run against the real DiffSynth-Studio when it is installed, with stand-ins for the
weights: uv run --with diffsynth==2.2.5 pytest tests/test_cuda.py
"""

import importlib.util
import json
import sys

import pytest
from PIL import Image

from remix_runner import hardware
from remix_runner.deploy import Deployer
from remix_runner.errors import Cancelled, GenerationFailed, RunnerError
from remix_runner.models import find_version
from remix_runner.models.base import GenerateRequest
from remix_runner.models.minimax_h3_image import cuda, cuda_stage
from remix_runner.protocol import Hardware

MODEL, CUDA = find_version("minimax-h3-image@int8-cuda")
LINUX = Hardware(platform="linux-x86_64", device="NVIDIA A100", memory_gb=83)
A100 = hardware.Gpu("GPU-1", "NVIDIA A100-SXM4-40GB", 40.0, (8, 0))
needs_library = pytest.mark.skipif(importlib.util.find_spec("diffsynth") is None, reason="needs DiffSynth-Studio")


def gpu(monkeypatch, found):
    monkeypatch.setattr(cuda, "nvidia_gpu", lambda: found)
    monkeypatch.setattr(cuda, "library_problem", lambda: None)


def test_catalogue():
    paths = {f.path for f in CUDA.files}
    assert {f"{name}.safetensors" for name in
            (cuda_stage.DIT, cuda_stage.TEXT_ENCODER, cuda_stage.VAE, cuda_stage.HEADS)} <= paths
    assert {f"{cuda_stage.DIT}.json", f"{cuda_stage.TEXT_ENCODER}.json", "processor/tokenizer.json"} <= paths
    assert 47e9 < CUDA.total_bytes < 48e9
    assert CUDA.experimental and "experimental" in MODEL.manifest(CUDA).name
    _, int8 = find_version("minimax-h3-image@int8")
    assert MODEL.manifest(int8).name == int8.name


@pytest.mark.parametrize("found, machine, words", [
    (A100, LINUX, None),
    (hardware.Gpu("GPU-1", "NVIDIA L4", 22.5, (8, 9)), LINUX, None),
    (hardware.Gpu("GPU-1", "Tesla T4", 15.0, (7, 5)), LINUX, "compute capability 8.0"),
    (hardware.Gpu("GPU-1", "NVIDIA RTX 3080", 10.0, (8, 6)), LINUX, "24 GB"),
    (None, LINUX, "nvidia-smi found none"),
    (A100, LINUX.model_copy(update={"memory_gb": 12}), "30 GB of memory"),
    (A100, Hardware(platform="macos-arm64", device="Apple M1 Max", memory_gb=64), "NVIDIA GPU"),
])
def test_machine_check(monkeypatch, found, machine, words):
    gpu(monkeypatch, found)
    problems = MODEL.check_machine(CUDA, machine)
    assert (words is None and not problems) or words in problems[0]


def test_missing_library_is_named():
    if importlib.util.find_spec("diffsynth") is None:
        assert "uv sync --extra cuda" in cuda.library_problem()


def test_unsuitable_machine_stops_before_any_download(monkeypatch, store):
    gpu(monkeypatch, hardware.Gpu("GPU-1", "Tesla T4", 15.0, (7, 5)))
    monkeypatch.setattr("remix_runner.deploy.detect", lambda: LINUX)
    monkeypatch.setattr("remix_runner.deploy.httpx", None)  # Any request would fail loudly.
    import threading
    with pytest.raises(RunnerError, match="compute capability"):
        Deployer(store, progress=lambda *a: None, cancel=threading.Event()).deploy(MODEL, CUDA)


def test_nvidia_smi_is_read(monkeypatch, tmp_path):
    tool = tmp_path / "nvidia-smi"
    tool.write_text('#!/bin/sh\necho "$1" > "$0.args"\necho "GPU-abc, NVIDIA L4, 23034, 8.9"\n')
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    found = hardware.nvidia_gpu()
    assert (found.id, found.name, found.compute) == ("GPU-abc", "NVIDIA L4", (8, 9))
    assert 22.4 < found.memory_gb < 22.6
    assert (tmp_path / "nvidia-smi.args").read_text().strip() == "--id=3"
    tool.write_text("#!/bin/sh\necho 'No devices were found'\nexit 6\n")
    assert hardware.nvidia_gpu() is None


def test_memory_plan():
    big = hardware.Gpu("GPU-1", "NVIDIA H100", 79.6, (9, 0))
    assert cuda.memory_plan(big, 200) == {"image_model": "gpu", "text_encoder": "gpu", "gpu_limit_gb": None}
    assert cuda.memory_plan(A100, 83) == {"image_model": "memory", "text_encoder": "memory", "gpu_limit_gb": 36.0}
    small = hardware.Gpu("GPU-1", "NVIDIA L4", 22.5, (8, 9))
    assert cuda.memory_plan(small, 32) == {"image_model": "memory", "text_encoder": "disk", "gpu_limit_gb": 18.5}


FAKE_STAGE = """
import json, os, sys, time
from pathlib import Path
from PIL import Image
work = Path(sys.argv[1])
asked = json.loads((work / "request.json").read_text())
assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-1" and os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] == "true"
assert "DIFFSYNTH_ATTENTION_IMPLEMENTATION" not in os.environ
def say(**message): print(json.dumps(message), flush=True)
say(stage="text")
if "crash" in asked["prompt"]:
    raise ValueError("cannot read " + asked["prompt"])
for step in range(len(asked["references"]) + 1 if asked["references"] else 0):
    say(stage="references", step=step, total=len(asked["references"]))
for step in range(7):
    say(stage="denoise", step=step, total=6)
if "wait" in asked["prompt"]:
    time.sleep(60)
say(stage="decode")
Image.new("RGB", (asked["width"], asked["height"]), "red").save(work / "image.png")
say(peak_gpu_bytes=5)
"""


@pytest.fixture
def fake_library(monkeypatch, tmp_path):
    script = tmp_path / "fake_stage.py"
    script.write_text(FAKE_STAGE)
    real = cuda.run_stage
    monkeypatch.setattr(cuda, "run_stage", lambda command, **options: real(
        [sys.executable, str(script), command[-1]], **options))
    monkeypatch.setenv("DIFFSYNTH_ATTENTION_IMPLEMENTATION", "something")
    gpu(monkeypatch, A100)


def request(tmp_path, prompt="A cup", references=()):
    return GenerateRequest(prompt, 512, 500, 7, tmp_path / "out.png", tuple(references))


def test_progress_and_result(fake_library, tmp_path, cancel):
    picture = tmp_path / "ok.png"
    Image.new("RGB", (64, 64)).save(picture)
    seen = []
    result = MODEL.generate(CUDA, tmp_path, request(tmp_path, references=[picture]), seen.append, cancel)
    assert [(p.stage, p.step, p.total) for p in seen] == [
        ("text", None, None), ("references", 0, 1), ("references", 1, 1),
        *(("denoise", step, 6) for step in range(7)), ("decode", None, None),
    ]
    assert list(result.stage_seconds) == ["text", "references", "denoise", "decode"]
    with Image.open(result.path) as image:
        assert image.size == (512, 500)


def test_errors_never_show_the_prompt(fake_library, tmp_path, cancel):
    with pytest.raises(GenerationFailed) as caught:
        MODEL.generate(CUDA, tmp_path, request(tmp_path, "crash my secret"), lambda p: None, cancel)
    assert "secret" not in str(caught.value) and "[hidden]" in str(caught.value)


def test_cancel_partway(fake_library, tmp_path, cancel):
    def stop_at_two(progress):
        if progress.step == 2:
            cancel.set()

    with pytest.raises(Cancelled):
        MODEL.generate(CUDA, tmp_path, request(tmp_path, "wait"), stop_at_two, cancel)
    assert not (tmp_path / "out.png").exists()


# Against the real library.


@needs_library
def test_library_hooks_still_exist():
    cuda_stage.check_hooks()


@needs_library
@pytest.mark.parametrize("plan", [cuda.memory_plan(A100, 83), cuda.memory_plan(A100, 32)])
def test_files_are_set_up_like_the_library_recipe(tmp_path, plan):
    import torch

    configs = cuda_stage.model_configs(tmp_path, plan)
    assert [c.path.removeprefix(f"{tmp_path}/") for c in configs] == [
        "models/dit_8bit_int8.safetensors", "models/MiniMax-H3/text_encoder_int8_convrot.safetensors",
        "pdd_fused_heads.safetensors", "models/vae_int8.safetensors",
    ]
    streamed = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu", "onload_dtype": torch.bfloat16,
        "onload_device": "cpu", "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    }
    from_disk = streamed | dict.fromkeys(("offload_dtype", "offload_device", "onload_dtype", "onload_device"), "disk")
    assert configs[0].vram_config() == configs[2].vram_config() == configs[3].vram_config() == streamed
    assert configs[1].vram_config() == (from_disk if plan["text_encoder"] == "disk" else streamed)


@needs_library
def test_the_packing_description_is_registered(tmp_path):
    from diffsynth.configs import MODEL_CONFIGS

    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "dit_8bit_int8.json").write_text(json.dumps({"model_hash": "made-up"}))
    config = cuda_stage.model_configs(tmp_path, cuda.memory_plan(A100, 83))[0]
    try:
        config.download_if_necessary()  # With a path set, this only reads the description.
        assert MODEL_CONFIGS[-1] == {"model_hash": "made-up"}
    finally:
        MODEL_CONFIGS[:] = [c for c in MODEL_CONFIGS if c["model_hash"] != "made-up"]


@needs_library
@pytest.mark.parametrize("count", [0, 2])
def test_the_real_pipeline_reports_every_step(tmp_path, count):
    """The library's own pipeline and scheduler, with small stand-ins for the networks."""
    import torch
    from diffsynth.pipelines import minimax_h3_image as library

    class Vae(torch.nn.Module):
        spatial_compression_ratio = 16
        latents_mean, latents_std = torch.zeros(1, 24), torch.ones(1, 24)

        def encode(self, pixels, **_):
            shape = (1, 24, pixels.shape[-2] // 16, pixels.shape[-1] // 16)
            return type("Posterior", (), {"mean": torch.zeros(shape), "std": torch.ones(shape)})

        def decode(self, latents, **_):
            return torch.zeros(1, 3, latents.shape[-2] * 16, latents.shape[-1] * 16)

    pipe = library.MiniMaxH3ImagePipeline(device="cpu", torch_dtype=torch.float32)
    calls = []
    pipe.vae, pipe.pdd_heads = Vae(), None
    pipe.dit = lambda x, pdd_step_index, **_: calls.append(pdd_step_index) or torch.zeros_like(x)
    embedder = next(u for u in pipe.units if isinstance(u, library.MiniMaxH3ImageUnit_PromptEmbedder))

    def embed(pipe, prompt, vision_images, max_sequence_length):
        assert prompt == "A cup" and len(vision_images or []) == count
        return {"prompt_embeds": torch.zeros(1, 3, 8), "text_token_tags": torch.ones(3, dtype=torch.long)}

    embedder.process = embed
    pictures = []
    for number in range(count):
        pictures.append(str(tmp_path / f"{number}.png"))
        Image.new("RGB", (64, 48)).save(pictures[-1])
    sent = []
    image = cuda_stage.render(
        pipe, {"prompt": "A cup", "references": pictures, "width": 512, "height": 384, "seed": 7}, sent.append)
    assert image.size == (512, 384)
    assert calls == list(range(6))  # One of the six output heads per step.
    assert sent == [
        *({"stage": "references", "step": step, "total": count} for step in range(count + 1) if count),
        *({"stage": "denoise", "step": step, "total": 6} for step in range(7)), {"stage": "decode"},
    ]

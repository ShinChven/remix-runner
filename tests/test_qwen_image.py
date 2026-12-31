"""Qwen-Image-2.1. The Mac side runs against a fake mlx-serve, the NVIDIA side without a GPU or weights.

To also check the NVIDIA side against the real library: uv run --with diffsynth==2.2.5 pytest tests/test_qwen_image.py
"""

import base64
import dataclasses
import importlib.util
import io
import json
import os
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from lora_data import pair, write
from PIL import Image

from remix_runner import hardware
from remix_runner.errors import Cancelled, GenerationFailed, InvalidRequest
from remix_runner.lora_files import BASES, read
from remix_runner.models import find_version
from remix_runner.models.base import GenerateRequest, LoraUse
from remix_runner.models.minimax_h3_image.manifest import render_size
from remix_runner.models.minimax_h3_video import cuda as shared_cuda
from remix_runner.models.qwen_image import common, cuda, cuda_stage
from remix_runner.models.qwen_image.manifest import ASPECT_RATIOS, QUALITIES, SMALL, TURBO_SIGMAS, output_size
from remix_runner.protocol import Hardware

MODEL, TURBO = find_version("qwen-image-2.1@turbo-int8")
_, STANDARD = find_version("qwen-image-2.1@int8")
_, TURBO_CUDA = find_version("qwen-image-2.1@turbo-bf16-cuda")
_, STANDARD_CUDA = find_version("qwen-image-2.1@bf16-cuda")
needs_library = pytest.mark.skipif(importlib.util.find_spec("diffsynth") is None, reason="needs DiffSynth-Studio")
GPU = hardware.Gpu("GPU-1", "NVIDIA GeForce RTX 4090", 24.0, (8, 9))

FAKE_ENGINE = """#!{python}
import base64, io, json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from PIL import Image

model = Path(sys.argv[sys.argv.index("--model") + 1])

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["content-length"])))
        for path in asked.get("lora_paths", []):
            assert Path(path).is_file()
        (model / "asked.json").write_text(json.dumps({{"path": self.path, "pid": os.getpid(), **asked}}))
        if "refuse" in asked["prompt"]:
            self.send_response(400); self.end_headers()
            self.wfile.write(json.dumps({{"error": {{"message": "no room for " + asked["prompt"]}}}}).encode())
            return
        self.send_response(200); self.end_headers()
        def say(**message):
            self.wfile.write(b"data: " + json.dumps(message).encode() + b"\\n\\n"); self.wfile.flush()
        say(type="progress", stage="Encoding prompt", step=0, total=asked["steps"])
        for step in range(1, asked["steps"] + 1):
            say(type="progress", stage="Generating", step=step, total=asked["steps"])
            if "slow" in asked["prompt"]: time.sleep(60)
        say(type="progress", stage="Decoding image", step=asked["steps"], total=asked["steps"])
        out = io.BytesIO()
        Image.new("RGB", tuple(map(int, asked["size"].split("x"))), "red").save(out, "PNG")
        say(type="complete", data=[{{"b64_json": base64.b64encode(out.getvalue()).decode()}}])

HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
"""


@pytest.fixture
def files(tmp_path):
    """A model folder whose engine archive holds a fake mlx-serve."""
    folder = tmp_path / "model"
    program = tmp_path / "build" / "mlx-serve-macos-arm64" / "mlx-serve"
    program.parent.mkdir(parents=True)
    program.write_text(FAKE_ENGINE.format(python=sys.executable))
    program.chmod(0o755)
    archive = folder / next(f.path for f in TURBO.files if f.path.startswith("engine/"))
    archive.parent.mkdir(parents=True)
    with tarfile.open(archive, "w:gz") as out:
        out.add(program.parent, "mlx-serve-macos-arm64")
    return folder


@pytest.fixture
def picture(tmp_path):
    path = tmp_path / "tall.webp"
    Image.new("RGB", (64, 200), "red").save(path)
    return path


@pytest.fixture
def lora(tmp_path):
    layers = pair("diffusion_model.transformer_blocks.0.img_mlp.gate_up", 24576, 4096)
    return LoraUse(write(tmp_path / "style.safetensors", layers), 0.7, "style")


def request(tmp_path, prompt="A cup", size=(672, 378), **more):
    return GenerateRequest(prompt, *size, 7, tmp_path / "out.png", **more)


def asked_of(files):
    return json.loads((files / "asked.json").read_text())


def test_sizes():
    for ratio in ASPECT_RATIOS:
        across, down = map(int, ratio.split(":"))
        for quality in (*QUALITIES, SMALL):
            width, height = output_size(ratio, quality)
            assert width * down == height * across
            assert all(256 <= side <= 2048 for side in render_size(width, height))
    assert output_size("9:16", "2K") == (1152, 2048)
    for bad in (("3:1", "2K"), ("1:1", "4K")):
        with pytest.raises(InvalidRequest):
            output_size(*bad)


@pytest.mark.parametrize("version", MODEL.versions.values(), ids=lambda v: v.id)
def test_every_version_makes_and_edits_images_and_takes_loras(version):
    offer = MODEL.manifest(version).to_json()
    assert offer["category"] == "image" and offer["outputs"] == ["image"] and "experimental" in offer["name"]
    assert offer["options"]["qualities"] == ["1K", "2K"] and offer["options"]["supportsReferenceImages"]
    assert offer["inputLimits"] == {"maxFiles": 10, "image": {"maxFiles": 10, "roles": ["reference"]}}
    assert SMALL in MODEL.manifest(version, small_images=True).options.qualities
    assert version.lora_base == "qwen-image-2.1"
    paths = {item.path for item in version.files}
    assert len(paths) == len(version.files)
    assert any(path.startswith("engine/") for path in paths) is (version.backend == "mlx")


def test_both_nvidia_versions_share_everything_but_the_image_model():
    ours, theirs = ({(f.path, f.sha256) for f in version.files} for version in (TURBO_CUDA, STANDARD_CUDA))
    other = {path for path, _ in ours ^ theirs}
    assert len(other) == 2 and all(path.startswith("transformer/") for path in other)


def test_a_mac_image(files, tmp_path, cancel, lora):
    seen = []
    result = MODEL.generate(TURBO, files, request(tmp_path, loras=(lora,)), seen.append, cancel)
    with Image.open(result.path) as image:
        assert image.size == (672, 378) and image.format == "PNG"
    asked = asked_of(files)
    assert asked["path"] == "/v1/images/generations" and asked["size"] == "672x384" and asked["steps"] == 8
    assert asked["lora_scales"] == [0.7] and len(asked["lora_paths"]) == 1
    assert "mode" not in asked and "image" not in asked
    assert [p.step for p in seen if p.stage == "denoise"] == list(range(1, 9))
    assert list(result.stage_seconds) == ["text", "denoise", "decode"]


def test_a_mac_edit(files, tmp_path, cancel, picture):
    asked = request(tmp_path, "Put <Picture 1> on <Picture 2>", references=(picture, picture, picture), steps=3)
    MODEL.generate(STANDARD, files, asked, lambda p: None, cancel)
    sent = asked_of(files)
    assert sent["prompt"] == "Put <image1> on <image2>"  # The names this model knows.
    assert sent["mode"] == "edit" and len(sent["ref_images"]) == 2 and sent["steps"] == 3
    with Image.open(io.BytesIO(base64.b64decode(sent["image"]))) as image:
        assert image.format == "PNG" and image.size == (64, 200)
    assert "lora_paths" not in sent


def test_an_error_never_shows_the_prompt(files, tmp_path, cancel, picture):
    asked = request(tmp_path, "refuse <Picture 1>", references=(picture,))
    with pytest.raises(GenerationFailed, match="no room for") as error:
        MODEL.generate(TURBO, files, asked, lambda p: None, cancel)
    assert "refuse" not in str(error.value).replace("refused the job", "")


def test_cancelling_stops_the_engine(files, tmp_path, cancel):
    with pytest.raises(Cancelled):
        MODEL.generate(TURBO, files, request(tmp_path, "slow"),
                       lambda p: cancel.set() if p.stage == "denoise" else None, cancel)
    with pytest.raises(ProcessLookupError):
        os.kill(asked_of(files)["pid"], 0)
    assert not (tmp_path / "out.png").exists()


@pytest.mark.parametrize("version", [TURBO, TURBO_CUDA], ids=lambda v: v.id)
def test_bad_requests_are_refused_on_both(monkeypatch, tmp_path, cancel, picture, version):
    monkeypatch.setattr(cuda, "library_problem", lambda precision: None)
    good = request(tmp_path)
    for change, message in (
        ({"prompt": " "}, "empty"), ({"prompt": "Edit <Picture 1>"}, "Picture 1"),
        ({"references": (picture,) * 11}, "at most 10"), ({"width": 2080}, "2048"), ({"steps": 20}, "8 steps"),
    ):
        with pytest.raises(InvalidRequest, match=message):
            MODEL.generate(version, tmp_path, dataclasses.replace(good, **change), lambda p: None, cancel)


@pytest.mark.parametrize("memory_gb, compute, fits", [(12, (8, 6), True), (15, (7, 5), True), (8, (8, 6), False)])
def test_which_cards_can_run_it(monkeypatch, memory_gb, compute, fits):
    monkeypatch.setattr(shared_cuda, "nvidia_gpu", lambda: hardware.Gpu("GPU-1", "A card", memory_gb, compute))
    monkeypatch.setattr(shared_cuda, "library_problem", lambda precision: None)
    machine = Hardware(platform="linux-x86_64", device="NVIDIA", memory_gb=32)
    assert (MODEL.check_machine(TURBO_CUDA, machine) == []) is fits
    assert "macos-arm64" in MODEL.check_machine(TURBO, machine)[0]


@pytest.mark.parametrize("version, steps, sigmas", [(TURBO_CUDA, 8, list(TURBO_SIGMAS)), (STANDARD_CUDA, 40, None)],
                         ids=["turbo", "standard"])
def test_an_nvidia_job_reaches_the_stage(monkeypatch, tmp_path, cancel, picture, lora, version, steps, sigmas):
    monkeypatch.setattr(cuda, "nvidia_gpu", lambda: GPU)
    monkeypatch.setattr(cuda, "library_problem", lambda precision: None)
    monkeypatch.setattr(cuda, "memory_plan", lambda paths, gpu, memory, pixels: {"pixels": pixels})
    asked = {}

    def run_stage(command, **options):
        assert command[-2] == "remix_runner.models.qwen_image.cuda_stage"
        assert options["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-1"
        work = Path(command[-1])
        asked.update(json.loads((work / "request.json").read_text()))
        asked["layers"] = [part.name for part in read(Path(asked["loras"][0]["path"])).parts]
        options["on_message"]({"stage": "denoise", "step": 1, "total": steps})
        Image.new("RGBA", (asked["width"], asked["height"])).save(work / "image.png")

    monkeypatch.setattr(common, "run_stage", run_stage)
    result = MODEL.generate(version, tmp_path, request(tmp_path, references=(picture,), loras=(lora,)),
                            lambda p: None, cancel)
    with Image.open(result.path) as image:
        assert image.size == (672, 378)
    assert (asked["steps"], asked["sigmas"]) == (steps, sigmas)
    assert asked["plan"] == {"pixels": 672 * 384}
    assert {part: len(asked["paths"][part]) for part in ("dit", "text", "vae")} == {"dit": 2, "text": 4, "vae": 1}
    # The names the library's own layers have, or it would skip them.
    assert asked["layers"] == ["transformer_blocks.0.img_mlp.gate_layer", "transformer_blocks.0.img_mlp.proj"]
    assert asked["loras"][0]["layers"] == 2 and asked["loras"][0]["strength"] == 0.7


def test_memory_plan(tmp_path):
    paths = {}
    for part, size in (("dit", 13), ("text", 16), ("vae", 1)):
        paths[part] = [str(tmp_path / part)]
        with open(paths[part][0], "wb") as out:
            out.truncate(size * 1024**3)
    big = 2048 * 2048
    assert cuda.memory_plan(paths, 24.0, 64, 0) == {
        "text_encoder": "memory", "gpu_limit_gb": 20.0, "remember_references": True}
    assert cuda.memory_plan(paths, 24.0, 32, big) == {
        "text_encoder": "disk", "gpu_limit_gb": 10.0, "remember_references": True}
    assert cuda.memory_plan(paths, 24.0, 64, 2 * big)["remember_references"] is False


def test_stages_are_reported_in_order(picture):
    class Pipe:
        vae = SimpleNamespace(encode=lambda image: "latents", decode=lambda latents: "image")

        def __call__(self, *, progress_bar_cmd, **asked):
            self.asked = asked
            for image in asked["edit_image"] or ():
                self.vae.encode(image)
            list(progress_bar_cmd(range(2)))
            return self.vae.decode("latents")

    pipe, sent = Pipe(), []
    job = {"prompt": "a", "width": 64, "height": 64, "seed": 1, "steps": 2, "sigmas": None,
           "references": [str(picture)] * 2, "plan": {"remember_references": False}}
    assert cuda_stage.render(pipe, job, sent.append) == "image"
    assert pipe.asked["use_kv_cache"] is False and len(pipe.asked["edit_image"]) == 2
    order = [message["stage"] for message in sent]
    assert list(dict.fromkeys(order)) == ["references", "text", "denoise", "decode"]
    assert sent[-2] == {"stage": "denoise", "step": 2, "total": 2}


# Against the real library.


@needs_library
def test_the_library_still_has_what_we_use():
    import torch
    from diffsynth.models.qwen_image_21_dit import QwenImage21DiT

    cuda_stage.check_hooks()
    with torch.device("meta"):
        model = QwenImage21DiT()
    layers = {name: (layer.out_features, layer.in_features)
              for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear)}
    assert BASES["qwen-image-2.1"].layers.items() <= layers.items()


@needs_library
@pytest.mark.parametrize("where", ["memory", "disk"])
def test_files_are_set_up_like_the_library_recipe(where):
    paths = {"dit": ["a-1", "a-2"], "text": ["b-1", "b-2"], "vae": ["c"]}
    dit, text, vae = cuda_stage.model_configs(paths, {"text_encoder": where})
    assert (dit.path, text.path, vae.path) == (["a-1", "a-2"], ["b-1", "b-2"], "c")
    assert dit.offload_device == vae.offload_device == "cpu"
    assert text.offload_device == text.onload_device == {"memory": "cpu", "disk": "disk"}[where]


@needs_library
@pytest.mark.parametrize("count, sigmas", [(0, list(TURBO_SIGMAS)), (2, None)])
def test_the_real_pipeline_reports_every_step(picture, count, sigmas):
    """The library's own pipeline and scheduler, with small stand-ins for the networks."""
    import torch
    from diffsynth.pipelines import qwen_image_21 as library

    class Vae(torch.nn.Module):
        def encode(self, image, **_):
            return torch.zeros(1, 64, image.shape[-2] // 16, image.shape[-1] // 16)

        def decode(self, latents, **_):
            return torch.zeros(1, 4, latents.shape[-2] * 16, latents.shape[-1] * 16)

    pipe, times = library.QwenImage21Pipeline(device="cpu", torch_dtype=torch.float32), []
    pipe.vae, pipe.dit = Vae(), SimpleNamespace(transformer_blocks=[None] * 2)
    pipe.model_fn = lambda latents, timestep, **_: times.append(float(timestep)) or torch.zeros_like(latents)
    sent = []
    job = {"prompt": "a", "width": 96, "height": 64, "seed": 1, "steps": 8, "sigmas": sigmas,
           "references": [str(picture)] * count, "plan": {"remember_references": True}}
    image = cuda_stage.render(pipe, job, sent.append)
    assert image.size == (96, 64) and image.mode == "RGBA"
    assert [m["step"] for m in sent if m["stage"] == "denoise"] == list(range(9))
    assert [m["step"] for m in sent if m["stage"] == "references"] == [0, 1, 1, 2][:2 * count]
    if sigmas:
        assert times == pytest.approx([1000 * sigma for sigma in sigmas], rel=1e-3)

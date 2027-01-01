import json
import shutil
import threading
import time
from types import SimpleNamespace

import pytest
from fake_server import SECRET, FakeServer
from PIL import Image

from remix_runner import client as client_module
from remix_runner import worker as worker_module
from remix_runner.cache import InputCache
from remix_runner.client import Client, Refused, check_url, server_address
from remix_runner.config import Settings
from remix_runner.errors import Cancelled, GenerationFailed, InvalidRequest, RunnerError
from remix_runner.models.base import GenerateResult, Progress
from remix_runner.protocol import InputLimits, MediaLimit, ModelManifest, ModelOptions
from remix_runner.worker import Worker


class FakeModel:
    """Six steps of `step_seconds`, without a GPU."""

    id = "fake"

    def __init__(self):
        self.version = SimpleNamespace(key="fake@v1", id="v1", name="Fake", revision="r1", lora_base=None)
        self.versions = {"v1": self.version}
        self.step_seconds = 0.01
        self.requests = []
        self.references = []
        self.fail_with = None
        self.cancelled = threading.Event()
        self.rendering = threading.Event()

    def manifest(self, version, *, small_images=False):
        return ModelManifest(
            id="fake", name="Fake", category="image", version="v1", revision="r1", backend="mlx",
            options=ModelOptions(aspect_ratios=["1:1"], qualities=["2K"], supports_reference_images=True),
            input_limits=InputLimits(max_files=2, image=MediaLimit(max_files=2, roles=["reference"])),
            outputs=["image"],
        )

    def check_machine(self, version, hardware):
        return []

    def output_size(self, ratio, quality):
        return 64, 64

    def generate(self, version, files, request, progress, cancel):
        self.requests.append(request)
        self.references.append([path.read_bytes() for path in request.references])
        self.rendering.set()
        for step in range(1, 7):
            if cancel.wait(self.step_seconds):
                self.cancelled.set()
                raise Cancelled
            progress(Progress("denoise", step, 6))
        if self.fail_with:
            raise self.fail_with
        Image.new("RGB", (64, 64), "red").save(request.output, format="PNG")
        return GenerateResult(request.output, 64, 64, request.seed, {"denoise": 0.1})


class FakeStore:
    def __init__(self, root):
        self.root = root
        revision = SimpleNamespace(problem=lambda: None)
        self.deployment = SimpleNamespace(active=True, current="r1", revisions={"r1": revision})

    def read(self):
        return {"fake@v1": self.deployment}

    def in_use(self, version):
        import contextlib
        return contextlib.nullcontext("files")

    def lock(self, name, *, shared=False, wait=True):
        import contextlib
        return contextlib.nullcontext()


@pytest.fixture
def server():
    server = FakeServer()
    yield server
    server.close()


@pytest.fixture
def model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(worker_module, "MODELS", {"fake": model})
    monkeypatch.setattr(worker_module, "all_versions", lambda: [(model, model.version)])
    monkeypatch.setattr(worker_module, "RECONNECT_SECONDS", 0.5)
    monkeypatch.setattr(worker_module, "EVENTS_EVERY_SECONDS", 0.05)
    return model


@pytest.fixture
def lines():
    return []


@pytest.fixture
def make(server, model, lines, tmp_path):
    running = []

    def make(secret=SECRET, **settings):
        console = SimpleNamespace(say=lines.append, progress=lambda p: None, restart=lambda: None)
        client = Client(server.url, "runner_1", secret)
        cache = InputCache(tmp_path / "inputs", 10_000_000)
        store = FakeStore(tmp_path / "models")
        worker = Worker(client, cache, store, Settings(tmp_path, **settings), "install-1", console)
        worker.result = None

        def run():
            try:
                worker.run()
                worker.result = "ended"
            except RunnerError as error:
                worker.result = error

        worker.thread = threading.Thread(target=run)
        worker.thread.start()
        running.append(worker)
        return worker

    yield make
    for worker in running:
        worker.stop_now()
        worker.thread.join(15)
        worker.client.close()
        assert not worker.thread.is_alive()


def wait_for(check, seconds=8):
    deadline = time.monotonic() + seconds
    while not (value := check()):
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)
    return value


PNG_A, PNG_B = b"image a" * 100, b"image b" * 90


def test_a_task_is_rendered_uploaded_and_completed_once(server, model, make):
    server.add_task(files=[PNG_A, PNG_B])
    make()
    wait_for(lambda: server.completed)
    id, done = server.completed[0]
    assert id == "task-1" and done["attempt"] == 1 and (done["width"], done["height"]) == (64, 64)
    assert done["seed"] == model.requests[0].seed and done["stageSeconds"] == {"denoise": 0.1}
    assert server.uploads["task-1"][0].startswith(b"\x89PNG")
    assert model.references == [[PNG_A, PNG_B]]
    wait_for(lambda: not model.requests[0].output.exists())

    events = server.events["task-1"]
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    steps = [(e["stage"], e.get("step")) for e in events if e["kind"] == "progress"]
    assert steps == [("inputs", 1), ("inputs", 2), *[("denoise", n) for n in range(1, 7)], ("upload", None)]
    assert "secret prompt" not in str(events)
    # Signed links never see the token.
    assert server.link_tokens == [None, None]
    assert server.sessions[0]["models"][0]["inputLimits"]["image"] == {"maxFiles": 2, "roles": ["reference"]}


def test_ten_variations_download_a_reference_once(server, make):
    for number in range(10):
        server.add_task(f"task-{number}", files=[PNG_A])
    make()
    wait_for(lambda: len(server.completed) == 10)
    assert len([path for _, path in server.requests if path.startswith("/storage/")]) == 1


@pytest.mark.parametrize("storage", ["expired", "unsafe", "damaged-once"])
def test_a_link_that_does_not_work_is_replaced(server, model, make, storage):
    server.storage = storage
    server.add_task(files=[PNG_A])
    make()
    wait_for(lambda: server.completed)
    assert model.references == [[PNG_A]]


def test_a_cancelled_task_stops_and_the_next_one_runs(server, model, make):
    model.step_seconds = 2
    make()
    server.add_task()
    assert model.rendering.wait(5)
    server.cancel = [{"id": "task-1", "attempt": 1}]
    assert model.cancelled.wait(8)
    model.step_seconds = 0.01
    server.add_task("task-2")
    wait_for(lambda: server.completed)
    assert [id for id, _ in server.completed] == ["task-2"] and not server.failed


def test_a_deleted_task_stops_when_its_events_are_refused(server, model, make):
    model.step_seconds = 0.5
    server.gone.add("task-1")
    server.add_task()
    make()
    assert model.cancelled.wait(5)
    assert not server.completed and not server.failed


def test_a_lost_connection_keeps_the_work_and_its_events(server, model, make):
    model.step_seconds = 0.2
    server.add_task()
    make()
    assert model.rendering.wait(5)
    server.down = True
    time.sleep(2)  # The image is finished while the server is away.
    assert not server.completed
    server.down = False
    wait_for(lambda: server.completed)
    assert len(server.completed) == 1 and len(server.uploads["task-1"]) == 1
    seqs = [e["seq"] for e in server.events["task-1"]]
    assert sorted(set(seqs)) == list(range(1, max(seqs) + 1))


def test_a_forgotten_session_is_opened_again(server, make):
    make()
    wait_for(lambda: server.sessions)
    with server.wake:
        server.session = "someone-else"
        server.wake.notify_all()
    wait_for(lambda: len(server.sessions) >= 2)
    server.add_task()
    wait_for(lambda: server.completed)


def test_an_expired_token_is_renewed(server, make):
    make()
    wait_for(lambda: server.sessions)
    server.valid_token = "rotated away"
    server.add_task()
    wait_for(lambda: server.completed)
    assert server.token_number >= 2


def test_a_refused_credential_ends_the_runner(server, make):
    worker = make(secret="wrong")
    wait_for(lambda: worker.result)
    assert isinstance(worker.result, Refused) and "register" in str(worker.result)


def test_a_credential_in_use_elsewhere_ends_the_runner_after_a_while(server, make, monkeypatch):
    monkeypatch.setattr(worker_module, "CREDENTIAL_WAIT_SECONDS", 0)
    server.credential_in_use = True
    worker = make()
    wait_for(lambda: worker.result)
    assert worker.result.code == "credential_in_use"


def test_the_first_stop_finishes_the_task_and_ends(server, model, make):
    model.step_seconds = 0.1
    server.add_task()
    server.add_task("task-2")
    worker = make()
    assert model.rendering.wait(5)
    worker.stop()
    wait_for(lambda: worker.result)
    assert worker.result == "ended"
    assert [id for id, _ in server.completed] == ["task-1"] and server.session == ""


def test_the_second_stop_returns_the_task(server, model, make):
    model.step_seconds = 5
    server.add_task()
    worker = make()
    assert model.rendering.wait(5)
    worker.stop()
    began = time.monotonic()
    worker.stop_now()
    wait_for(lambda: worker.result)
    assert time.monotonic() - began < 2
    assert [(id, f["code"], f["retryable"]) for id, f in server.failed] == [("task-1", "runner_stopped", True)]


def test_stopping_while_idle_is_quick(server, make):
    worker = make()
    wait_for(lambda: any(path.endswith("/claim") for _, path in server.requests))
    began = time.monotonic()
    worker.stop()
    wait_for(lambda: worker.result)
    assert time.monotonic() - began < 2 and server.session == ""


@pytest.mark.parametrize(("error", "code", "retryable"), [
    (GenerationFailed("The denoise stage failed"), "generation_failed", True),
    (InvalidRequest("The prompt is empty"), "invalid_request", False),
    (ZeroDivisionError("private detail"), "generation_failed", True),
])
def test_a_failure_is_reported_and_the_next_task_runs(server, model, make, error, code, retryable):
    model.fail_with = error
    server.add_task()
    make()
    _, failed = wait_for(lambda: server.failed)[0]
    assert (failed["code"], failed["retryable"]) == (code, retryable)
    assert "private detail" not in failed["message"]
    model.fail_with = None
    server.add_task("task-2")
    wait_for(lambda: server.completed)


@pytest.mark.parametrize(("changes", "message"), [
    ({"inputs": [{"index": 0, "type": "smell", "role": "reference", "mimeType": "x", "bytes": 1, "sha256": "a" * 64}]},
     "does not understand"),
    ({"inputs": [{"index": 0, "type": "image", "role": "first_frame", "mimeType": "image/png", "bytes": 1,
                  "sha256": "a" * 64}]}, "as first frame"),
    ({"output": {"type": "video"}}, "cannot make a video"),
    ({"options": {"quality": "0.5K"}}, "does not offer"),
    ({"options": {"command": "rm"}}, "does not understand"),
])
def test_a_task_outside_the_offer_fails_with_a_clear_message(server, model, make, changes, message):
    server.add_task(**changes)
    make()
    _, failed = wait_for(lambda: server.failed)[0]
    assert message in failed["message"] and failed["retryable"] is False
    assert not model.requests


def test_a_video_task_uploads_an_mp4(server, model, make, monkeypatch):
    offer = ModelManifest(
        id="fake", name="Fake", category="video", version="v1", revision="r1", backend="mlx",
        options=ModelOptions(aspect_ratios=["16:9"], resolutions=["360p", "480p"], durations=[3, 5]),
        input_limits=InputLimits(max_files=0), outputs=["video"],
    )
    sizes = []
    monkeypatch.setattr(model, "manifest", lambda version, *, small_images=False: offer)
    monkeypatch.setattr(model, "output_size", lambda ratio, size: sizes.append((ratio, size)) or (64, 64))
    video = {"output": {"type": "video"}}
    server.add_task("asked", options={"aspectRatio": "16:9", "resolution": "480p", "duration": 5}, **video)
    server.add_task("defaults", options={}, **video)
    server.add_task("too-long", options={"duration": 60}, **video)
    server.add_task("too-big", options={"resolution": "4k"}, **video)
    make()
    wait_for(lambda: len(server.completed) == 2 and len(server.failed) == 2)
    assert [(r.duration, r.output.name) for r in model.requests] == [(5, "result.mp4"), (3, "result.mp4")]
    assert sizes == [("16:9", "480p"), ("16:9", "360p")]
    assert server.upload_types == ["video/mp4", "video/mp4"]
    assert ["does not offer" in failed["message"] for _, failed in server.failed] == [True, True]


def test_a_changed_interval_is_followed(server, make):
    server.heartbeat_seconds = 20
    worker = make()
    wait_for(lambda: worker.timings.heartbeat_seconds == 20)
    wait_for(lambda: server.heartbeats)
    server.heartbeat_seconds = 30
    worker.beat.set()
    wait_for(lambda: worker.timings.heartbeat_seconds == 30)


def test_a_new_model_version_is_offered_without_a_restart(server, make):
    worker = make()
    wait_for(lambda: server.sessions)
    worker.store.deployment.active = False
    wait_for(lambda: len(server.sessions) == 2)
    assert server.sessions[1]["models"] == []


def test_a_notice_is_shown_once(server, make, lines):
    server.notice = "Paused on the Runners page."
    make()
    wait_for(lambda: server.notice in lines)
    assert lines.count(server.notice) == 1


@pytest.mark.parametrize("url", [
    "http://studio.example.com", "ftp://x", "https://user:pw@x.com", "http://127.0.0.1.evil.com", "https://",
])
def test_unsafe_addresses_are_refused(url):
    with pytest.raises(RunnerError):
        check_url(url, "The link")


def test_server_address():
    assert server_address(" https://studio.example.com/ ") == "https://studio.example.com"
    assert server_address("http://localhost:3000") == "http://localhost:3000"
    with pytest.raises(RunnerError):
        server_address("https://studio.example.com/runners")


def test_the_secret_is_not_in_errors_or_reprs(server):
    from remix_runner.credentials import Credential
    assert "hush" not in repr(Credential("https://x.com", "id", "hush"))
    server.down = True
    client = client_module.Client(server.url, "runner_1", "hush")
    with pytest.raises(RunnerError) as caught:
        client.sign_in()
    assert "hush" not in str(caught.value)


def test_frames_reach_the_model_by_role(server, model, make, monkeypatch):
    offer = model.manifest(model.version)
    frames = MediaLimit(max_files=2, roles=["first_frame", "last_frame"])
    offer = offer.model_copy(update={"input_limits": InputLimits(max_files=2, image=frames)})
    monkeypatch.setattr(model, "manifest", lambda version, **_: offer)
    seen = []
    monkeypatch.setattr(model, "generate", lambda version, files, request, progress, cancel: seen.append(
        (request.references, request.first_frame.read_bytes(), request.last_frame.read_bytes())
    ) or FakeModel.generate(model, version, files, request, progress, cancel))
    task = server.add_task(files=[PNG_A, PNG_B])
    task["inputs"][0]["role"], task["inputs"][1]["role"] = "last_frame", "first_frame"
    twice = server.add_task("task-2", files=[PNG_A, PNG_B])
    for item in twice["inputs"]:
        item["role"] = "first_frame"
    make()
    wait_for(lambda: server.completed and server.failed)
    assert seen == [((), PNG_B, PNG_A)]
    assert "one start frame" in server.failed[0][1]["message"]


@pytest.fixture
def lora(model, tmp_path):
    """A LoRA that is already on the machine, for a model that takes LoRAs."""
    model.version.lora_base, model.version.pruned = "ltx-2.5", False
    folder = tmp_path / "models" / "loras" / "neon"
    folder.mkdir(parents=True)
    file = folder / "lora.safetensors"
    file.write_bytes(b"lora")
    (folder / "info.json").write_text(json.dumps({
        "name": "Neon", "sha256": "a" * 64, "bytes": 4, "mtime_ns": file.stat().st_mtime_ns, "bases": ["ltx-2.5"],
        "strength": 0.8, "trigger": "neon style"}))
    return folder


def test_loras_are_offered_and_reach_the_model(server, model, make, lora):
    server.add_task(options={"aspectRatio": "1:1", "quality": "2K", "loras": [{"key": "a" * 64, "strength": 0.5}]})
    make()
    wait_for(lambda: server.completed)
    assert server.sessions[0]["models"][0]["loras"] == {
        "max": 4, "items": [{"key": "a" * 64, "name": "Neon", "strength": 0.8, "trigger": "neon style",
                             "partial": False}]}
    [used] = model.requests[0].loras
    assert (used.path, used.strength, used.name) == (lora / "lora.safetensors", 0.5, "Neon")


def test_a_lora_added_or_removed_is_reported_without_a_restart(server, make, lora):
    make()
    wait_for(lambda: server.sessions)
    shutil.rmtree(lora)
    wait_for(lambda: len(server.sessions) > 1, seconds=15)
    assert server.sessions[-1]["models"][0]["loras"] == {"max": 4, "items": []}


@pytest.mark.parametrize("keys", [["b" * 64], ["a" * 64] * 2, [letter * 64 for letter in "abcde"]])
def test_loras_that_cannot_be_used_fail_the_job(server, model, make, lora, keys):
    server.add_task(options={"loras": [{"key": key, "strength": 1} for key in keys]})
    make()
    wait_for(lambda: server.failed)
    assert not model.requests and "LoRA" in server.failed[0][1]["message"]


def test_a_model_without_loras_refuses_them_and_offers_none(server, model, make):
    server.add_task(options={"loras": [{"key": "a" * 64, "strength": 1}]})
    make()
    wait_for(lambda: server.failed)
    assert "takes no LoRAs" in server.failed[0][1]["message"] and not model.requests
    assert "loras" not in server.sessions[0]["models"][0]


@pytest.fixture
def upscaler(model, monkeypatch):
    """The model as one that enlarges its only input."""
    offer = model.manifest(model.version).model_copy(update={
        "task": "upscale",
        "options": ModelOptions(qualities=["4x", "2x"], supports_reference_images=True),
        "input_limits": InputLimits(max_files=1, image=MediaLimit(max_files=1, roles=["reference"])),
    })
    monkeypatch.setattr(model, "manifest", lambda version, **_: offer)
    monkeypatch.setattr(model, "upscaled_size", lambda source, scale: (
        (len(source.read_bytes()) // 100 * int(scale[0]), 64)), raising=False)
    return model


def test_an_upscale_needs_no_prompt_and_takes_its_size_from_the_file(server, upscaler, make):
    server.add_task("default", files=[PNG_A], prompt="", options={})
    server.add_task("asked", files=[PNG_A], prompt="", options={"quality": "2x"})
    make()
    wait_for(lambda: len(server.completed) == 2)
    assert [(r.scale, r.width, r.prompt) for r in upscaler.requests] == [("4x", 28, ""), ("2x", 14, "")]
    assert server.sessions[0]["models"][0]["task"] == "upscale"


@pytest.mark.parametrize(("files", "options", "message"), [
    ([], {}, "one file at a time"),
    ([PNG_A], {"quality": "8x"}, "Use 4x or 2x"),
])
def test_an_upscale_that_cannot_run_fails_for_good(server, upscaler, make, files, options, message):
    server.add_task(files=files, prompt="", options=options)
    make()
    _, failed = wait_for(lambda: server.failed)[0]
    assert message in failed["message"] and failed["retryable"] is False and not upscaler.requests


def test_a_model_that_makes_something_needs_a_prompt(server, model, make):
    server.add_task(prompt=" ")
    make()
    _, failed = wait_for(lambda: server.failed)[0]
    assert "prompt is empty" in failed["message"] and not model.requests

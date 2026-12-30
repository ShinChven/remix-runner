import dataclasses
import hashlib
import json
import os
import threading
import time

import httpx
import pytest

from remix_runner.deploy import Deployer, set_active
from remix_runner.errors import Cancelled, DeployError, ModelNotReady, RunnerError
from remix_runner.models.base import ModelFile, Version

CONTENT = {"a/weights.bin": b"w" * 9000, "shared.json": b"{}" * 50}


def model_file(path, data):
    return ModelFile(path, len(data), hashlib.sha256(data).hexdigest(),
                     {"modelscope": f"https://one.test/{path}", "huggingface": f"https://two.test/{path}"})


def make_version(id="v1", revision="r1", content=CONTENT):
    return Version("fake", id, "Fake", "mlx", revision, "any", 1, False,
                   tuple(model_file(path, data) for path, data in content.items()))


class FakeModel:
    def check_machine(self, version, hardware):
        return []


class Server:
    """Serves CONTENT, with ranges. `broken` maps a host to what it does wrong."""

    def __init__(self, content=CONTENT):
        self.content, self.broken, self.requests = content, {}, []

    def __call__(self, request):
        self.requests.append(request)
        data = self.content[request.url.path[1:]]
        wrong = self.broken.get(request.url.host)
        if wrong == "down":
            return httpx.Response(503)
        if wrong == "damaged":
            return httpx.Response(200, content=b"x" * len(data))
        if value := request.headers.get("range"):
            start = int(value.removeprefix("bytes=").removesuffix("-"))
            return httpx.Response(206, content=data[start:],
                                  headers={"content-range": f"bytes {start}-{len(data) - 1}/{len(data)}"})
        return httpx.Response(200, content=data)


@pytest.fixture
def server():
    return Server()


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def deployer(store, cancel, server):
    return Deployer(store, cancel=cancel, client=httpx.Client(transport=httpx.MockTransport(server)), retry_seconds=0)


def status(store, version):
    deployment = store.read().get(version.key)
    return (deployment.active, deployment.current) if deployment else None


def deployed(store, version):
    with store.in_use(version) as files:
        return {item.path: (files / item.path).read_bytes() for item in version.files}


def test_a_file_with_one_source_is_found_whatever_source_is_preferred(deployer, store, model, server):
    version = make_version()
    only = dataclasses.replace(version.files[0], sources={"github": "https://three.test/a/weights.bin"})
    version = dataclasses.replace(version, files=(only, version.files[1]))
    deployer.deploy(model, version, "modelscope")
    assert deployed(store, version) == CONTENT
    assert {request.url.host for request in server.requests} == {"one.test", "three.test"}


def test_deploy_downloads_and_activates(deployer, store, model):
    version = make_version()
    deployer.deploy(model, version)
    assert status(store, version) == (True, "r1")
    with store.in_use(version) as files:
        assert (files / "a/weights.bin").read_bytes() == CONTENT["a/weights.bin"]


def test_download_resumes(deployer, store, model, server):
    version = make_version()
    store.blobs.mkdir(parents=True)
    (store.blobs / f"{version.files[0].sha256}.part").write_bytes(CONTENT["a/weights.bin"][:4000])
    deployer.deploy(model, version)
    assert server.requests[0].headers["range"] == "bytes=4000-"
    assert deployed(store, version) == CONTENT


@pytest.mark.parametrize("wrong", ["down", "damaged"])
def test_other_source_is_used_when_one_fails(deployer, store, model, server, wrong):
    server.broken = {"one.test": wrong}
    deployer.deploy(model, make_version())
    assert deployed(store, make_version()) == CONTENT


def test_damaged_everywhere_fails(deployer, store, model, server):
    server.broken = {"one.test": "damaged", "two.test": "damaged"}
    with pytest.raises(DeployError, match="SHA-256"):
        deployer.deploy(model, make_version())
    assert status(store, make_version()) is None


def test_active_version_survives_a_failed_or_stopped_update(deployer, store, model, server, cancel):
    old = make_version()
    deployer.deploy(model, old)
    server.content = {**CONTENT, "a/weights.bin": b"n" * 9000}
    new = make_version(revision="r2", content=server.content)

    server.broken = {"one.test": "down", "two.test": "down"}
    with pytest.raises(DeployError):
        deployer.deploy(model, new)
    assert status(store, old) == (True, "r1")
    server.broken = {}
    cancel.set()
    with pytest.raises(Cancelled):
        deployer.deploy(model, new)
    cancel.clear()
    with store.in_use(old) as files:
        assert (files / "a/weights.bin").read_bytes() == CONTENT["a/weights.bin"]

    deployer.deploy(model, new)
    assert status(store, new) == (True, "r2")
    set_active(store, new, True, "r1")  # Going back is quick.
    assert status(store, old) == (True, "r1")
    set_active(store, new, True, "r2")
    deployer.remove(new, "r1")
    with store.in_use(new) as files:
        assert (files / "a/weights.bin").read_bytes() == b"n" * 9000
    assert {p.name for p in store.blobs.iterdir()} == {f.sha256 for f in new.files} | {old.files[0].sha256}


def test_not_enough_disk_stops_before_downloading(deployer, model, server):
    version = make_version()
    huge = dataclasses.replace(version, files=(dataclasses.replace(version.files[0], bytes=10**18),))
    with pytest.raises(DeployError, match="disk space"):
        deployer.deploy(model, huge)
    assert not server.requests


def folder_with(tmp_path, content=CONTENT):
    folder = tmp_path / "theirs"
    for path, data in content.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(data)
    return folder


def test_import_links_and_never_touches_the_files(deployer, store, model, server, tmp_path):
    folder, version = folder_with(tmp_path), make_version()
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}
    deployer.import_from(model, version, folder)
    assert not server.requests and not store.blobs.exists()  # Nothing downloaded or copied.
    assert status(store, version) == (True, "r1")
    deployer.remove(version)
    assert status(store, version) is None and not store.view(version.key, "r1").exists()
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()} == before


def test_import_can_move_the_files(deployer, store, model, tmp_path):
    folder, version = folder_with(tmp_path), make_version()
    deployer.import_from(model, version, folder)
    deployer.import_from(model, version, folder, move=True)
    assert not [p for p in folder.rglob("*") if p.is_file()]
    with store.in_use(version) as files:
        assert (files / "a/weights.bin").read_bytes() == CONTENT["a/weights.bin"]
    assert deployer.remove(version) == sum(map(len, CONTENT.values()))


def test_moving_in_a_shared_file_leaves_the_other_version_working(deployer, store, model, tmp_path):
    first = make_version()
    deployer.deploy(model, first)
    content = {"b/other.bin": b"o" * 100, "shared.json": CONTENT["shared.json"]}
    folder, second = folder_with(tmp_path, content), make_version("v2", content=content)
    os.utime(folder / "shared.json", ns=(1, 1))
    deployer.import_from(model, second, folder, move=True)
    assert not [p for p in folder.rglob("*") if p.is_file()]
    assert deployed(store, first) == CONTENT and deployed(store, second) == content


def test_import_refuses_damaged_or_missing_files(deployer, model, tmp_path):
    folder = folder_with(tmp_path, {**CONTENT, "shared.json": b"[]" * 50})
    with pytest.raises(DeployError, match="damaged"):
        deployer.import_from(model, make_version(), folder)
    (folder / "shared.json").unlink()
    with pytest.raises(DeployError, match="Missing"):
        deployer.import_from(model, make_version(), folder)


def test_changed_files_are_not_used(deployer, store, model, tmp_path):
    folder, version = folder_with(tmp_path), make_version()
    deployer.import_from(model, version, folder)
    (folder / "shared.json").write_bytes(b"[]" * 50)
    with pytest.raises(ModelNotReady, match="changed"), store.in_use(version):
        pass


def test_shared_files_are_kept_until_the_last_version_goes(deployer, store, model, server):
    server.content = {**CONTENT, "b/other.bin": b"o" * 100}
    first = make_version()
    second = make_version("v2", content={"b/other.bin": b"o" * 100, "shared.json": CONTENT["shared.json"]})
    deployer.deploy(model, first)
    deployer.deploy(model, second)
    assert sum(r.url.path == "/shared.json" for r in server.requests) == 1
    assert deployer.remove(first) == 9000
    with store.in_use(second) as files:
        assert (files / "shared.json").read_bytes() == CONTENT["shared.json"]
    deployer.remove(second)
    assert not list(store.blobs.iterdir())


def test_remove_waits_for_a_running_job(deployer, store, model):
    version, finished = make_version(), []
    deployer.deploy(model, version)
    thread = threading.Thread(target=lambda: (deployer.remove(version), finished.append(time.monotonic())))
    with store.in_use(version) as files:
        thread.start()
        time.sleep(0.4)
        assert not finished and (files / "a/weights.bin").exists()
    thread.join(5)
    assert finished


def test_inactive_versions_are_not_offered(deployer, store, model):
    version = make_version()
    with pytest.raises(ModelNotReady, match="not deployed"), store.in_use(version):
        pass
    deployer.deploy(model, version)
    set_active(store, version, False)
    with pytest.raises(ModelNotReady, match="not active"), store.in_use(version):
        pass
    set_active(store, version, True)
    with store.in_use(version):
        pass


def test_two_deployments_at_once_are_refused(deployer, store, model):
    with store.deploying(), pytest.raises(RunnerError, match="already running"):
        deployer.deploy(model, make_version())


def test_state_from_an_older_runner_still_works(deployer, store, model):
    """It noted whether each revision had passed a test image."""
    version = make_version()
    deployer.deploy(model, version)
    path = store.root / "state.json"
    state = json.loads(path.read_text())
    state["deployments"][version.key]["revisions"]["r1"]["tested"] = False
    path.write_text(json.dumps(state))
    set_active(store, version, True)
    assert deployed(store, version) == CONTENT

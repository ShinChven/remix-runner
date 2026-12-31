import stat
import threading
import time
from types import SimpleNamespace

import pytest
from fake_server import SECRET, FakeServer
from test_worker import FakeModel, wait_for

from remix_runner import authorize as authorize_module
from remix_runner import cli, client, credentials, hardware, service
from remix_runner import worker as worker_module
from remix_runner.authorize import authorize, machine_name
from remix_runner.credentials import Credential
from remix_runner.errors import Cancelled, DeployError, RunnerError


@pytest.fixture
def server(monkeypatch, tmp_path):
    """Its own folders, no Keychain and no waiting, so nothing here touches the user's runner."""
    monkeypatch.setenv("REMIX_RUNNER_CONFIG", str(tmp_path / "config"))
    monkeypatch.setenv("REMIX_RUNNER_DATA", str(tmp_path / "data"))
    for name in (credentials.SERVER, credentials.CLIENT_ID, credentials.CLIENT_SECRET, service.MARK,
                 "COLAB_RELEASE_TAG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(credentials, "has_keychain", lambda: False)
    monkeypatch.setattr(client, "MIN_POLL_SECONDS", 0.01)
    server = FakeServer()
    yield server
    server.close()


def start_arguments(**given):
    return SimpleNamespace(**{"server": None, "name": None, "deploy": None, "source": None, **given})


def test_register_shows_a_link_and_saves_the_credential(server, capsys, tmp_path):
    server.answers = ["authorization_pending", "busy", "slow_down", "approved"]
    server.ends_at = time.mktime((2030, 1, 29, 12, 0, 0, 0, 0, -1))
    assert cli.main(["register", "--server", server.url, "--name", "studio-mac"]) == 0
    shown = capsys.readouterr()
    # On the address the user gave, not the one the server calls itself.
    assert f"{server.url}/authorize/runner?request=abc" in shown.err and "internal" not in shown.err
    assert "until 2030-01-29" in shown.err
    assert SECRET not in shown.err + shown.out and "device-1" not in shown.err + shown.out
    sent = server.authorizations[0]
    assert sent["runner_name"] == "studio-mac" and sent["client_id"] == "remix-runner"
    assert sent["installation_id"] == credentials.installation_id() and int(sent["memory_gb"]) >= 1
    assert "verifier" not in " ".join(sent)

    assert credentials.load() == Credential(server.url, "runner_1", SECRET)
    secret_file = tmp_path / "config" / "secret.json"
    assert stat.S_IMODE(secret_file.stat().st_mode) == 0o600
    assert SECRET not in (tmp_path / "config" / "config.toml").read_text()
    assert SECRET not in (tmp_path / "data" / "logs" / "runner.log").read_text()


def test_registering_again_uses_the_same_server(server):
    for _ in range(2):
        server.answers = ["approved"]
        assert cli.main(["register", *(["--server", server.url] if not server.authorizations else [])]) == 0
    assert len(server.authorizations) == 2
    assert server.authorizations[0]["runner_name"] == machine_name()


def test_an_expired_link_is_replaced_until_someone_answers(server):
    shown = []
    server.answers = ["expired_token", "authorization_pending", "approved"]
    assert authorize(server.url, "x", threading.Event(), shown.append).client_id == "runner_1"
    assert len(server.authorizations) == 2 and sum("/authorize/runner" in line for line in shown) == 2
    # Also when the server stops answering before the link's time is up.
    server.authorize_seconds, server.answers = 0.05, []
    threading.Timer(0.3, server.answers.append, ["approved"]).start()
    assert authorize(server.url, "x", threading.Event(), shown.append)
    assert len(server.authorizations) > 3


def test_declining_ends_it(server, capsys):
    server.answers = ["authorization_pending", "access_denied"]
    assert cli.main(["register", "--server", server.url]) == 1
    assert "Said access_denied" in capsys.readouterr().err
    with pytest.raises(credentials.NotRegistered):
        credentials.load()


def test_ctrl_c_ends_the_wait_at_once(server):
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()
    began = time.monotonic()
    with pytest.raises(Cancelled):
        authorize(server.url, "x", cancel, lambda line: None)
    assert time.monotonic() - began < 5


def test_an_older_server_is_named_as_the_problem(server, monkeypatch):
    route = server.route
    monkeypatch.setattr(server, "route", lambda request, path, query, body: (404, {}) if path == "/authorize/device"
                        else route(request, path, query, body))
    with pytest.raises(RunnerError, match="--client-id"):
        authorize(server.url, "x", threading.Event(), lambda line: None)


def test_a_client_id_and_secret_still_work(server, monkeypatch):
    monkeypatch.setenv(credentials.CLIENT_SECRET, SECRET)
    assert cli.main(["register", "--server", server.url, "--client-id", "runner_2"]) == 0
    monkeypatch.delenv(credentials.CLIENT_SECRET)
    assert credentials.load() == Credential(server.url, "runner_2", SECRET)
    assert not server.authorizations


def test_start_uses_the_saved_credential_and_asks_again_when_it_is_refused(server, monkeypatch):
    settings, cancel, shown = cli.load_settings(), threading.Event(), []

    def credential(**changes):
        server.answers = ["approved"]
        return cli._credential(start_arguments(**{"server": server.url, **changes}), settings, cancel, shown.append)

    credentials.save(Credential(server.url, "runner_0", SECRET))
    assert credential().client_id == credential(server=None).client_id == "runner_0"
    assert not server.authorizations
    # Expired or removed.
    credentials.save(Credential(server.url, "runner_0", "old"))
    assert credential().client_id == "runner_1" and len(server.authorizations) == 1
    # Connected to another server before.
    credentials.save(Credential("https://studio.example.com", "runner_0", SECRET))
    assert credential().client_id == "runner_1" and len(server.authorizations) == 2

    credentials.save(Credential(server.url, "runner_0", "old"))
    monkeypatch.setenv(service.MARK, "1")
    with pytest.raises(client.Refused, match="access has expired. Run: remix-runner register"):
        credential()
    monkeypatch.delenv(service.MARK)
    monkeypatch.setenv(credentials.CLIENT_ID, "runner_9")
    with pytest.raises(RunnerError):
        credential()
    assert len(server.authorizations) == 2


@pytest.fixture
def slow_model(server, monkeypatch):
    """A model that is not on this machine yet. Setting `arrived` ends its download."""
    model = FakeModel()
    model.arrived, model.problem = threading.Event(), None
    ready = SimpleNamespace(problem=lambda: None)
    deployment = SimpleNamespace(active=True, current="r1", revisions={"r1": ready})

    class Store:
        def __init__(self, root):
            self.root = root

        def read(self):
            return {"fake@v1": deployment} if model.arrived.is_set() else {}

    class Deployer:
        def __init__(self, store, *, cancel, **_):
            self.cancel = cancel

        def check(self, model, version):
            pass

        def deploy(self, model, version, source):
            while not model.arrived.wait(0.01):
                if model.problem:
                    raise model.problem
                if self.cancel.is_set():
                    raise Cancelled

    monkeypatch.setattr(cli, "Store", Store)
    monkeypatch.setattr(cli, "Deployer", Deployer)
    monkeypatch.setattr(cli, "find_version", lambda key: (model, model.version))
    monkeypatch.setattr(cli.signal, "signal", lambda *_: None)
    monkeypatch.setattr(worker_module, "all_versions", lambda: [(model, model.version)])
    return model


def run_start(server, monkeypatch, results):
    """`start` as Colab runs it. Returns what stops it."""
    stops = []
    monkeypatch.setattr(cli, "catch_stop", stops.append)
    thread = threading.Thread(target=lambda: results.append(
        cli.main(["start", "--server", server.url, "--deploy", "fake@v1"])), daemon=True)
    thread.start()
    wait_for(lambda: stops)
    return thread, stops[0]


def test_start_waits_goes_online_once_authorized_and_offers_the_model_when_it_arrives(
        server, slow_model, monkeypatch):
    workers = []
    monkeypatch.setattr(cli, "Worker", lambda *parts: workers.append(worker_module.Worker(*parts)) or workers[0])
    results = []
    thread, _ = run_start(server, monkeypatch, results)
    wait_for(lambda: server.authorizations)
    assert not server.sessions and not results  # Running, without access.
    server.answers.append("approved")
    wait_for(lambda: server.sessions)
    assert server.sessions[0]["models"] == []
    slow_model.arrived.set()
    server.add_task()  # Wakes the waiting claim, as time does otherwise.
    wait_for(lambda: len(server.sessions) > 1)
    assert [m["id"] for m in server.sessions[-1]["models"]] == ["fake"]
    workers[0].stop_now()
    thread.join(20)
    assert results == [0]


def test_a_failed_download_ends_start(server, slow_model, monkeypatch, capsys):
    results = []
    thread, _ = run_start(server, monkeypatch, results)
    wait_for(lambda: server.authorizations)
    slow_model.problem = DeployError("Not enough disk space")
    thread.join(20)
    assert results == [1] and "Not enough disk space" in capsys.readouterr().err


def test_stopping_start_before_anyone_authorized_it(server, slow_model, monkeypatch):
    results = []
    thread, cancel = run_start(server, monkeypatch, results)
    wait_for(lambda: server.authorizations)
    cancel.set()
    thread.join(20)
    assert results == [130]


def test_the_machine_name_is_one_the_server_accepts(server, monkeypatch):
    names = {"Studio-Mac.local": "Studio-Mac", "a<b>\x07c": "abc", "": "Runner", "x" * 300: "x" * 100}
    for node, name in names.items():
        monkeypatch.setattr(authorize_module.platform, "node", lambda node=node: node)
        assert machine_name() == name
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab")
    assert hardware.on_colab() and machine_name() == "Google Colab"
    assert credentials.installation_id().startswith("temporary-")

"""Real aria2c against a small local server."""

import hashlib
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from remix_runner import aria, cli
from remix_runner.config import Settings
from remix_runner.deploy import Deployer
from remix_runner.errors import Cancelled, DeployError, RunnerError
from remix_runner.models.base import ModelFile

pytestmark = pytest.mark.skipif(not aria.find(), reason="aria2c is not installed")
DATA = random.Random(1).randbytes(24 * 1024**2)


@pytest.fixture
def site():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        data, delay, sent, ranges, lock = DATA, 0.0, 0, [], threading.Lock()

        def do_GET(self):
            wanted = self.headers.get("range")
            first, last = 0, len(self.data) - 1
            if wanted:
                start, _, end = wanted.removeprefix("bytes=").partition("-")
                first, last = int(start), int(end or last)
            with self.lock:
                self.ranges.append(first)
            self.send_response(206 if wanted else 200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(last - first + 1))
            if wanted:
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(self.data)}")
            self.end_headers()
            try:
                for at in range(first, last + 1, 65536):
                    piece = self.data[at:min(at + 65536, last + 1)]
                    self.wfile.write(piece)
                    with self.lock:
                        type(self).sent += len(piece)
                    time.sleep(self.delay)
            except OSError:
                self.close_connection = True

        def log_message(self, *args):
            pass

    Handler.ranges = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Handler.url = f"http://127.0.0.1:{server.server_port}/weights"
    yield Handler
    server.shutdown()
    server.server_close()


@pytest.fixture
def item(site, monkeypatch):
    monkeypatch.setattr(aria, "MIN_BYTES", 1)
    return ModelFile("weights", len(DATA), hashlib.sha256(DATA).hexdigest(),
                     {"modelscope": site.url, "huggingface": site.url})


@pytest.fixture
def deployer(store, cancel):
    store.blobs.mkdir(parents=True)
    seen = []
    made = Deployer(store, cancel=cancel, transfer=lambda what, done, total: seen.append((what, done, total)),
                    retry_seconds=0, aria2c=aria.find())
    made.seen, made.lines = seen, []
    made.say = made.lines.append
    return made


def left_over(store):
    return sorted(path.name for path in store.blobs.iterdir())


def stop_midway(deployer, site, item, cancel):
    site.delay = 0.05
    threading.Timer(1.5, cancel.set).start()
    began = time.monotonic()
    with pytest.raises(Cancelled):
        deployer._obtain(item, "huggingface")
    assert time.monotonic() - began < 6
    site.delay, site.sent, site.ranges[:] = 0, 0, []
    cancel.clear()


def test_uses_many_connections_and_reports_progress(deployer, store, site, item):
    site.delay = 0.15
    deployer._obtain(item, "huggingface")
    assert len(set(site.ranges)) > 8
    assert (store.blobs / item.sha256).read_bytes() == DATA
    assert left_over(store) == [item.sha256]
    downloaded = [done for what, done, total in deployer.seen if what.startswith("Downloading")]
    assert len(downloaded) > 1 and downloaded == sorted(downloaded) and downloaded[-1] == len(DATA)


def test_continues_after_being_stopped(deployer, store, site, item, cancel):
    stop_midway(deployer, site, item, cancel)
    partial = store.blobs / f"{item.sha256}.part"
    held = aria.bytes_held(partial)
    assert aria.control_file(partial).exists() and 0 < held < len(DATA)
    deployer._obtain(item, "huggingface")
    assert (store.blobs / item.sha256).read_bytes() == DATA
    assert site.sent < len(DATA) - held / 2


def test_continues_a_plain_download(deployer, store, site, item):
    (store.blobs / f"{item.sha256}.part").write_bytes(DATA[: len(DATA) // 2])
    deployer._obtain(item, "huggingface")
    assert (store.blobs / item.sha256).read_bytes() == DATA
    assert site.sent < len(DATA) * 0.6


def test_a_file_with_holes_is_not_continued_without_aria2c(deployer, store, site, item, cancel):
    stop_midway(deployer, site, item, cancel)
    deployer.aria2c = None
    deployer._obtain(item, "huggingface")
    assert (store.blobs / item.sha256).read_bytes() == DATA
    assert left_over(store) == [item.sha256]


def test_wrong_content_is_refused(deployer, store, site, item):
    site.data = bytes(len(DATA))
    with pytest.raises(DeployError, match="SHA-256"):
        deployer._obtain(item, "huggingface")
    assert left_over(store) == []


def test_wrong_size_is_refused(deployer, site, item):
    site.data, site.delay = DATA * 2, 0.05
    with pytest.raises(DeployError):
        deployer._obtain(item, "huggingface")


def test_plain_download_takes_over_when_aria2c_does_not_work(deployer, store, item, tmp_path):
    broken = tmp_path / "aria2c"
    broken.write_text("#!/bin/sh\nexit 1\n")
    os.chmod(broken, 0o755)
    deployer.aria2c = str(broken)
    deployer._obtain(item, "huggingface")
    assert (store.blobs / item.sha256).read_bytes() == DATA
    assert deployer.aria2c is None


def test_stops_quickly_even_when_aria2c_does_not_listen(deployer, item, cancel, tmp_path):
    deaf = tmp_path / "aria2c"
    deaf.write_text("#!/bin/sh\ntrap '' TERM\nwhile :; do sleep 0.1; done\n")
    os.chmod(deaf, 0o755)
    deployer.aria2c = str(deaf)
    threading.Timer(0.5, cancel.set).start()
    began = time.monotonic()
    with pytest.raises(Cancelled):
        deployer._obtain(item, "huggingface")
    assert time.monotonic() - began < 8


def test_aria2c_is_used_only_when_asked_for(monkeypatch, store, cancel):
    chosen = []
    monkeypatch.setattr(Deployer, "deploy", lambda self, *args, **kwargs: chosen.append(self.aria2c))
    parser = cli.build_parser()
    for extra in ([], ["--downloader", "aria2c"]):
        args = parser.parse_args(["models", "deploy", "minimax-h3-image@int8", *extra])
        cli.cmd_models_deploy(args, Settings(models_dir=store.root), store, cancel)
    assert chosen == [None, aria.find()]

    monkeypatch.setattr(aria, "find", lambda: None)
    with pytest.raises(RunnerError, match="not installed"):
        cli.cmd_models_deploy(args, Settings(models_dir=store.root), store, cancel)

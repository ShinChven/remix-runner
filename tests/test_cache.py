import hashlib
import os
import subprocess
import sys
import time

import pytest

from remix_runner import credentials, service
from remix_runner.cache import InputCache
from remix_runner.credentials import Credential
from remix_runner.errors import GenerationFailed


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Source:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def __call__(self, to):
        self.calls += 1
        to.write_bytes(self.answers[min(self.calls, len(self.answers)) - 1])


def test_a_file_is_downloaded_once_and_replaced_when_damaged(tmp_path):
    cache, source = InputCache(tmp_path / "c", 1000), Source(b"right")
    with cache.task() as fetch:
        path, cached = fetch(sha(b"right"), source)
        assert not cached and fetch(sha(b"right"), source) == (path, True)
        path.write_bytes(b"wrong")
        assert fetch(sha(b"right"), source) == (path, False)
    assert path.read_bytes() == b"right" and source.calls == 2


def test_a_wrong_download_is_tried_again_then_refused(tmp_path):
    cache = InputCache(tmp_path / "c", 1000)
    with cache.task() as fetch:
        assert fetch(sha(b"right"), Source(b"wrong", b"right"))[0].read_bytes() == b"right"
        bad = Source(b"wrong")
        with pytest.raises(GenerationFailed):
            fetch(sha(b"other"), bad)
    assert bad.calls == 3 and len(list((tmp_path / "c").iterdir())) == 1


def test_a_full_cache_drops_the_unused_longest_but_nothing_in_use(tmp_path):
    cache = InputCache(tmp_path / "c", 250)
    files = {}
    with cache.task() as fetch:
        for age, letter in enumerate("dcba"):
            data = letter.encode() * 100
            files[letter], _ = fetch(sha(data), Source(data))
            os.utime(files[letter], (time.time() - 1000 + age,) * 2)
        cache.trim()
        assert all(path.exists() for path in files.values())
        with cache.task() as other:
            other(sha(b"d" * 100), Source())
            os.utime(files["d"], (1, 1))
    assert [letter for letter in "abcd" if files[letter].exists()] == ["a", "b"]


def test_age_zero_size_and_another_owner(tmp_path):
    cache = InputCache(tmp_path / "c", 1000)
    cache.prepare("server user-a")
    with cache.task() as fetch:
        path, _ = fetch(sha(b"x"), Source(b"x"))
    cache.prepare("server user-a")
    assert path.exists()
    os.utime(path, (time.time() - 8 * 86400,) * 2)
    cache.trim()
    assert not path.exists()
    with cache.task() as fetch:
        path, _ = fetch(sha(b"x"), Source(b"x"))
    cache.prepare("server user-b")
    assert not path.exists()

    off = InputCache(tmp_path / "off", 0)
    with off.task() as fetch:
        path, _ = fetch(sha(b"x"), Source(b"x"))
        assert path.exists()
    assert not path.exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="needs the macOS Keychain")
def test_the_secret_is_kept_in_the_keychain_only(tmp_path, monkeypatch):
    keychain = str(tmp_path / "test.keychain-db")
    subprocess.run(["/usr/bin/security", "create-keychain", "-p", "test", keychain], check=True)
    monkeypatch.setattr(credentials, "KEYCHAIN", [keychain])
    monkeypatch.setenv("REMIX_RUNNER_CONFIG", str(tmp_path))
    for name in (credentials.SERVER, credentials.CLIENT_ID, credentials.CLIENT_SECRET):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "config.toml"
    config.write_text('# mine\nclient_id = "old"\nstall_minutes = 5\n')
    try:
        for secret in ("first-secret", "second_secret"):
            credentials.save(Credential("https://studio.example.com", "runner_1", secret))
            assert credentials.load() == Credential("https://studio.example.com", "runner_1", secret)
        assert config.read_text() == (
            'server = "https://studio.example.com"\nclient_id = "runner_1"\n# mine\nstall_minutes = 5\n')
    finally:
        subprocess.run(["/usr/bin/security", "delete-keychain", keychain], check=True)


def test_the_service_runs_this_runner(monkeypatch, tmp_path):
    monkeypatch.setenv("REMIX_RUNNER_DATA", str(tmp_path))
    plist = service.build()
    assert plist["ProgramArguments"][0] == sys.executable and plist["ProgramArguments"][-1] == "start"
    assert plist["EnvironmentVariables"]["REMIX_RUNNER_DATA"] == str(tmp_path)
    assert "SECRET" not in str(plist)

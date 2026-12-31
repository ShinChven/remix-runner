import hashlib

import httpx
import pytest

from remix_runner.civitai import Civitai, CivitaiError, Link, NotFound, parse
from remix_runner.deploy import Deployer
from remix_runner.errors import DeployError
from remix_runner.loras import Loras

DATA = b"lora" * 5000
SHA256 = hashlib.sha256(DATA).hexdigest()
TOKEN = "secret-token"


def raw(**changes):
    return {"id": 20, "modelId": 10, "name": "v1", "baseModel": "MiniMax H3", "trainedWords": ["a", "b"],
            "model": {"name": "Neon", "type": "LORA"},
            "files": [{"id": 1, "name": "neon.safetensors", "type": "Model", "sizeKB": len(DATA) / 1024,
                       "hashes": {"SHA256": SHA256.upper()}}], **changes}


@pytest.mark.parametrize("text, link", [
    ("https://civitai.com/models/10", Link(model=10)),
    ("https://civitai.com/models/10/a-name?modelVersionId=20", Link(model=10, version=20)),
    ("https://civitai.com/api/download/models/20?type=Model&fileId=3", Link(version=20, file=3)),
    ("urn:air:ltxv25:lora:civitai:10@20", Link(10, 20)),
    ("air:ltxv25:lora:civitai:10@20+3", Link(10, 20, 3)),
    ("civitai:10@20", Link(10, 20)),
    ("civitai:10", Link(10)),
    (" 20 ", Link(number=20)),
])
def test_links_and_airs(text, link):
    assert parse(text) == link


@pytest.mark.parametrize("text", [
    "https://civitai.com.evil.test/models/10", "https://civitai.com/user/someone", "neon.safetensors",
    "urn:air:sdxl:lora:huggingface:10@20", "",
])
def test_other_addresses_are_refused(text):
    with pytest.raises(CivitaiError):
        parse(text)


class Site:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, request):
        self.asked.append(request)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        # A new one each time, because an answer can only be read once.
        return httpx.Response(answer.status_code, headers=answer.headers, content=answer.content)


@pytest.fixture
def ask(cancel):
    def ask(*answers, token=TOKEN, said=None):
        site = Site(*answers)
        client = Civitai(token, cancel, (said if said is not None else []).append,
                         httpx.Client(transport=httpx.MockTransport(site)), retry_seconds=0)
        return client, site
    return ask


def test_the_details_of_a_version(ask):
    client, site = ask(httpx.Response(200, json=raw(trainedWords=["neon\x1b[31m", "style"])))
    version = client.version(20)
    assert (version.title, version.trigger) == ("Neon (v1)", "neon [31m, style")
    assert (version.files[0].sha256, version.files[0].bytes) == (SHA256, len(DATA))
    assert site.asked[0].headers["authorization"] == f"Bearer {TOKEN}" and TOKEN not in str(site.asked[0].url)


@pytest.mark.parametrize("name, first", [
    ("Neon ref2v", "minimax-h3-ref2va"), ("Neon fl2v", "minimax-h3-fl2va"), ("Neon", "minimax-h3-ref2va"),
])
def test_the_likely_main_model_comes_first(ask, name, first):
    client, _ = ask(httpx.Response(200, json=raw(name=name)))
    assert client.version(20).suggested[0] == first


@pytest.mark.parametrize("status, token, message", [
    (401, TOKEN, "did not accept your token"), (401, None, "needs your token"), (403, TOKEN, "may not download"),
    (404, TOKEN, "no such model"), (400, TOKEN, "error 400"),
])
def test_refusals_are_explained_and_not_repeated(ask, status, token, message):
    client, site = ask(httpx.Response(status), token=token)
    with pytest.raises(CivitaiError, match=message):
        client.version(20)
    assert len(site.asked) == 1


def test_busy_answers_are_tried_again(ask, cancel, monkeypatch):
    waits = []
    monkeypatch.setattr(cancel, "wait", lambda seconds: bool(waits.append(seconds)))
    client, _ = ask(httpx.Response(429, headers={"retry-after": "7"}), httpx.Response(503),
                    httpx.Response(200, json=raw()))
    assert client.version(20).id == 20 and waits == [7, 0]
    client, site = ask(httpx.Response(500))
    with pytest.raises(CivitaiError, match="did not answer"):
        client.version(20)
    assert len(site.asked) == 4


def test_answers_in_another_form_are_an_error(ask):
    for answer in (httpx.Response(200, text="<html>"), httpx.Response(200, json=[]), httpx.Response(200, json={})):
        with pytest.raises(CivitaiError):
            ask(answer)[0].version(20)


def test_an_unknown_file_is_not_an_error(ask):
    client, _ = ask(httpx.Response(404))
    assert client.by_sha256(SHA256) is None
    with pytest.raises(NotFound):
        client.version(1)


@pytest.fixture
def download(ask, store, cancel):
    """Download through the site. `files` is the file server."""
    def download(*answers, files=None, said=None, details=None):
        said = said if said is not None else []
        client, site = ask(httpx.Response(200, json=details or raw()), *answers, said=said)
        version = client.version(20)
        server = Site(files or httpx.Response(200, content=DATA))
        deployer = Deployer(store, cancel=cancel, say=said.append, retry_seconds=0,
                            client=httpx.Client(transport=httpx.MockTransport(server)))
        return client.download(version, version.files[0], Loras(store), deployer), site, server
    return download


SIGNED = "https://files.test/neon?signature=hidden"
REDIRECT = httpx.Response(307, headers={"location": SIGNED})


def test_a_download_is_checked_and_the_file_server_never_sees_the_token(download):
    path, site, server = download(REDIRECT)
    assert path.read_bytes() == DATA
    assert site.asked[-1].url.path == "/api/download/models/20" and site.asked[-1].url.params["fileId"] == "1"
    assert "authorization" not in server.asked[0].headers
    assert all(TOKEN not in str(request.url) for request in site.asked + server.asked)


def test_a_wrong_file_is_deleted_and_messages_hide_the_address(download, store):
    said = []
    with pytest.raises(DeployError, match="SHA-256") as caught:
        download(REDIRECT, files=httpx.Response(200, content=b"x" * len(DATA)), said=said)
    assert not Loras(store).partial_file(SHA256).exists()
    assert "hidden" not in str(said) + str(caught.value) and TOKEN not in str(said) + str(caught.value)


@pytest.mark.parametrize("location, message", [
    ("https://civitai.com/login", "token"), ("http://files.test/neon", "unsafe"),
])
def test_unusable_download_addresses_are_refused(download, location, message):
    with pytest.raises(CivitaiError, match=message):
        download(httpx.Response(307, headers={"location": location}))


def test_a_file_without_a_hash_is_not_downloaded(download):
    details = raw()
    details["files"][0]["hashes"] = {}
    with pytest.raises(CivitaiError, match="no SHA-256"):
        download(REDIRECT, details=details)

"""LoRAs from Civitai: reading links, asking about versions, searching, and getting files.

Follows https://developer.civitai.com/site/reference/. The user's token goes to civitai.com only, in a header. Downloads
answer with the address of a file server, which never gets the token.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import parse_qs, urlsplit

import httpx

from . import __version__
from .deploy import Deployer
from .errors import Cancelled, RunnerError
from .lora_files import BASES
from .loras import Loras
from .models.base import ModelFile

SITE = "https://civitai.com"
HOSTS = ("civitai.com", "www.civitai.com", "civitai.red", "civitai.green")
TRIES = 4
MAX_WAIT_SECONDS = 120
SHA256 = re.compile(r"[0-9a-fA-F]{64}")
AIR = re.compile(
    r"(?:urn:)?(?:air:)?(?:(?P<ecosystem>[\w.-]+):)?(?:(?P<type>[\w.-]+):)?(?P<source>[\w-]+):"
    r"(?P<model>\d+)(?:@(?P<version>\d+))?(?:\+(?P<file>\d+))?(?:\.\w+)?", re.ASCII)
LOGIN = "Run: remix-runner civitai login"


class CivitaiError(RunnerError):
    code = "civitai_failed"


class NotFound(CivitaiError):
    pass


@dataclass(frozen=True)
class Link:
    """What the user gave. `number` stands alone, and may be a version or a model."""

    model: int | None = None
    version: int | None = None
    file: int | None = None
    number: int | None = None


@dataclass(frozen=True)
class File:
    id: int
    name: str
    bytes: int
    sha256: str | None


@dataclass(frozen=True)
class ModelVersion:
    id: int
    model: int
    name: str
    model_name: str
    # Civitai's type, such as LORA or DoRA, and its name for the main model.
    type: str
    base_model: str
    trigger: str | None
    air: str | None
    # Only what a LoRA can be: .safetensors files of the type Model.
    files: tuple[File, ...]
    # Why Civitai does not give the file to everyone, if so.
    closed: str | None = None

    @property
    def page(self) -> str:
        return f"{SITE}/models/{self.model}?modelVersionId={self.id}"

    @property
    def title(self) -> str:
        return f"{self.model_name} ({self.name})" if self.name else self.model_name

    @property
    def suggested(self) -> list[str]:
        """The bases that Civitai's label stands for, the likelier one first."""
        found = [base.id for base in BASES.values() if base.civitai == self.base_model]
        words = " ".join([self.model_name, self.name, *(file.name for file in self.files)]).lower()
        reference, frames = (re.search(pattern, words) for pattern in (r"ref(erence)?2v", r"[ft]l?2v|i2v"))
        return found[::-1] if frames and not reference else found


def parse(text: str) -> Link:
    """Read a page link, a download link, an AIR or a version number."""
    text = text.strip()
    if re.fullmatch(r"\d+", text, re.ASCII):
        return Link(number=int(text))
    if text.startswith(("http://", "https://")):
        return _parse_url(text)
    found = AIR.fullmatch(text)
    if not found:
        raise CivitaiError(f"'{text}' is not a file here, a Civitai link, an AIR or a version number")
    if found["source"] != "civitai":
        raise CivitaiError(f"This AIR names {found['source']}. Only LoRAs from civitai can be downloaded")
    return Link(*(int(found[name]) if found[name] else None for name in ("model", "version", "file")))


def _parse_url(text: str) -> Link:
    parts = urlsplit(text)
    if parts.hostname not in HOSTS:
        raise CivitaiError(f"{parts.hostname} is not Civitai. Only links to civitai.com can be downloaded")
    query = {key: values[0] for key, values in parse_qs(parts.query).items()}

    def number(value: str | None) -> int | None:
        return int(value) if value and re.fullmatch(r"\d+", value, re.ASCII) else None

    file = number(query.get("fileId"))
    if found := re.match(r"/(?:api/download/models|api/v1/model-versions|model-versions)/(\d+)", parts.path):
        return Link(version=int(found[1]), file=file)
    if found := re.match(r"/(?:api/v1/)?models/(\d+)", parts.path):
        return Link(model=int(found[1]), version=number(query.get("modelVersionId")), file=file)
    raise CivitaiError("This Civitai link does not name a model. Copy the link from the LoRA's own page")


class Civitai:
    """`client` is for tests. It must not follow redirects by itself."""

    def __init__(self, token: str | None, cancel: threading.Event, say: Callable[[str], None] = lambda line: None,
                 client: httpx.Client | None = None, retry_seconds: float = 2):
        self.token, self.cancel, self.say, self.retry_seconds = token, cancel, say, retry_seconds
        self.client = client or httpx.Client(timeout=60, follow_redirects=False,
                                             headers={"User-Agent": f"remix-runner/{__version__}"})

    def close(self) -> None:
        self.client.close()

    # Questions

    def user(self) -> str:
        """Who the token belongs to. Fails if Civitai does not take it."""
        return str(self._ask("/api/v1/me").get("username") or "your account")

    def version(self, id: int) -> ModelVersion:
        raw = self._ask(f"/api/v1/model-versions/{id}")
        return _read(lambda: _version(raw, raw["model"], raw["modelId"]))

    def versions(self, model: int) -> list[ModelVersion]:
        """Every published version of a model, the newest first."""
        raw = self._ask(f"/api/v1/models/{model}")
        return _read(lambda: [_version(item, raw, raw["id"]) for item in raw["modelVersions"]])

    def by_sha256(self, sha256: str) -> ModelVersion | None:
        try:
            raw = self._ask(f"/api/v1/model-versions/by-hash/{sha256}")
        except NotFound:
            return None
        return _read(lambda: _version(raw, raw["model"], raw["modelId"]))

    def search(self, words: str, labels: list[str], limit: int = 20) -> list[ModelVersion]:
        """LoRAs whose name matches, each version that is for one of the main models in `labels`."""
        params = [("query", words), ("types", "LORA"), ("limit", str(limit)),
                  *(("baseModels", label) for label in labels)]
        raw = self._ask("/api/v1/models", params)
        found = _read(lambda: [_version(item, model, model["id"])
                               for model in raw["items"] for item in model["modelVersions"]])
        return [version for version in found if version.base_model in labels and version.files]

    def _ask(self, path: str, params: list[tuple[str, str]] | None = None) -> dict:
        def read(response: httpx.Response) -> dict:
            response.read()
            try:
                raw = response.json()
            except ValueError:
                raw = None
            if not isinstance(raw, dict):
                raise CivitaiError("Civitai sent an answer that cannot be read")
            return raw

        return self._send(path, params, read)

    def _send(self, path: str, params, read: Callable[[httpx.Response], object]):
        """One question, asked again when Civitai is busy."""
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        problem = ""
        for attempt in range(1, TRIES + 1):
            wait = self.retry_seconds * 2 ** (attempt - 1)
            try:
                with self.client.stream("GET", SITE + path, params=params, headers=headers) as response:
                    status = response.status_code
                    if status < 400:
                        return read(response)
                    if status != 429 and status < 500:
                        raise _refusal(status, bool(self.token))
                    problem = "it is too busy" if status == 429 else f"it answered with error {status}"
                    asked = response.headers.get("retry-after", "")
                    wait = max(wait, int(asked)) if asked.isdigit() else wait
            except httpx.HTTPError as error:
                problem = f"it cannot be reached ({type(error).__name__})"
            if attempt == TRIES:
                break
            if wait > MAX_WAIT_SECONDS:
                raise CivitaiError(f"Civitai asks to wait {wait:.0f} seconds. Try again after that")
            self.say(f"Civitai: {problem}. Trying again in {wait:.0f} seconds")
            if self.cancel.wait(wait):
                raise Cancelled
        raise CivitaiError(f"Civitai did not answer: {problem}")

    # The file

    def download(self, version: ModelVersion, file: File, loras: Loras, deployer: Deployer):
        """Get a file into the folder for downloads, continuing an earlier try, and check its SHA-256."""
        if not file.sha256:
            raise CivitaiError(f"Civitai gives no SHA-256 for {file.name}, so a download could not be checked")
        partial = loras.partial_file(file.sha256)
        item = ModelFile(file.name, file.bytes, file.sha256, {}) if _plain(file.name) else \
            ModelFile("the LoRA", file.bytes, file.sha256, {})
        held = partial.stat().st_size if partial.exists() else 0
        loras.check_disk(max(0, file.bytes - held))
        # Each try asks for a new address, because they stop working after a while.
        deployer.fetch_one(item, partial, lambda: self._address(version.id, file.id))
        return partial

    def _address(self, version: int, file: int) -> str:
        """Where the file server has the file. The address works by itself for a while, so it is never shown."""
        def read(response: httpx.Response) -> str:
            if not response.is_redirect:
                raise CivitaiError("Civitai did not say where the file is. Try again later")
            target = response.request.url.join(response.headers["location"])
            if target.host in HOSTS:  # Its own pages: it wants a sign-in.
                raise _refusal(401, bool(self.token))
            if target.scheme != "https":
                raise CivitaiError("Civitai sent an unsafe download address")
            return str(target)

        return self._send(f"/api/download/models/{version}", [("fileId", str(file))], read)


def _plain(name: str) -> bool:
    return bool(re.fullmatch(r"[^/\\\x00-\x1f\x7f]{1,150}", name)) and name not in (".", "..")


def _refusal(status: int, has_token: bool) -> CivitaiError:
    if status == 401:
        return CivitaiError(f"Civitai did not accept your token. {LOGIN}" if has_token else
                            f"Civitai needs your token for this. {LOGIN}")
    if status == 403:
        return CivitaiError("Your Civitai account may not download this. It may be in early access or private")
    if status == 404:
        return NotFound("Civitai has no such model or version, or it is not published")
    return CivitaiError(f"Civitai refused the question with error {status}")


def _read[T](build: Callable[[], T]) -> T:
    try:
        return build()
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise CivitaiError(f"Civitai's answer has an unexpected form ({type(error).__name__}: {error})") from error


def _version(raw: dict, model: dict, model_id: int) -> ModelVersion:
    """From a version by itself, or from one inside a model. The fields we use have the same names in both."""
    files = []
    for item in raw.get("files") or []:
        if item.get("type") != "Model" or not str(item.get("name", "")).lower().endswith(".safetensors"):
            continue
        sha256 = str((item.get("hashes") or {}).get("SHA256") or "")
        files.append(File(int(item["id"]), _clean(item["name"]), round(float(item["sizeKB"]) * 1024),
                          sha256.lower() if SHA256.fullmatch(sha256) else None))
    words = ", ".join(_clean(word) for word in raw.get("trainedWords") or [])
    return ModelVersion(
        id=int(raw["id"]), model=int(model_id), name=_clean(raw.get("name") or ""), model_name=_clean(model["name"]),
        type=str(model.get("type") or ""), base_model=_clean(raw.get("baseModel") or "unknown"),
        trigger=words[:1000] or None, air=raw.get("air") if isinstance(raw.get("air"), str) else None,
        files=tuple(files), closed=_closed(raw),
    )


def _clean(text: object) -> str:
    """Names come from strangers and are printed, so they must not be able to control the terminal."""
    return re.sub(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]+", " ", str(text)).strip()[:200]


def _closed(raw: dict) -> str | None:
    if (raw.get("usageControl") or "Download") != "Download":
        return "Its author only allows using it on Civitai, not downloading it"
    if ends := raw.get("earlyAccessEndsAt"):
        try:
            when = datetime.fromisoformat(str(ends))
        except ValueError:
            return None
        if when > datetime.now(when.tzinfo):
            return f"It is in early access until {when:%Y-%m-%d}. Your account may not be allowed to download it yet"
    return None

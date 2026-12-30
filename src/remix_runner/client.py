"""Sign-in and calls to the Remix Studio server."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError

from . import __version__
from .credentials import Credential
from .errors import RunnerError
from .protocol import (
    CompleteRequest,
    EventsRequest,
    FailRequest,
    Hardware,
    HeartbeatReply,
    HeartbeatRequest,
    HeldTask,
    InputLink,
    SessionReply,
    SessionRequest,
    Task,
    TaskInput,
)

SCOPE = "runner:work"
# What every runner calls itself until it has a client ID of its own.
APP_ID = "remix-runner"
MIN_POLL_SECONDS = 1.0
RENEW_TOKEN_SECONDS = 300
CHUNK = 1024 * 1024


class Offline(RunnerError):
    """The server cannot be reached, or cannot answer right now. Trying again later may work."""

    code = "offline"

    def __init__(self, message: str, *, answered: bool = False, retry_after: float = 0):
        super().__init__(message)
        self.answered = answered
        self.retry_after = retry_after


class Refused(RunnerError):
    """The server does not accept this credential. Trying again cannot help."""

    code = "refused"


class LinkExpired(RunnerError):
    """Nobody answered in time. A new link can be shown."""

    code = "link_expired"


class ApiError(RunnerError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class Gone(ApiError):
    """The session or task is no longer this runner's."""


@dataclass(frozen=True)
class AuthorizationRequest:
    """Waits for the user, who opens the link. Only the device code and the verifier get the credential."""

    link: str
    device_code: str = field(repr=False)
    verifier: str = field(repr=False)
    seconds: float
    interval: float


def is_local(host: str | None) -> bool:
    if host == "localhost" or (host or "").endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def check_url(url: str, what: str) -> str:
    """Refuse links that are not HTTPS. Only this machine itself may use plain HTTP."""
    parts = urlsplit(url)
    if not parts.hostname or parts.username or parts.password:
        raise RunnerError(f"{what} is not a valid address")
    if parts.scheme != "https" and not (parts.scheme == "http" and is_local(parts.hostname)):
        raise RunnerError(f"{what} must start with https:// (http:// works only for localhost)")
    return url


def server_address(text: str) -> str:
    url = check_url(text.strip().rstrip("/"), "The server address")
    parts = urlsplit(url)
    if parts.path or parts.query or parts.fragment:
        raise RunnerError("Give only the server's address, for example https://studio.example.com")
    return url


class Client:
    """Safe to use from several threads."""

    def __init__(self, server: str, client_id: str = "", client_secret: str = ""):
        self.server = server_address(server)
        self.client_id = client_id
        self._secret = client_secret
        self._token = ""
        self._renew_at = 0.0
        self._token_lock = threading.Lock()
        # Redirects are not followed, so the token never goes to another address.
        agent = {"User-Agent": f"remix-runner/{__version__}"}
        self._http = httpx.Client(headers=agent, timeout=httpx.Timeout(30, connect=10))
        self._files = httpx.Client(headers=agent, timeout=httpx.Timeout(30, connect=10))

    def close(self) -> None:
        self._http.close()
        self._files.close()

    # Getting a credential (the OAuth device flow, RFC 8628, with PKCE)

    def start_authorization(self, name: str, installation_id: str, hardware: Hardware) -> AuthorizationRequest:
        verifier = secrets.token_urlsafe(32)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        form = {"client_id": APP_ID, "scope": SCOPE, "code_challenge": challenge, "code_challenge_method": "S256",
                "runner_name": name, "runner_version": __version__,
                "installation_id": installation_id, "platform": hardware.platform, "device": hardware.device,
                "memory_gb": str(hardware.memory_gb)}
        response = self._send(self._http, "POST", f"{self.server}/authorize/device", data=form)
        if response.status_code in (404, 405):
            raise RunnerError(
                f"{self.server} cannot authorize runners from a link yet. Update it, or add a runner in Connected apps "
                "> Runners and run: remix-runner register --client-id ID")
        body = self._json(response)
        if not response.is_success:
            raise RunnerError(f"The server refused this runner: {body.get('error_description') or body.get('error')}")
        try:
            # Always on the address the user gave, whatever the server calls itself.
            page = urlsplit(str(body["verification_uri_complete"]))
            interval = max(MIN_POLL_SECONDS, float(body.get("interval", 5)))
            return AuthorizationRequest(f"{self.server}{page.path}?{page.query}", str(body["device_code"]), verifier,
                                        float(body["expires_in"]), interval)
        except (KeyError, TypeError, ValueError) as error:
            raise self._not_a_server() from error

    def collect_credential(self, request: AuthorizationRequest) -> tuple[Credential, float] | None:
        """The credential and when it ends (0 for never), or None while the user has not answered yet."""
        form = {"grant_type": "urn:ietf:params:oauth:grant-type:device_code", "client_id": APP_ID,
                "device_code": request.device_code, "code_verifier": request.verifier}
        response = self._send(self._http, "POST", f"{self.server}/token", data=form)
        body = self._json(response)
        if response.is_success:
            try:
                credential = Credential(self.server, str(body["client_id"]), str(body["client_secret"]))
                return credential, float(body.get("client_secret_expires_at", 0))
            except (KeyError, TypeError, ValueError) as error:
                raise self._not_a_server() from error
        if body.get("error") in ("authorization_pending", "slow_down"):
            return None
        if body.get("error") == "expired_token":
            raise LinkExpired("The link has expired")
        raise Refused(str(body.get("error_description") or "The server refused this runner"))

    # Sign-in

    def sign_in(self) -> None:
        """Get a new access token. The secret goes only to this address."""
        form = {"grant_type": "client_credentials", "client_id": self.client_id,
                "client_secret": self._secret, "scope": SCOPE}
        response = self._send(self._http, "POST", f"{self.server}/token", data=form)
        if response.status_code in (400, 401, 403):
            try:
                reason = str(response.json()["error_description"])
            except (ValueError, KeyError, TypeError):
                reason = "wrong client ID or secret"
            raise Refused(f"The server refused this runner: {reason}. Run: remix-runner register")
        body = self._json(response)
        try:
            self._token, seconds = str(body["access_token"]), float(body["expires_in"])
        except (KeyError, TypeError, ValueError) as error:
            raise self._not_a_server() from error
        self._renew_at = time.monotonic() + max(seconds - RENEW_TOKEN_SECONDS, seconds / 2)

    def _bearer(self, refused: str | None = None) -> str:
        with self._token_lock:
            if not self._token or self._token == refused or time.monotonic() >= self._renew_at:
                self.sign_in()
            return self._token

    # Calls

    def open_session(self, request: SessionRequest) -> SessionReply:
        return self._parse(SessionReply, self._call("POST", "/sessions", json=request.to_json()))

    def heartbeat(self, session_id: str, tasks: list[HeldTask]) -> HeartbeatReply:
        body = HeartbeatRequest(tasks=tasks).to_json()
        return self._parse(HeartbeatReply, self._call("POST", f"/sessions/{session_id}/heartbeat", json=body))

    def close_session(self, session_id: str) -> None:
        self._call("DELETE", f"/sessions/{session_id}", timeout=5)

    def claim(self, session_id: str, wait_seconds: int) -> dict | None:
        """The raw task, so that one this runner cannot read can still be reported as failed."""
        response = self._call("POST", "/tasks/claim", json={"sessionId": session_id},
                              timeout=httpx.Timeout(wait_seconds + 20, connect=10))
        return None if response.status_code == 204 else self._json(response)

    def send_events(self, task_id: str, request: EventsRequest) -> None:
        self._call("POST", f"/tasks/{task_id}/events", json=request.to_json())

    def complete(self, task_id: str, request: CompleteRequest) -> None:
        self._call("POST", f"/tasks/{task_id}/complete", json=request.to_json())

    def fail(self, task_id: str, request: FailRequest, timeout: float = 30) -> None:
        self._call("POST", f"/tasks/{task_id}/fail", json=request.to_json(), timeout=timeout)

    def upload(self, task: Task, path: Path, mime_type: str, stopped: Callable[[], bool]) -> None:
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()

        def chunks():
            with path.open("rb") as source:
                while chunk := source.read(CHUNK):
                    if stopped():
                        raise Offline("Stopped")
                    yield chunk

        for attempt in range(2):  # A body that was streamed cannot be sent again by _call itself.
            headers = {"Content-Type": mime_type, "Content-Length": str(path.stat().st_size),
                       "X-Content-SHA256": digest}
            try:
                self._call("PUT", f"/tasks/{task.id}/outputs/0", params={"attempt": task.attempt}, headers=headers,
                           content=chunks(), timeout=httpx.Timeout(120, connect=10), resend=False)
                return
            except Refused:
                if attempt:
                    raise
                self._bearer(refused=self._token)

    def download(self, task: Task, item: TaskInput, to: Path, stopped: Callable[[], bool]) -> None:
        """Save one input file. The caller checks its fingerprint."""
        path, params = f"/tasks/{task.id}/inputs/{item.index}", {"attempt": task.attempt}
        response = self._call("GET", path, params=params)
        if "application/json" in response.headers.get("content-type", ""):
            link = self._parse(InputLink, response)
            try:
                url = check_url(link.url, "The file link")
                self._save(self._files, url, {}, {}, to, item.bytes, stopped)
                return
            except RunnerError:
                # Storage may be out of reach from here, or the link has expired. The server can send it itself.
                if stopped():
                    raise
        self._save(self._http, f"{self.server}/api/runner/v1{path}", {**params, "direct": 1},
                   {"Authorization": f"Bearer {self._bearer()}"}, to, item.bytes, stopped)

    def _save(self, http: httpx.Client, url: str, params: dict, headers: dict, to: Path, size: int,
              stopped: Callable[[], bool]) -> None:
        try:
            with http.stream("GET", url, params=params or None, headers=headers) as response:
                if response.status_code != 200:
                    response.read()
                    self._raise_for(response)
                saved = 0
                with to.open("wb") as out:
                    for chunk in response.iter_bytes(CHUNK):
                        saved += len(chunk)
                        if saved > size:
                            raise RunnerError("A reference file is larger than the server said")
                        if stopped():
                            raise Offline("Stopped")
                        out.write(chunk)
        except httpx.HTTPError as error:
            raise Offline(f"Downloading a reference file failed: {type(error).__name__}") from error

    # Plumbing

    def _call(self, method: str, path: str, *, headers: dict | None = None, resend: bool = True, **options):
        token = self._bearer()
        for attempt in range(2):
            response = self._send(self._http, method, f"{self.server}/api/runner/v1{path}",
                                  headers={**(headers or {}), "Authorization": f"Bearer {token}"}, **options)
            if response.status_code == 401 and resend and attempt == 0:
                token = self._bearer(refused=token)
                continue
            break
        self._raise_for(response)
        return response

    def _send(self, http: httpx.Client, method: str, url: str, **options) -> httpx.Response:
        try:
            response = http.request(method, url, **options)
        except httpx.HTTPError as error:
            # The type is enough. The message could hold a signed link.
            raise Offline(f"Cannot reach {self.server} ({type(error).__name__})") from error
        if response.status_code in (408, 429) or response.status_code >= 500:
            try:
                retry_after = min(600.0, float(response.headers.get("retry-after", 0)))
            except ValueError:
                retry_after = 0
            raise Offline(f"{self.server} answered {response.status_code}", answered=True, retry_after=retry_after)
        if response.is_redirect:
            raise RunnerError(f"{self.server} redirects elsewhere. Register with the address it uses in the browser")
        return response

    @staticmethod
    def _raise_for(response: httpx.Response) -> None:
        if response.is_success:
            return
        try:
            body = response.json()
            code, message = str(body["error"]), str(body["message"])
        except (ValueError, KeyError, TypeError):
            code, message = "http_error", f"The server answered {response.status_code}"
        if response.status_code in (401, 403) and code != "http_error":
            raise Refused(message)
        raise (Gone if response.status_code == 410 else ApiError)(response.status_code, code, message)

    def _json(self, response: httpx.Response) -> dict:
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise self._not_a_server()
        return body

    def _not_a_server(self) -> RunnerError:
        return RunnerError(f"{self.server} did not answer like a Remix Studio server that supports runners")

    def _parse(self, kind, response: httpx.Response):
        try:
            return kind.model_validate(self._json(response))
        except ValidationError as error:
            fields = ", ".join(".".join(map(str, item["loc"])) for item in error.errors())
            raise RunnerError(f"The server sent an answer this runner does not understand ({fields})") from error

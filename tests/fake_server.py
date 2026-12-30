"""A small Remix Studio on localhost, whose failures the tests control."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

SECRET = "right-secret"


class FakeServer:
    def __init__(self):
        self.lock = threading.RLock()
        self.wake = threading.Condition(self.lock)
        self.tasks: list[dict] = []
        self.files: dict[str, bytes] = {}
        self.token_number = 0
        self.valid_token = ""
        self.session_number = 0
        self.session = ""
        self.sessions: list[dict] = []
        self.heartbeats: list[list] = []
        self.cancel: list[dict] = []
        self.events: dict[str, list[dict]] = {}
        self.uploads: dict[str, list[bytes]] = {}
        self.upload_types: list[str] = []
        self.completed: list[tuple[str, dict]] = []
        self.failed: list[tuple[str, dict]] = []
        self.gone: set[str] = set()
        self.requests: list[tuple[str, str]] = []
        self.link_tokens: list[str | None] = []
        # Knobs
        self.down = False
        self.credential_in_use = False
        self.storage = "ok"  # ok, expired, unsafe, damaged-once
        self.heartbeat_seconds = 5
        self.notice = None
        self.answers: list[str] = []  # What the runner is told each time it asks to be authorized.
        self.authorizations: list[dict] = []
        self.authorize_seconds = 600
        self.ends_at = 0

        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def handle_any(self):
                owner.handle(self)

            do_GET = do_POST = do_PUT = do_DELETE = handle_any

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()

    # Set-up

    def add_task(self, id="task-1", files=(), **changes) -> dict:
        inputs = []
        for index, data in enumerate(files):
            sha256 = hashlib.sha256(data).hexdigest()
            self.files[sha256] = data
            inputs.append({"index": index, "type": "image", "role": "reference", "mimeType": "image/png",
                           "bytes": len(data), "sha256": sha256})
        task = {"id": id, "attempt": 1, "model": "fake", "version": "v1", "prompt": "a secret prompt",
                "options": {"aspectRatio": "1:1", "quality": "2K"}, "inputs": inputs, "output": {"type": "image"},
                **changes}
        with self.wake:
            self.tasks.append(task)
            self.wake.notify_all()
        return task

    def messages(self, id="task-1"):
        return [e.get("message") for e in self.events.get(id, []) if e["kind"] == "log"]

    # Requests

    def handle(self, request):
        length = int(request.headers.get("content-length") or 0)
        body = request.rfile.read(length)
        parts = urlsplit(request.path)
        query = {key: values[0] for key, values in parse_qs(parts.query).items()}
        if self.down:
            request.close_connection = True
            request.connection.close()
            return
        with self.lock:
            self.requests.append((request.command, request.path))
        status, answer = self.route(request, parts.path, query, body)
        data = b"" if answer is None else answer if isinstance(answer, bytes) else json.dumps(answer).encode()
        try:
            request.send_response(status)
            request.send_header("Content-Type", "image/png" if isinstance(answer, bytes) else "application/json")
            request.send_header("Content-Length", str(len(data)))
            request.end_headers()
            request.wfile.write(data)
        except OSError:
            pass

    def route(self, request, path, query, body):
        if path == "/authorize/device":
            self.authorizations.append({key: values[0] for key, values in parse_qs(body.decode()).items()})
            return 200, {"device_code": "device-1", "expires_in": self.authorize_seconds, "interval": 0,
                         "verification_uri_complete": "http://internal:3000/authorize/runner?request=abc"}
        if path == "/token":
            form = parse_qs(body.decode())
            if form["grant_type"] == ["urn:ietf:params:oauth:grant-type:device_code"]:
                assert form["device_code"] == ["device-1"] and form["client_id"] == ["remix-runner"]
                digest = hashlib.sha256(form["code_verifier"][0].encode()).digest()
                challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
                assert challenge == self.authorizations[-1]["code_challenge"]
                answer = self.answers.pop(0) if self.answers else "authorization_pending"
                if answer == "busy":
                    return 503, {}
                if answer != "approved":
                    return 400, {"error": answer, "error_description": f"Said {answer}"}
                return 200, {"access_token": "first", "expires_in": 3600, "client_id": "runner_1",
                             "client_secret": SECRET, "client_secret_expires_at": self.ends_at}
            if form.get("client_secret") != [SECRET]:
                return 401, {"error": "invalid_client", "error_description": "This runner's access has expired"}
            self.token_number += 1
            self.valid_token = f"token-{self.token_number}"
            return 200, {"access_token": self.valid_token, "expires_in": 3600}
        if path.startswith("/storage/"):
            self.link_tokens.append(request.headers.get("authorization"))
            if self.storage == "expired":
                return 403, {"error": "expired"}
            data = self.files[path.rsplit("/", 1)[1]]
            if self.storage == "damaged-once":
                self.storage = "ok"
                return 200, b"x" * len(data)
            return 200, data
        if request.headers.get("authorization") != f"Bearer {self.valid_token}":
            return 401, {"error": "invalid_token", "message": "Expired"}
        method, path = request.command, path.removeprefix("/api/runner/v1")
        data = json.loads(body) if body and method == "POST" else {}
        return self.api(method, path, query, data, body, request)

    def timings(self):
        return {"heartbeatSeconds": self.heartbeat_seconds, "leaseSeconds": 90, "claimWaitSeconds": 5}

    def api(self, method, path, query, data, body, request):
        gone = 410, {"error": "task_not_found", "message": "Gone"}
        if path == "/sessions":
            if self.credential_in_use:
                return 409, {"error": "credential_in_use", "message": "In use"}
            with self.wake:
                self.session_number += 1
                self.session = f"session-{self.session_number}"
                self.sessions.append(data)
                self.wake.notify_all()
            return 200, {"sessionId": self.session, "timings": self.timings(), "notice": self.notice}
        if path.startswith("/sessions/"):
            if path.split("/")[2] != self.session:
                return gone
            if method == "DELETE":
                with self.wake:
                    self.session = ""
                    self.wake.notify_all()
                return 204, None
            self.heartbeats.append(data["tasks"])
            return 200, {"timings": self.timings(), "cancelled": self.cancel}
        if path == "/tasks/claim":
            deadline = time.monotonic() + 5
            with self.wake:
                while True:
                    if data["sessionId"] != self.session:
                        return gone
                    if self.tasks:
                        return 200, self.tasks.pop(0)
                    if not self.wake.wait(max(0, deadline - time.monotonic())):
                        return 204, None
        _, _, id, action, *rest = path.split("/")
        if id in self.gone:
            return gone
        if action == "inputs":
            sha256 = next(iter(list(self.files)[int(rest[0]):]))
            if query.get("direct"):
                return 200, self.files[sha256]
            base = "http://storage.internal:9000" if self.storage == "unsafe" else self.url
            return 200, {"url": f"{base}/storage/{sha256}", "expiresAt": "2030-01-01T00:00:00Z"}
        if action == "outputs":
            assert hashlib.sha256(body).hexdigest() == request.headers["x-content-sha256"]
            self.uploads.setdefault(id, []).append(body)
            self.upload_types.append(request.headers["content-type"])
        elif action == "events":
            self.events.setdefault(id, []).extend(data["events"])
        elif action == "complete":
            self.completed.append((id, data))
        elif action == "fail":
            self.failed.append((id, data))
        return 204, None

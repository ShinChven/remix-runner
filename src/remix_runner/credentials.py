"""The runner's sign-in: environment variables, or config.toml with the secret in the macOS Keychain."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass, field

from .config import config_dir, data_dir, load_settings
from .errors import RunnerError

SERVER, CLIENT_ID, CLIENT_SECRET = "REMIX_RUNNER_SERVER", "REMIX_RUNNER_CLIENT_ID", "REMIX_RUNNER_CLIENT_SECRET"
KEYCHAIN_SERVICE = "remix-runner"
# The user's own keychain. Tests put the path of a temporary one here.
KEYCHAIN: list[str] = []
SAFE = re.compile(r"[A-Za-z0-9._-]{1,200}")


@dataclass(frozen=True)
class Credential:
    server: str
    client_id: str
    client_secret: str = field(repr=False)

    @property
    def owner(self) -> str:
        return f"{self.server} {self.client_id}"


def has_keychain() -> bool:
    return sys.platform == "darwin"


def load() -> Credential:
    settings = load_settings()
    server = os.environ.get(SERVER) or settings.server
    client_id = os.environ.get(CLIENT_ID) or settings.client_id
    if not server or not client_id:
        raise RunnerError("This runner is not registered yet. Run: remix-runner register")
    secret = os.environ.get(CLIENT_SECRET) or (_read_secret(client_id) if has_keychain() else None)
    if not secret:
        where = "the Keychain or " if has_keychain() else ""
        raise RunnerError(f"This runner's secret is not in {where}{CLIENT_SECRET}. Run: remix-runner register")
    return Credential(server, client_id, secret)


def save(credential: Credential) -> None:
    """Keep the secret in the Keychain and the rest in config.toml, whose other lines stay as they are."""
    if not SAFE.fullmatch(credential.client_id) or not SAFE.fullmatch(credential.client_secret):
        raise RunnerError("The client ID or secret contains characters that Remix Studio never uses")
    # Through stdin, because other programs can see a command's arguments.
    line = (f"add-generic-password -U -s {KEYCHAIN_SERVICE} -a {credential.client_id} "
            f"-w {credential.client_secret} {' '.join(KEYCHAIN)}\n")
    subprocess.run(["/usr/bin/security", "-i"], input=line, text=True, capture_output=True, check=False)
    if _read_secret(credential.client_id) != credential.client_secret:
        raise RunnerError("The secret could not be saved in the Keychain. Unlock it and try again")
    _set_lines({"server": credential.server, "client_id": credential.client_id})


def _read_secret(client_id: str) -> str | None:
    found = subprocess.run(
        ["/usr/bin/security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", client_id, "-w", *KEYCHAIN],
        capture_output=True, text=True,
    )
    return found.stdout.strip() or None if found.returncode == 0 else None


def _set_lines(values: dict[str, str]) -> None:
    folder = config_dir()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / "config.toml"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    kept = [line for line in lines if not re.match(rf"\s*({'|'.join(values)})\s*=", line)]
    text = "\n".join([*(f"{key} = {json.dumps(value)}" for key, value in values.items()), *kept]) + "\n"
    partial = path.with_suffix(".part")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def installation_id() -> str:
    """Tells the server two copies of this program apart when they use the same credential."""
    path = data_dir() / "installation-id"
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(uuid.uuid4()))
        return path.read_text().strip()

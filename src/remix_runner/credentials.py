"""The runner's sign-in: environment variables, or config.toml with the secret kept apart from it.

On a Mac the secret is in the Keychain. Elsewhere it is in a file only the user's own account can read.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .config import config_dir, data_dir, load_settings
from .errors import RunnerError
from .hardware import on_colab

SERVER, CLIENT_ID, CLIENT_SECRET = "REMIX_RUNNER_SERVER", "REMIX_RUNNER_CLIENT_ID", "REMIX_RUNNER_CLIENT_SECRET"
KEYCHAIN_SERVICE = "remix-runner"
CIVITAI_TOKEN = "CIVITAI_TOKEN"
# What the token is saved under. Remix Studio's client IDs start with "runner_".
CIVITAI_ACCOUNT = "civitai-token"
# The user's own keychain. Tests put the path of a temporary one here.
KEYCHAIN: list[str] = []
SAFE = re.compile(r"[A-Za-z0-9._-]{1,200}")


class NotRegistered(RunnerError):
    """There is no credential yet. Registering again gives one."""

    code = "not_registered"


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
        raise NotRegistered("This runner is not registered yet. Run: remix-runner register")
    secret = os.environ.get(CLIENT_SECRET) or _read_secret(client_id)
    if not secret:
        # A client ID from the environment needs its secret from there too. Registering would not help.
        error = RunnerError if os.environ.get(CLIENT_ID) else NotRegistered
        raise error(f"This runner's secret is not in {place()} or {CLIENT_SECRET}. Run: remix-runner register")
    return Credential(server, client_id, secret)


def place() -> str:
    """Where the secret is saved, for messages."""
    return "the Keychain" if has_keychain() else str(_secret_file())


def _secret_file() -> Path:
    return config_dir() / "secret.json"


def save(credential: Credential) -> None:
    """Keep the secret in its own place and the rest in config.toml, whose other lines stay as they are."""
    if not SAFE.fullmatch(credential.client_id) or not SAFE.fullmatch(credential.client_secret):
        raise RunnerError("The client ID or secret contains characters that Remix Studio never uses")
    if has_keychain():
        _save_in_keychain(credential.client_id, credential.client_secret)
    else:
        _write_private(_secret_file(), json.dumps({credential.client_id: credential.client_secret}))
    _set_lines({"server": credential.server, "client_id": credential.client_id})


def _save_in_keychain(account: str, secret: str) -> None:
    # Through stdin, because other programs can see a command's arguments.
    line = f"add-generic-password -U -s {KEYCHAIN_SERVICE} -a {account} -w {secret} {' '.join(KEYCHAIN)}\n"
    subprocess.run(["/usr/bin/security", "-i"], input=line, text=True, capture_output=True, check=False)
    if _read_secret(account) != secret:
        raise RunnerError("The secret could not be saved in the Keychain. Unlock it and try again")


def civitai_token() -> str | None:
    return os.environ.get(CIVITAI_TOKEN) or _read_secret(CIVITAI_ACCOUNT, _civitai_file())


def save_civitai_token(token: str) -> None:
    check_civitai_token(token)
    if has_keychain():
        _save_in_keychain(CIVITAI_ACCOUNT, token)
    else:
        _write_private(_civitai_file(), json.dumps({CIVITAI_ACCOUNT: token}))


def check_civitai_token(token: str) -> None:
    if not SAFE.fullmatch(token):
        raise RunnerError("This is not a Civitai token: it is empty or has characters that tokens never have")


def forget_civitai_token() -> bool:
    """Whether there was one."""
    found = _read_secret(CIVITAI_ACCOUNT, _civitai_file()) is not None
    if has_keychain():
        subprocess.run(["/usr/bin/security", "delete-generic-password", "-s", KEYCHAIN_SERVICE, "-a", CIVITAI_ACCOUNT,
                        *KEYCHAIN], capture_output=True, check=False)
    else:
        _civitai_file().unlink(missing_ok=True)
    return found


def _civitai_file() -> Path:
    """Apart from secret.json, which connecting to Remix Studio writes anew."""
    return config_dir() / "civitai.json"


def _write_private(path: Path, text: str) -> None:
    """Nobody else can read it, not even while it is being written."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    partial = path.with_suffix(".part")
    partial.unlink(missing_ok=True)
    with open(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as out:
        out.write(text)
    partial.replace(path)


def _read_secret(client_id: str, file: Path | None = None) -> str | None:
    if not has_keychain():
        try:
            return json.loads((file or _secret_file()).read_text(encoding="utf-8")).get(client_id)
        except (OSError, ValueError, AttributeError):
            return None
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
        # A Colab machine is gone after its session. The server lets the next one take over its runner.
        path.write_text(("temporary-" if on_colab() else "") + str(uuid.uuid4()))
        return path.read_text().strip()

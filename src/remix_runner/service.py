"""Start the runner at login on a Mac, through launchd."""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

from .config import data_dir
from .errors import RunnerError

LABEL = "net.remix-studio.runner"
# Between restarts after an error, so that a refused credential does not hammer the server.
RESTART_SECONDS = 120
# Set for the service: nobody sees a link it shows, so it ends without a credential and starts again later.
MARK = "REMIX_RUNNER_SERVICE"


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def build() -> dict:
    # Folders chosen through the environment must be the same when launchd starts it.
    kept = {key: os.environ[key] for key in ("REMIX_RUNNER_CONFIG", "REMIX_RUNNER_DATA") if key in os.environ}
    return {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, "-P", "-m", "remix_runner", "start"],
        "EnvironmentVariables": {**kept, MARK: "1"},
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": RESTART_SECONDS,
        "ProcessType": "Interactive",  # Background work would be slowed down.
        "ExitTimeOut": 20,
        "StandardErrorPath": str(data_dir() / "logs" / "service.log"),
        "StandardOutPath": "/dev/null",
    }


def _launchctl(*arguments: str) -> subprocess.CompletedProcess:
    if sys.platform != "darwin":
        raise RunnerError("The service is for Macs. Elsewhere, keep `remix-runner start` running yourself")
    return subprocess.run(["/bin/launchctl", *arguments], capture_output=True, text=True)


def _domain() -> str:
    return f"gui/{os.getuid()}"


def is_loaded() -> bool:
    return _launchctl("print", f"{_domain()}/{LABEL}").returncode == 0


def install() -> Path:
    path = plist_path()
    if is_loaded():
        _launchctl("bootout", f"{_domain()}/{LABEL}")
    path.parent.mkdir(parents=True, exist_ok=True)
    (data_dir() / "logs").mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_bytes(plistlib.dumps(build()))
    started = _launchctl("bootstrap", _domain(), str(path))
    if started.returncode:
        raise RunnerError(f"launchd did not accept the service: {started.stderr.strip()}")
    return path


def uninstall() -> bool:
    """Returns whether there was anything to remove."""
    path = plist_path()
    loaded = is_loaded()
    if loaded:
        _launchctl("bootout", f"{_domain()}/{LABEL}")
    existed = path.exists()
    path.unlink(missing_ok=True)
    return loaded or existed

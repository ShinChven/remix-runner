"""Downloads large files over many connections with aria2c, when asked to."""

from __future__ import annotations

import contextlib
import re
import shutil
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

from .errors import Cancelled, DeployError

CONNECTIONS = 16  # The most aria2c allows for one server.
# Below this, one connection is just as fast.
MIN_BYTES = 64 * 1024**2
# aria2c first says goodbye to slow servers. Asked a second time, it ends at once.
STOP_SECONDS = 2
# With --human-readable=false: [#2089b0 409600B/34816000B(1%) CN:16 DL:115228B ETA:4m51s]
READOUT = re.compile(rb"\[#\w+ (\d+)B/(\d+)B")


def find() -> str | None:
    return shutil.which("aria2c")


def control_file(partial: Path) -> Path:
    """Where aria2c notes which pieces it has. While this exists, `partial` has holes."""
    return partial.with_name(f"{partial.name}.aria2")


def bytes_held(partial: Path) -> int:
    """How much of a partial file is really on disk, without its holes."""
    try:
        found = partial.stat()
    except FileNotFoundError:
        return 0
    return min(found.st_size, found.st_blocks * 512) if control_file(partial).exists() else found.st_size


def discard(partial: Path) -> None:
    partial.unlink(missing_ok=True)
    control_file(partial).unlink(missing_ok=True)


def fetch(program: str, url: str, partial: Path, total: int, cancel: threading.Event,
          progress: Callable[[int], None]) -> None:
    """Get `url` into `partial`, continuing an earlier try by this or by a plain download."""
    command = [
        program, "--no-conf", "--no-netrc", f"--max-connection-per-server={CONNECTIONS}", f"--split={CONNECTIONS}",
        "--min-split-size=1M", "--continue=true", "--allow-overwrite=true", "--auto-file-renaming=false",
        "--file-allocation=none", "--auto-save-interval=5", "--timeout=60", "--connect-timeout=30", "--max-tries=5",
        "--retry-wait=2", "--follow-torrent=false", "--follow-metalink=false", "--summary-interval=1",
        "--human-readable=false", "--enable-color=false", "--console-log-level=error", "--download-result=hide",
        f"--dir={partial.parent}", f"--out={partial.name}", url,
    ]
    # In its own session, so that Ctrl+C reaches only the runner, which then stops it cleanly.
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    done = threading.Event()

    def stop_when_cancelled() -> None:
        while not done.wait(0.2):
            if cancel.is_set():
                _stop(process)
                return

    watcher = threading.Thread(target=stop_when_cancelled, daemon=True)
    watcher.start()
    try:
        for line in process.stdout:
            for held, size in READOUT.findall(line):
                if int(size) not in (0, total):
                    raise DeployError("the server's file has another size than expected")
                if int(size):
                    progress(int(held))
        code = process.wait()
    finally:
        done.set()
        watcher.join()
        _stop(process)
        process.stdout.close()
    if cancel.is_set():
        raise Cancelled
    if code:
        raise DeployError(f"aria2c stopped with code {code}")
    if control_file(partial).exists() or partial.stat().st_size != total:
        raise DeployError("the download stopped early")
    progress(total)


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    for _ in range(2):
        process.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(STOP_SECONDS)
            return
    process.kill()
    process.wait()

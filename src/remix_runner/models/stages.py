"""Run one stage of a model in its own process, so that ending the process frees the GPU.

A stage writes one JSON object per line on stdout. Anything else it prints goes to stderr.
It holds its stdin open and exits when that closes, so a stage never outlives the runner.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from ..errors import Cancelled, GenerationFailed, Stalled

POLL_SECONDS = 0.1
TERMINATE_SECONDS = 3
WORK_PREFIX = "remix-runner-work-"


def run_stage(
    command: list[str],
    *,
    name: str,
    env: dict[str, str],
    cancel: threading.Event,
    stall_seconds: float,
    on_message: Callable[[dict], None],
    redact: tuple[str, ...] = (),
) -> None:
    """Run a stage to the end. Always returns or raises with the process gone."""
    if cancel.is_set():
        raise Cancelled
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, env=env,
            text=True, encoding="utf-8",
            start_new_session=True,  # Ctrl-C in the terminal reaches only the runner, which decides.
        )
        lines: queue.Queue[str | None] = queue.Queue()

        def read():
            for line in process.stdout:
                lines.put(line)
            lines.put(None)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            heard = time.monotonic()
            while True:
                if cancel.is_set():
                    raise Cancelled
                if time.monotonic() - heard > stall_seconds:
                    raise Stalled(f"The {name} stage reported nothing for {stall_seconds / 60:g} minutes")
                try:
                    line = lines.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    continue
                if line is None:
                    break
                heard = time.monotonic()
                on_message(json.loads(line))
            code = process.wait()
            if cancel.is_set():
                raise Cancelled
            if code:
                errors.seek(0)
                detail = errors.read().decode("utf-8", "replace")
                raise GenerationFailed(f"The {name} stage failed ({_reason(code)}): {_tail(detail, redact)}")
        finally:
            _stop(process)
            reader.join(timeout=TERMINATE_SECONDS)
            process.stdin.close()
            process.stdout.close()


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(TERMINATE_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _reason(code: int) -> str:
    if code < 0:
        with contextlib.suppress(ValueError):
            return signal.Signals(-code).name
    return f"exit code {code}"


def _tail(text: str, redact: tuple[str, ...]) -> str:
    """The last line of an error, without anything private such as the prompt."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    last = lines[-1] if lines else "no error message"
    for private in filter(None, redact):
        last = last.replace(private, "[hidden]")
    return last[:500]


@contextlib.contextmanager
def keep_awake() -> Iterator[None]:
    """Stop the Mac from sleeping while a task runs."""
    if sys.platform != "darwin":
        yield
        return
    process = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    try:
        yield
    finally:
        process.terminate()
        process.wait()


# The other side: called inside a stage process.


def connect_stage(on_exit: Callable[[], None] = lambda: None) -> Callable[[dict], None]:
    """Set up a stage process and return the function that sends a message to the runner.

    `on_exit` runs when the runner ends or stops the stage, to end a program that the stage started.
    """
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    lock = threading.Lock()

    def exit_with_runner():
        while os.read(0, 1024):
            pass
        on_exit()
        os._exit(1)

    def exit_when_stopped(signum, frame):
        on_exit()
        os._exit(1)

    signal.signal(signal.SIGTERM, exit_when_stopped)
    threading.Thread(target=exit_with_runner, daemon=True).start()

    def send(message: dict) -> None:
        with lock:
            channel.write(json.dumps(message) + "\n")

    return send


@contextlib.contextmanager
def work_folder() -> Iterator[Path]:
    """A folder for prompts and results that only this account can read, deleted afterwards."""
    clear_leftovers()
    with tempfile.TemporaryDirectory(prefix=f"{WORK_PREFIX}{os.getpid()}-") as folder:
        yield Path(folder)


def clear_leftovers() -> None:
    """Delete work folders of runners that were killed before they could do it themselves."""
    for folder in Path(tempfile.gettempdir()).glob(f"{WORK_PREFIX}*-*"):
        pid = folder.name.removeprefix(WORK_PREFIX).split("-")[0]
        if not pid.isdecimal():
            continue
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            shutil.rmtree(folder, ignore_errors=True)
        except PermissionError:
            pass  # Another account's process.

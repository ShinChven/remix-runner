"""Running mlx-serve for one job, inside a stage process. It holds the GPU, and never outlives that process."""

from __future__ import annotations

import json
import socket
import subprocess
import tarfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx

START_SECONDS = 120


def run(work: Path, ask: Callable[[httpx.Client, dict, Callable[[dict], None]], dict | None]) -> tuple[dict, dict]:
    """Unpack the engine, start it on this computer only, and `ask` it for one result.

    Returns the job, read from request.json in the work folder, and the engine's last message.
    """
    from .stages import connect_stage

    engine: subprocess.Popen | None = None

    def stop_engine() -> None:
        if engine and engine.poll() is None:
            engine.kill()

    send = connect_stage(stop_engine)
    asked = json.loads((work / "request.json").read_text())
    send({"stage": "text"})
    with tarfile.open(asked["engine"]) as archive:
        archive.extractall(work / "engine", filter="data")
    program = next((work / "engine").glob("*/mlx-serve"))
    port = free_port()
    log = work / "engine.log"
    with log.open("wb") as out:
        engine = subprocess.Popen(
            [str(program), "--model", asked["model"], "--serve", "--host", "127.0.0.1", "--port", str(port),
             "--no-plugins", "--timeout", "0"],
            stdin=subprocess.DEVNULL, stdout=out, stderr=out,
        )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=None, trust_env=False) as client:
            wait_until_ready(client, engine, log)
            result = ask(client, asked, send)
            if result is None:
                raise RuntimeError(f"mlx-serve ended without a result: {last_line(log)}")
        send({"peak_memory_bytes": peak_memory(engine.pid)})
    except httpx.HTTPError as error:
        raise RuntimeError(f"mlx-serve stopped: {last_line(log) or type(error).__name__}") from error
    finally:
        stop_engine()
        engine.wait()
    return asked, result


def messages(client: httpx.Client, address: str, body: dict) -> Iterator[dict]:
    """What the engine reports about a job, one by one. Raises when it refuses or fails."""
    with client.stream("POST", address, json=body) as response:
        if response.status_code != 200:
            response.read()
            raise RuntimeError(f"mlx-serve refused the job: {error_message(response.text)}")
        for line in response.iter_lines():
            data = line.removeprefix("data:").strip()
            if not line.startswith("data:") or data == "[DONE]":
                continue
            message = json.loads(data)
            if message.get("type") == "error":
                raise RuntimeError(f"mlx-serve failed: {error_message(data)}")
            yield message


def free_port() -> int:
    with socket.socket() as found:
        found.bind(("127.0.0.1", 0))
        return found.getsockname()[1]


def wait_until_ready(client: httpx.Client, engine: subprocess.Popen, log: Path) -> None:
    deadline = time.monotonic() + START_SECONDS
    while time.monotonic() < deadline:
        if engine.poll() is not None:
            raise RuntimeError(f"mlx-serve did not start: {last_line(log)}")
        try:
            if client.get("/health", timeout=5).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"mlx-serve was not ready after {START_SECONDS} seconds")


def error_message(text: str) -> str:
    try:
        found = json.loads(text)
        found = found.get("error", found)
        return str(found.get("message", found) if isinstance(found, dict) else found)
    except ValueError:
        return text[:300]


def peak_memory(pid: int) -> int:
    """What the system counts for the process, GPU memory included. 0 if it does not say."""
    import ctypes

    class Usage(ctypes.Structure):  # rusage_info_v4: a 16-byte UUID, then 64-bit counters.
        _fields_ = [("uuid", ctypes.c_uint8 * 16), ("counters", ctypes.c_uint64 * 35)]

    usage = Usage()
    if ctypes.CDLL(None).proc_pid_rusage(pid, 4, ctypes.byref(usage)):
        return 0
    return usage.counters[28]  # ri_lifetime_max_phys_footprint


def last_line(log: Path) -> str:
    lines = [line.strip() for line in log.read_text(errors="replace").splitlines() if line.strip()]
    return lines[-1] if lines else ""

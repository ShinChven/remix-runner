"""One video, in a process of its own: python -m ...stage <work folder>.

It unpacks mlx-serve, starts it on this computer only, asks for one clip, and saves it as an MP4 with ffmpeg.
mlx-serve holds the GPU, and never outlives this process.
"""

from __future__ import annotations

import base64
import json
import socket
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx

START_SECONDS = 120
# mlx-serve's stage name -> name we report. Others count as part of the stage before them.
STAGES = {
    "Encoding prompt": "text", "Encoding references": "references", "Generating": "denoise",
    "Decoding video": "decode", "Decoding audio": "decode",
}


def main(work: Path) -> None:
    from ..stages import connect_stage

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
            clip = make_clip(client, asked, send)
            if clip is None:
                raise RuntimeError(f"mlx-serve ended without a video: {last_line(log)}")
        send({"peak_memory_bytes": peak_memory(engine.pid)})
    except httpx.HTTPError as error:
        raise RuntimeError(f"mlx-serve stopped: {last_line(log) or type(error).__name__}") from error
    finally:
        stop_engine()
        engine.wait()
    save(clip, asked, work)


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


def make_clip(client: httpx.Client, asked: dict, send: Callable[[dict], None]) -> dict | None:
    body = dict(asked["body"])
    for field, path in asked["frames"].items():
        body[field] = base64.b64encode(Path(path).read_bytes()).decode()
    if asked["references"]:
        body["ref_images"] = [base64.b64encode(Path(path).read_bytes()).decode() for path in asked["references"]]
    with client.stream("POST", "/v1/video/generations", json=body) as response:
        if response.status_code != 200:
            response.read()
            raise RuntimeError(f"mlx-serve refused the job: {error_message(response.text)}")
        steps = None
        for message in events(response.iter_lines()):
            kind = message.get("type")
            if kind == "error":
                raise RuntimeError(f"mlx-serve failed: {error_message(json.dumps(message))}")
            if kind == "complete":
                return message
            if kind == "progress" and (stage := STAGES.get(message.get("stage"))):
                if stage == "denoise":  # It announces a step when it starts. We count finished ones.
                    steps = message["total"]
                    send({"stage": stage, "step": message["step"] - 1, "total": steps})
                    continue
                if stage == "decode" and steps:
                    send({"stage": "denoise", "step": steps, "total": steps})
                    steps = None
                send({"stage": stage})
    return None


def events(lines: Iterator[str]) -> Iterator[dict]:
    for line in lines:
        data = line.removeprefix("data:").strip()
        if line.startswith("data:") and data != "[DONE]":
            yield json.loads(data)


def error_message(text: str) -> str:
    try:
        found = json.loads(text)
        found = found.get("error", found)
        return str(found.get("message", found) if isinstance(found, dict) else found)
    except ValueError:
        return text[:300]


def save(clip: dict, asked: dict, work: Path) -> None:
    """Cut the clip to the length that was asked for: the model only makes certain numbers of frames."""
    (work / "video.rgb").write_bytes(base64.b64decode(clip["data"]))
    command = [asked["ffmpeg"], "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{clip['width']}x{clip['height']}", "-r", str(asked["fps"]), "-i", str(work / "video.rgb")]
    if clip.get("audio_data"):
        (work / "audio.pcm").write_bytes(base64.b64decode(clip["audio_data"]))
        command += ["-f", "s16le", "-ar", str(clip["audio_sample_rate"]), "-ac", str(clip["audio_channels"]),
                    "-i", str(work / "audio.pcm"), "-c:a", "aac", "-b:a", "192k"]
    command += ["-t", str(asked["duration"]), "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(work / "video.mp4")]
    done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"ffmpeg could not save the video: {done.stderr.strip().splitlines()[-1:]}")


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


if __name__ == "__main__":
    main(Path(sys.argv[1]))

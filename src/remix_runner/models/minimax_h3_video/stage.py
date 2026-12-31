"""One video, in a process of its own: python -m ...stage <work folder>.

It unpacks mlx-serve, starts it on this computer only, asks for one clip, and saves it as an MP4 with ffmpeg.
"""

from __future__ import annotations

import base64
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import httpx

from .. import mlx_serve

# mlx-serve's stage name -> name we report. Others count as part of the stage before them.
STAGES = {
    "Encoding prompt": "text", "Encoding references": "references", "Generating": "denoise",
    "Decoding video": "decode", "Decoding audio": "decode",
}


def main(work: Path) -> None:
    asked, clip = mlx_serve.run(work, make_clip)
    save(clip, asked, work)


def make_clip(client: httpx.Client, asked: dict, send: Callable[[dict], None]) -> dict | None:
    body = dict(asked["body"])
    for field, path in asked["frames"].items():
        body[field] = base64.b64encode(Path(path).read_bytes()).decode()
    if asked["references"]:
        body["ref_images"] = [base64.b64encode(Path(path).read_bytes()).decode() for path in asked["references"]]
    steps = None
    for message in mlx_serve.messages(client, "/v1/video/generations", body):
        kind = message.get("type")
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


if __name__ == "__main__":
    main(Path(sys.argv[1]))

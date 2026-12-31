"""One image made by mlx-serve, in a process of its own: python -m ...stage <work folder>."""

from __future__ import annotations

import base64
import sys
from collections.abc import Callable
from pathlib import Path

import httpx

from .. import mlx_serve

# mlx-serve's stage name -> name we report. Others count as part of the stage before them.
STAGES = {"Encoding prompt": "text", "Generating": "denoise", "Decoding image": "decode"}


def main(work: Path) -> None:
    _, image = mlx_serve.run(work, ask)
    (work / "image.png").write_bytes(base64.b64decode(image["data"][0]["b64_json"]))


def ask(client: httpx.Client, asked: dict, send: Callable[[dict], None]) -> dict | None:
    for message in mlx_serve.messages(client, "/v1/images/generations", request_body(asked)):
        kind = message.get("type")
        if kind == "complete":
            return message
        if kind == "progress" and (stage := STAGES.get(message.get("stage"))):
            # It counts a step when it is finished, as we do.
            send({"stage": stage, "step": message["step"], "total": message["total"]} if stage == "denoise"
                 else {"stage": stage})
    return None


def request_body(asked: dict) -> dict:
    body = {
        "prompt": asked["prompt"], "size": f"{asked['width']}x{asked['height']}", "seed": asked["seed"],
        "steps": asked["steps"], "stream": True,
    }
    if asked["loras"]:
        body["lora_paths"] = [lora["path"] for lora in asked["loras"]]
        body["lora_scales"] = [lora["strength"] for lora in asked["loras"]]
    if asked["references"]:
        first, *others = [base64.b64encode(Path(path).read_bytes()).decode() for path in asked["references"]]
        body |= {"mode": "edit", "image": first}
        if others:
            body["ref_images"] = others
    return body


if __name__ == "__main__":
    main(Path(sys.argv[1]))

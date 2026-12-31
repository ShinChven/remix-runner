import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from remix_runner.models import find_version
from remix_runner.protocol import Hardware, ModelManifest, SessionRequest, Task, Timings

PLAN = (Path(__file__).parents[1] / "docs" / "design" / "PLAN.md").read_text(encoding="utf-8")
SHA = "a" * 64


def task(**changes):
    return {
        "id": "t1", "attempt": 1, "model": "minimax-h3-image", "version": "int8", "prompt": "A cup",
        "options": {"aspectRatio": "16:9", "quality": "4K", "seed": None}, "inputs": [],
        "output": {"type": "image"}, **changes,
    }


def reference(**changes):
    return {"index": 0, "type": "image", "role": "reference", "mimeType": "image/png", "bytes": 5, "sha256": SHA,
            **changes}


def test_our_manifest_is_the_one_in_the_plan():
    example = json.loads(next(b for b in re.findall(r"```json\n(.*?)```", PLAN, re.S) if '"protocol"' in b))
    model, version = find_version("minimax-h3-image@int8")
    session = SessionRequest(
        installation_id=example["installationId"], runner_version="0.1.0",
        hardware=Hardware(platform="macos-arm64", device="Apple M1 Max", memory_gb=64),
        models=[model.manifest(version)],
    )
    assert session.to_json() == example


def test_example_task_in_the_plan_is_accepted():
    block = next(b for b in re.findall(r"```json\n(.*?)```", PLAN, re.S) if '"attempt"' in b)
    parsed = Task.model_validate_json(block.replace('"sha256": "…"', f'"sha256": "{SHA}"'))
    assert [item.role for item in parsed.inputs] == ["reference", "reference"]


@pytest.mark.parametrize("bad", [
    {"inputs": [reference(type="model3d")]},
    {"inputs": [reference(role="style")]},
    {"inputs": [reference(index=1)]},
    {"inputs": [reference(type="video")]},  # no length
    {"output": {"type": "text"}},
    {"options": {"steps": 50}},
])
def test_unknown_values_are_refused(bad):
    with pytest.raises(ValidationError):
        Task.model_validate(task(**bad))


def test_video_model_uses_the_same_format():
    block = next(b for b in re.findall(r"```json\n(.*?)```", PLAN, re.S) if b.startswith('"inputLimits"'))
    ModelManifest.model_validate({
        "id": "video-model", "name": "Video", "category": "video", "version": "v1", "revision": "r1",
        "backend": "cuda", "options": {"resolutions": ["768p"], "durations": [4, 15]}, **json.loads("{" + block + "}"),
    })
    Task.model_validate(task(
        inputs=[reference(type="video", mimeType="video/mp4", durationSeconds=3.5)],
        options={"resolution": "768p", "duration": 4}, output={"type": "video"},
    ))


def test_server_may_add_fields_to_a_task():
    Task.model_validate(task(addedLater=True))


def test_timing_limits():
    assert Timings().to_json() == {"heartbeatSeconds": 20, "leaseSeconds": 90, "claimWaitSeconds": 25}
    with pytest.raises(ValidationError):
        Timings(heartbeat_seconds=40, lease_seconds=90)
    with pytest.raises(ValidationError):
        Timings(heartbeat_seconds=4)

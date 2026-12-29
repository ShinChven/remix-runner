import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from remix_runner.errors import Cancelled, GenerationFailed, Stalled
from remix_runner.models.stages import run_stage


def stage(code, cancel, on_message=lambda m: None, stall=30):
    run_stage([sys.executable, "-c", code], name="test", env=dict(os.environ), cancel=cancel, stall_seconds=stall,
              on_message=on_message)


def is_running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


REPORT_PID = "import os, json, time; print(json.dumps({'pid': os.getpid()}), flush=True); "


def test_messages_arrive_while_the_stage_runs(cancel):
    times = []
    stage("import time\nfor i in range(2): print('{\"step\": 1}', flush=True); time.sleep(.4)", cancel,
          lambda m: times.append(time.monotonic()))
    assert times[1] - times[0] > 0.2


@pytest.mark.parametrize("ignore", ["", "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); "])
def test_cancel_ends_the_process(cancel, ignore):
    pids = []
    threading.Timer(0.5, cancel.set).start()
    with pytest.raises(Cancelled):
        stage(ignore + REPORT_PID + "time.sleep(60)", cancel, lambda m: pids.append(m["pid"]))
    assert pids and not is_running(pids[0])


def test_stall_ends_the_process(cancel):
    pids = []
    with pytest.raises(Stalled):
        stage(REPORT_PID + "time.sleep(60)", cancel, lambda m: pids.append(m["pid"]), stall=0.5)
    assert not is_running(pids[0])


def test_failure_gives_the_reason(cancel):
    with pytest.raises(GenerationFailed, match="ValueError: no luck"):
        stage("raise ValueError('no luck')", cancel)
    with pytest.raises(GenerationFailed, match="SIGKILL"):
        stage("import os; os.kill(os.getpid(), 9)", cancel)


def test_stage_exits_when_the_runner_is_killed():
    child = "from remix_runner.models.stages import connect_stage; import os, time; " \
            "connect_stage()({'pid': os.getpid()}); time.sleep(60)"
    parent = (
        "import os, sys, threading; from remix_runner.models.stages import run_stage; "
        f"run_stage([sys.executable, '-c', {child!r}], name='t', env=dict(os.environ), cancel=threading.Event(), "
        "stall_seconds=60, on_message=lambda m: print(m['pid'], flush=True))"
    )
    runner = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, text=True)
    pid = int(runner.stdout.readline())
    assert is_running(pid)
    runner.send_signal(signal.SIGKILL)
    runner.wait()
    deadline = time.monotonic() + 5
    while is_running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not is_running(pid)

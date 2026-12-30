"""Readable progress in the terminal."""

from __future__ import annotations

import sys
import threading
import time

from .models.base import Progress

LABELS = {
    "inputs": "Getting reference files",
    "text": "Reading the prompt",
    "references": "Encoding reference images",
    "denoise": "Generating",
    "decode": "Decoding",
    "upload": "Uploading",
}


class Console:
    def __init__(self):
        self.live = sys.stderr.isatty()
        self.began = time.monotonic()
        self._open_line = False
        self._last = (None, -1)
        # A model can download while the runner already works.
        self._lock = threading.RLock()

    def restart(self) -> None:
        """Count time from now, for a new job."""
        self.began = time.monotonic()

    def say(self, line: str) -> None:
        with self._lock:
            self._close()
            print(line, file=sys.stderr, flush=True)

    def transfer(self, what: str, done: int, total: int) -> None:
        percent = done * 100 // total
        if not self.live:
            percent = percent // 25 * 25  # In a log, four lines per file are enough.
        with self._lock:
            if (what, percent) == self._last:
                return
            self._last = (what, percent)
            line = f"{what}: {percent}% of {total / 1e9:.2f} GB"
            if self.live:
                print(f"\r\033[K{line}", end="", file=sys.stderr, flush=True)
                self._open_line = True
            elif total >= 1e9:
                self.say(line)

    def progress(self, progress: Progress) -> None:
        elapsed = time.monotonic() - self.began
        steps = f" {progress.step}/{progress.total}" if progress.total else ""
        self.say(f"[{int(elapsed // 60):02d}:{int(elapsed % 60):02d}] {LABELS[progress.stage]}{steps}")

    def _close(self) -> None:
        if self._open_line:
            print(file=sys.stderr)
            self._open_line = False

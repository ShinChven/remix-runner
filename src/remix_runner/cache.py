"""Reference files, kept by fingerprint so that variations of a job download each only once."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from .errors import GenerationFailed

DOWNLOAD_TRIES = 3


class InputCache:
    def __init__(self, folder: Path, max_bytes: int, max_age_days: float = 7):
        self.folder = folder
        self.max_bytes = max_bytes
        self.max_age_seconds = max_age_days * 24 * 3600
        self._in_use: set[str] = set()
        self._lock = threading.Lock()

    def prepare(self, owner: str) -> None:
        """Empty the cache if it was filled with another credential, so files never pass between users."""
        marker = self.folder / "owner"
        fingerprint = hashlib.sha256(owner.encode()).hexdigest()
        if not marker.is_file() or marker.read_text() != fingerprint:
            self.clear()
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        marker.write_text(fingerprint)
        for partial in self.folder.glob("*.part"):
            partial.unlink(missing_ok=True)
        self.trim()

    def clear(self) -> int:
        freed = sum(size for _, size, _ in self._entries())
        with contextlib.suppress(FileNotFoundError):
            shutil.rmtree(self.folder)
        return freed

    @contextlib.contextmanager
    def task(self) -> Iterator[Callable[[str, Callable[[Path], None]], tuple[Path, bool]]]:
        """Gives a function that finds or downloads one file. Files stay until the block ends."""
        held: set[str] = set()

        def fetch(sha256: str, download: Callable[[Path], None]) -> tuple[Path, bool]:
            with self._lock:
                self._in_use.add(sha256)
                held.add(sha256)
            return self._fetch(sha256, download)

        try:
            yield fetch
        finally:
            with self._lock:
                self._in_use -= held
            self.trim()

    def _fetch(self, sha256: str, download: Callable[[Path], None]) -> tuple[Path, bool]:
        path = self.folder / sha256
        if path.is_file():
            if _digest(path) == sha256:
                os.utime(path)
                return path, True
            path.unlink()
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        for _ in range(DOWNLOAD_TRIES):
            handle, name = tempfile.mkstemp(suffix=".part", dir=self.folder)
            os.close(handle)
            partial = Path(name)
            try:
                download(partial)
                if _digest(partial) == sha256:
                    partial.replace(path)
                    return path, False
            finally:
                partial.unlink(missing_ok=True)
        raise GenerationFailed("A reference file arrived damaged three times")

    def trim(self) -> None:
        """Drop files unused for a week, then the ones unused longest until the rest fit."""
        entries = sorted(self._entries(), key=lambda entry: entry[2])
        total = sum(size for _, size, _ in entries)
        with self._lock:
            for path, size, used in entries:
                expired = time.time() - used > self.max_age_seconds
                if path.name in self._in_use or not (expired or total > self.max_bytes):
                    continue
                path.unlink(missing_ok=True)
                total -= size

    def _entries(self) -> list[tuple[Path, int, float]]:
        entries = []
        if self.folder.is_dir():
            for path in self.folder.iterdir():
                if len(path.name) == 64 and path.is_file():
                    stat = path.stat()
                    entries.append((path, stat.st_size, stat.st_mtime))
        return entries


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

"""Which model versions are on this machine, and which are active.

    models/
    ├── state.json                         what is deployed and active
    ├── blobs/<sha256>                     downloaded files, each stored once
    └── views/<model>@<version>/<revision> the folder a backend reads: links to blobs,
                                           or to imported files where they already are

Imported files belong to someone else. They are only ever linked to, never changed or deleted.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .errors import ModelNotReady, RunnerError
from .models.base import Version


@dataclass
class StoredFile:
    path: str
    target: str
    sha256: str
    bytes: int
    mtime_ns: int
    imported: bool


@dataclass
class Revision:
    files: list[StoredFile]
    tested: bool = False

    def problem(self) -> str | None:
        """Whether the files are still the ones that were verified. Quick: does not read them."""
        for item in self.files:
            try:
                stat = os.stat(item.target)
            except OSError:
                return f"Model file is missing: {item.target}"
            if (stat.st_size, stat.st_mtime_ns) != (item.bytes, item.mtime_ns):
                return f"Model file has changed since it was verified: {item.target}"
        return None


@dataclass
class Deployment:
    active: bool = False
    current: str | None = None
    revisions: dict[str, Revision] = field(default_factory=dict)


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.blobs = root / "blobs"

    # State

    def read(self) -> dict[str, Deployment]:
        try:
            raw = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
            return {
                key: Deployment(
                    active=entry["active"], current=entry["current"],
                    revisions={
                        name: Revision([StoredFile(**f) for f in rev["files"]], rev["tested"])
                        for name, rev in entry["revisions"].items()
                    },
                )
                for key, entry in raw["deployments"].items()
            }
        except FileNotFoundError:
            return {}
        except (ValueError, KeyError, TypeError) as error:
            raise RunnerError(f"{self.root / 'state.json'} is damaged: {error}") from error

    @contextlib.contextmanager
    def edit(self) -> Iterator[dict[str, Deployment]]:
        """Change the state. Nothing is saved if the block raises."""
        with self._lock("state"):
            state = self.read()
            yield state
            text = json.dumps({"deployments": {k: asdict(v) for k, v in state.items()}}, indent=2)
            partial = self.root / "state.json.part"
            with partial.open("w", encoding="utf-8") as out:
                out.write(text)
                out.flush()
                os.fsync(out.fileno())
            partial.replace(self.root / "state.json")

    # Locks. The system releases them if the process dies.

    @contextlib.contextmanager
    def _lock(self, name: str, *, shared=False, wait=True) -> Iterator[None]:
        folder = self.root / "locks"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f"{name}.lock").open("a") as file:
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(file, mode if wait else mode | fcntl.LOCK_NB)
            yield

    @contextlib.contextmanager
    def deploying(self) -> Iterator[None]:
        """Only one deployment or removal at a time."""
        try:
            lock = self._lock("deploy", wait=False)
            lock.__enter__()
        except BlockingIOError as error:
            raise RunnerError("Another deployment or removal is already running") from error
        try:
            yield
        finally:
            lock.__exit__(None, None, None)

    @contextlib.contextmanager
    def in_use(self, version: Version) -> Iterator[Path]:
        """Hold the active files of a version while a job runs, so they cannot be removed."""
        with self._lock(version.key, shared=True):
            deployment = self.read().get(version.key)
            if not deployment or not deployment.current:
                raise ModelNotReady(f"{version.key} is not deployed. Run: remix-runner models deploy {version.key}")
            if not deployment.active:
                raise ModelNotReady(
                    f"{version.key} is not active. Run: remix-runner models activate {version.key}"
                )
            if deployment.current != version.revision:
                raise ModelNotReady(
                    f"{version.key} was deployed for {deployment.current}, but this runner uses "
                    f"{version.revision}. Run: remix-runner models deploy {version.key}"
                )
            if problem := deployment.revisions[deployment.current].problem():
                raise ModelNotReady(problem)
            yield self.view(version.key, deployment.current)

    def not_in_use(self, version: Version):
        """Wait for running jobs that use a version to finish."""
        return self._lock(version.key)

    # Files

    def view(self, key: str, revision: str) -> Path:
        return self.root / "views" / key / revision

    def build_view(self, version: Version, files: list[StoredFile]) -> Path:
        view = self.view(version.key, version.revision)
        if view.exists():
            shutil.rmtree(view)  # Holds only links; their targets are untouched.
        for item in files:
            link = view / item.path
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(item.target)
        return view

    def delete_unused(self, version: Version) -> int:
        """Delete this version's downloaded files that no deployment refers to. Returns bytes freed."""
        used = {f.sha256 for d in self.read().values() for r in d.revisions.values() for f in r.files if not f.imported}
        freed = 0
        for item in version.files:
            if item.sha256 in used:
                continue
            for path in (self.blobs / item.sha256, self.blobs / f"{item.sha256}.part"):
                with contextlib.suppress(FileNotFoundError):
                    size = path.stat().st_size
                    path.unlink()
                    freed += size
        return freed

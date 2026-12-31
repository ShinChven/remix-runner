"""Deploy model versions: check, download or import, verify, activate."""

from __future__ import annotations

import contextlib
import hashlib
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

import httpx

from . import aria
from .errors import Cancelled, DeployError, RunnerError
from .hardware import detect
from .logs import event
from .models.base import Model, ModelFile, Version
from .store import Deployment, Revision, Store, StoredFile

CHUNK = 4 * 1024 * 1024
TRIES_PER_SOURCE = 3
# Room left for the rest of the system.
SPARE_BYTES = 2 * 1024**3


class Deployer:
    """`say` gets one line per step. `transfer` gets (what, done, total) in bytes, often."""

    def __init__(
        self,
        store: Store,
        *,
        cancel: threading.Event,
        say: Callable[[str], None] = lambda line: None,
        transfer: Callable[[str, int, int], None] = lambda what, done, total: None,
        client: httpx.Client | None = None,
        retry_seconds: float = 2,
        aria2c: str | None = None,
    ):
        self.store, self.cancel = store, cancel
        self.say, self.transfer = say, transfer
        self.client, self.retry_seconds, self.aria2c = client, retry_seconds, aria2c

    def deploy(self, model: Model, version: Version, source: str = "modelscope") -> None:
        """Download, verify and activate."""
        with self.store.deploying():
            self.check(model, version)
            files = [self._obtain(item, source) for item in version.files]
            self._finish(version, files)

    def import_from(self, model: Model, version: Version, folder: Path, *, move: bool = False) -> None:
        """Use files already on disk, where they are. They are read, never copied or changed.

        With `move`, they are moved into the runner's own space once verified, and belong to it.
        """
        folder = folder.expanduser().resolve()
        with self.store.deploying():
            self._check_machine(model, version)
            if not folder.is_dir():
                raise DeployError(f"There is no folder {folder}")
            for item in version.files:
                path = folder / item.path
                if not path.is_file():
                    raise DeployError(f"Missing file: {path}")
                if path.stat().st_size != item.bytes:
                    raise DeployError(f"{path} has the wrong size: {path.stat().st_size:,} bytes, not {item.bytes:,}")
            files = []
            for item in version.files:
                path = (folder / item.path).resolve()
                before = path.stat()
                if self._hash(path, item) != item.sha256:
                    raise DeployError(f"{path} is damaged: its SHA-256 does not match")
                files.append(_stored(item, path, before.st_mtime_ns, imported=True))
            self.say(f"Verified {len(files)} files")
            if move:
                files = self._take(version, files)
            self._finish(version, files)

    def remove(self, version: Version, revision: str | None = None) -> int:
        """Delete a version, after any job using it ends. Imported files stay. Returns bytes freed."""
        with self.store.deploying(), self.store.not_in_use(version):
            with self.store.edit() as state:
                deployment = state.get(version.key)
                if deployment is None:
                    names = []
                elif revision is None:
                    names = list(deployment.revisions)
                    del state[version.key]
                else:
                    if revision not in deployment.revisions:
                        raise RunnerError(f"{version.key} has no revision {revision}")
                    if revision == deployment.current:
                        raise RunnerError(f"{revision} is in use. Remove the whole version instead")
                    names = [revision]
                    del deployment.revisions[revision]
            for name in names:
                shutil.rmtree(self.store.view(version.key, name), ignore_errors=True)
            freed = self.store.delete_unused(version)
        event("model version removed", version=version.key, bytes_freed=freed)
        return freed

    def check(self, model: Model, version: Version) -> None:
        """Whether the version can run here and fits on the disk."""
        self._check_machine(model, version)
        self._check_disk(version)

    # Steps

    def _take(self, version: Version, files: list[StoredFile]) -> list[StoredFile]:
        """Move verified files into the store. A rename on one disk, so it needs no extra space."""
        self.store.blobs.mkdir(parents=True, exist_ok=True)
        device = self.store.blobs.stat().st_dev
        if any(Path(item.target).stat().st_dev != device for item in files):
            raise DeployError(f"The files are on another disk than {self.store.root}, so they cannot be moved")
        by_path = {item.path: item for item in version.files}
        with self.store.not_in_use(version):
            for item in files:
                blob, catalogued = self.store.blobs / item.sha256, by_path[item.path]
                if Path(item.target) != blob:
                    if blob.exists() and self._hash(blob, catalogued) == item.sha256:
                        # Another version shares this file, and would take a replaced one for a changed one.
                        Path(item.target).unlink()
                        item.mtime_ns = blob.stat().st_mtime_ns
                    else:
                        Path(item.target).replace(blob)
                item.target, item.imported = str(blob), False
        self.say(f"Moved {len(files)} files into {self.store.root}")
        return files

    def _check_machine(self, model: Model, version: Version) -> None:
        if problems := model.check_machine(version, detect()):
            raise DeployError(f"{version.name} cannot run here. " + ". ".join(problems))

    def _check_disk(self, version: Version) -> None:
        self.store.blobs.mkdir(parents=True, exist_ok=True)
        needed = 0
        for item in version.files:
            if not (self.store.blobs / item.sha256).exists():
                partial = self.store.blobs / f"{item.sha256}.part"
                needed += item.bytes - min(aria.bytes_held(partial), item.bytes)
        free = shutil.disk_usage(self.store.blobs).free
        if needed and needed + SPARE_BYTES > free:
            raise DeployError(
                f"Not enough disk space: {needed / 1e9:.1f} GB to download plus {SPARE_BYTES / 1e9:.1f} GB spare, "
                f"but only {free / 1e9:.1f} GB is free"
            )

    def _obtain(self, item: ModelFile, source: str) -> StoredFile:
        blob = self.store.blobs / item.sha256
        if blob.exists():
            if blob.stat().st_size == item.bytes and self._hash(blob, item) == item.sha256:
                self.say(f"Already here: {item.path}")
                return _stored(item, blob, blob.stat().st_mtime_ns, imported=False)
            self.say(f"Damaged, downloading again: {item.path}")
            blob.unlink()
        self._download(item, source)
        return _stored(item, blob, blob.stat().st_mtime_ns, imported=False)

    def _download(self, item: ModelFile, source: str) -> None:
        partial = self.store.blobs / f"{item.sha256}.part"
        order = sorted(item.sources, key=lambda name: name != source)  # The chosen source first, if it has the file.
        last_error: Exception | None = None
        client = self.client or httpx.Client(timeout=60, follow_redirects=True)
        with contextlib.nullcontext() if self.client else client:
            for name in order:
                for attempt in range(TRIES_PER_SOURCE):
                    if attempt and self.cancel.wait(self.retry_seconds * attempt):
                        raise Cancelled
                    try:
                        self._fetch(client, item.sources[name], partial, item)
                        if self._hash(partial, item) != item.sha256:
                            aria.discard(partial)
                            raise DeployError("the SHA-256 does not match")
                    except (httpx.HTTPError, OSError, DeployError) as error:
                        last_error = error
                        self.say(f"Problem with {item.path} from {name}: {error or type(error).__name__}")
                        continue
                    partial.replace(self.store.blobs / item.sha256)
                    self.say(f"Downloaded and verified {item.path}")
                    return
        raise DeployError(f"Could not download {item.path}: {last_error}")

    def fetch_one(self, item: ModelFile, partial: Path, address: Callable[[], str]) -> None:
        """Download one file that is not part of a model, and check it. `address` is asked before every try.

        Addresses may hold a signature that lets anyone download, so no message shows them.
        """
        problem = ""
        client = self.client or httpx.Client(timeout=60, follow_redirects=True)
        with contextlib.nullcontext() if self.client else client:
            for attempt in range(TRIES_PER_SOURCE):
                if attempt and self.cancel.wait(self.retry_seconds * attempt):
                    raise Cancelled
                url = address()
                try:
                    self._fetch(client, url, partial, item)
                    if self._hash(partial, item) == item.sha256:
                        self.say(f"Downloaded and verified {item.path}")
                        return
                    aria.discard(partial)
                    problem = "the SHA-256 does not match"
                except httpx.HTTPStatusError as error:
                    problem = f"the file server answered with error {error.response.status_code}"
                except httpx.HTTPError as error:
                    problem = type(error).__name__
                except (OSError, DeployError) as error:
                    problem = str(error)
                self.say(f"Problem with {item.path}: {problem}")
        raise DeployError(f"Could not download {item.path}: {problem}")

    def _fetch(self, client: httpx.Client, url: str, partial: Path, item: ModelFile) -> None:
        size = partial.stat().st_size if partial.exists() else 0
        in_pieces = aria.control_file(partial).exists()
        if size > item.bytes or (in_pieces and not self.aria2c):
            aria.discard(partial)
            size, in_pieces = 0, False
        if size == item.bytes and not in_pieces:
            return
        if self.aria2c and (in_pieces or item.bytes >= aria.MIN_BYTES):
            try:
                aria.fetch(self.aria2c, url, partial, item.bytes, self.cancel,
                           lambda done: self.transfer(f"Downloading {item.path}", done, item.bytes))
            except (OSError, DeployError):
                if not aria.bytes_held(partial):
                    # It cannot download anything here, for example without certificates.
                    aria.discard(partial)
                    self.aria2c = None
                raise
            return
        headers = {"Range": f"bytes={size}-"} if size else {}
        with client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            resumed = response.status_code == 206
            if resumed and not response.headers.get("content-range", "").startswith(f"bytes {size}-"):
                raise DeployError("the server sent the wrong part of the file")
            size = size if resumed else 0
            with partial.open("ab" if resumed else "wb") as out:
                for chunk in response.iter_bytes(CHUNK):
                    if self.cancel.is_set():
                        raise Cancelled
                    size += len(chunk)
                    if size > item.bytes:
                        raise DeployError("the server sent more than expected")
                    out.write(chunk)
                    self.transfer(f"Downloading {item.path}", size, item.bytes)
        if size != item.bytes:
            raise DeployError("the download stopped early")

    def _hash(self, path: Path, item: ModelFile) -> str:
        digest, done = hashlib.sha256(), 0
        with path.open("rb") as file:
            while chunk := file.read(CHUNK):
                if self.cancel.is_set():
                    raise Cancelled
                digest.update(chunk)
                done += len(chunk)
                self.transfer(f"Verifying {item.path}", done, item.bytes)
        return digest.hexdigest()

    def _finish(self, version: Version, files: list[StoredFile]) -> None:
        """Make the files current. Until then the active revision is untouched."""
        with self.store.not_in_use(version):
            self.store.build_view(version, files)
        with self.store.edit() as state:
            deployment = state.setdefault(version.key, Deployment())
            deployment.revisions[version.revision] = Revision(files)
            deployment.current, deployment.active = version.revision, True
        event("model version active", version=version.key, revision=version.revision)


def set_active(store: Store, version: Version, active: bool, revision: str | None = None) -> None:
    with store.edit() as state:
        deployment = state.get(version.key)
        if deployment is None:
            raise RunnerError(f"{version.key} is not deployed. Run: remix-runner models deploy {version.key}")
        if active:
            chosen = revision or deployment.current or version.revision
            found = deployment.revisions.get(chosen)
            if found is None:
                raise RunnerError(f"{version.key} has no revision {chosen}")
            if problem := found.problem():
                raise RunnerError(problem)
            deployment.current = chosen
        deployment.active = active
    event("model version activated" if active else "model version deactivated", version=version.key)


def _stored(item: ModelFile, path: Path, mtime_ns: int, *, imported: bool) -> StoredFile:
    return StoredFile(item.path, str(path), item.sha256, item.bytes, mtime_ns, imported)

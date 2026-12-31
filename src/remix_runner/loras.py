"""The user's own LoRAs on this machine.

    models/loras/
    ├── my-style/
    │   ├── lora.safetensors   a copy of the user's file, never changed
    │   └── info.json
    └── .downloads/            files that are not complete yet

The Turbo LoRAs that make a model fast are not here. They are part of the model's own files.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import threading
import unicodedata
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from . import lora_files
from .errors import Cancelled, ModelNotReady
from .logs import event
from .lora_files import BASES, LoraError, time_width
from .models.base import LoraUse, Version
from .protocol import LoraOffer, LoraSupport
from .store import Store

MAX_LORAS = 4  # In one job.
CHUNK = 4 * 1024 * 1024
SPARE_BYTES = 2 * 1024**3


@dataclass(frozen=True)
class Lora:
    """What info.json holds. `slug` is the name of the folder."""

    name: str
    sha256: str
    bytes: int
    mtime_ns: int
    bases: list[str]
    strength: float = 1.0
    trigger: str | None = None
    # The page it came from, and Civitai's identifier.
    source: str | None = None
    air: str | None = None
    # The inputs of its time layers, and whether it has no others.
    time_width: int | None = None
    only_time: bool = False
    # Added with --allow-partial: some of its layers fit nothing.
    partial: bool = False
    slug: str = field(default="", compare=False)

    def fits(self, version: Version) -> bool:
        return version.lora_base in self.bases and not (self.only_time and self._misses_time(version))

    def is_partial(self, version: Version) -> bool:
        return self.partial or self._misses_time(version)

    def _misses_time(self, version: Version) -> bool:
        return self.time_width not in (None, time_width(version))


class Loras:
    def __init__(self, store: Store):
        self.store = store
        self.root = store.root / "loras"

    def all(self) -> list[Lora]:
        """Every LoRA, by name. Folders without a readable info.json are skipped."""
        known = {item.name for item in fields(Lora)}
        found = []
        for path in sorted(self.root.glob("[!.]*/info.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                found.append(Lora(**{key: value for key, value in raw.items() if key in known - {"slug"}},
                                  slug=path.parent.name))
            except (OSError, ValueError, TypeError, AttributeError) as error:
                event("lora skipped", 30, folder=path.parent.name, error=str(error))
        return found

    def path(self, lora: Lora) -> Path:
        return self.root / lora.slug / "lora.safetensors"

    def problem(self, lora: Lora) -> str | None:
        """Whether the file is still the one that was checked. Quick: does not read it."""
        try:
            stat = self.path(lora).stat()
        except OSError:
            return f"The file of LoRA {lora.name} is missing"
        if (stat.st_size, stat.st_mtime_ns) != (lora.bytes, lora.mtime_ns):
            return f"The file of LoRA {lora.name} has changed since it was added. Add it again"
        return None

    def find(self, wanted: str) -> Lora:
        """By folder name, or by name if only one has it."""
        found = self.all()
        matches = [lora for lora in found if lora.slug == wanted] or \
            [lora for lora in found if lora.name.casefold() == wanted.casefold()]
        if len(matches) == 1:
            return matches[0]
        names = ", ".join(lora.slug for lora in matches or found) or "none yet"
        raise LoraError(f"{'Several LoRAs are' if matches else 'There is no LoRA'} called '{wanted}'. "
                        f"You have: {names}")

    # What a model version can use

    def offer(self, version: Version) -> LoraSupport | None:
        """What the server is told. None for a version that takes no LoRAs."""
        if version.lora_base is None:
            return None
        return LoraSupport(max=MAX_LORAS, items=[
            LoraOffer(key=lora.sha256, name=plain_name(lora.name), strength=lora.strength, trigger=lora.trigger,
                      partial=lora.is_partial(version))
            for lora in self.all() if lora.fits(version) and not self.problem(lora)
        ])

    @contextlib.contextmanager
    def in_use(self, version: Version, wanted: Iterable[tuple[str, float]]) -> Iterator[tuple[LoraUse, ...]]:
        """Hold the LoRAs of a job, given as (SHA-256, strength), so that they cannot be removed while it runs."""
        wanted = list(wanted)
        with contextlib.ExitStack() as held:
            for key, _ in wanted:
                held.enter_context(self.store.lock(f"lora-{key}", shared=True))
            by_key = {lora.sha256: lora for lora in self.all()} if wanted else {}
            uses = []
            for key, strength in wanted:
                lora = by_key.get(key)
                if lora is None:
                    raise ModelNotReady(f"This runner does not have the LoRA {key[:12]} that the job uses")
                if problem := self.problem(lora):
                    raise ModelNotReady(problem)
                check_fits(lora, version)
                uses.append(LoraUse(self.path(lora), strength, lora.name))
            yield tuple(uses)

    # Adding and removing

    def partial_file(self, sha256: str) -> Path:
        """Where a download goes until it is complete, so that it can continue later."""
        folder = self.root / ".downloads"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{sha256}.part"

    def check_disk(self, bytes: int) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.root).free
        if bytes + SPARE_BYTES > free:
            raise LoraError(f"Not enough disk space: {bytes / 1e9:.2f} GB for the LoRA plus {SPARE_BYTES / 1e9:.1f} GB "
                            f"spare, but only {free / 1e9:.1f} GB is free")

    def by_sha256(self, sha256: str) -> Lora | None:
        return next((lora for lora in self.all() if lora.sha256 == sha256), None)

    def copy_in(self, source: Path, cancel: threading.Event) -> tuple[Path, str]:
        """Copy the user's file and take its SHA-256 on the way. Returns the copy, which `add` then moves."""
        try:
            self.check_disk(source.stat().st_size)
            partial = self.partial_file(f"copy-{uuid.uuid4().hex}")
            digest = hashlib.sha256()
            try:
                with source.open("rb") as file, partial.open("xb") as out:
                    while chunk := file.read(CHUNK):
                        if cancel.is_set():
                            raise Cancelled
                        digest.update(chunk)
                        out.write(chunk)
            except BaseException:
                partial.unlink(missing_ok=True)
                raise
        except OSError as error:
            raise LoraError(f"Cannot copy {source}: {error.strerror or error}") from error
        return partial, digest.hexdigest()

    def add(self, file: Path, sha256: str, name: str, bases: list[str], *, allow_partial: bool = False,
            strength: float | None = None, trigger: str | None = None, source: str | None = None,
            air: str | None = None) -> Lora:
        """Check a file that is already in `.downloads` against its bases, and keep it. The file is moved."""
        name = plain_name(name)
        checked = check(file, bases, allow_partial=allow_partial)
        with self.store.lock("loras"):
            if old := self.by_sha256(sha256):
                if self.problem(old):  # The new copy is good, so it replaces the old one.
                    file.replace(self.path(old))
                else:
                    file.unlink()
                stat = self.path(old).stat()
                # The same file keeps its folder, and gains what was given now.
                checked["partial"] = checked["partial"] or old.partial
                lora = replace(old, **checked, name=name, bases=sorted({*old.bases, *bases}),
                               strength=old.strength if strength is None else strength,
                               trigger=trigger or old.trigger, source=source or old.source, air=air or old.air,
                               mtime_ns=stat.st_mtime_ns)
                self._write_info(self.root / old.slug, lora)
            else:
                stat = file.stat()
                lora = Lora(name=name, sha256=sha256, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                            bases=sorted(set(bases)), strength=1.0 if strength is None else strength,
                            trigger=trigger, source=source, air=air, **checked)
                lora = replace(lora, slug=self._free_slug(name))
                building = self.root / f".adding-{uuid.uuid4().hex}"
                building.mkdir(parents=True)
                try:
                    file.replace(building / "lora.safetensors")
                    self._write_info(building, lora)
                    building.rename(self.root / lora.slug)
                except BaseException:
                    shutil.rmtree(building, ignore_errors=True)
                    raise
        event("lora added", lora=lora.slug, bases=lora.bases, partial=lora.partial)
        return lora

    def remove(self, lora: Lora) -> int:
        """Delete a LoRA. Returns the bytes freed."""
        try:
            with self.store.lock(f"lora-{lora.sha256}", wait=False), self.store.lock("loras"):
                shutil.rmtree(self.root / lora.slug)
        except BlockingIOError:
            raise LoraError(f"A job is using {lora.name}. Try again when it is done") from None
        except FileNotFoundError:
            pass
        event("lora removed", lora=lora.slug)
        return lora.bytes

    def _write_info(self, folder: Path, lora: Lora) -> None:
        partial = folder / "info.json.part"
        values = {key: value for key, value in asdict(lora).items() if key != "slug" and value is not None}
        with partial.open("w", encoding="utf-8") as out:
            json.dump(values, out, indent=2, ensure_ascii=False)
            out.flush()
            os.fsync(out.fileno())
        partial.replace(folder / "info.json")

    def _free_slug(self, name: str) -> str:
        plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
        start = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")[:40].strip("-") or "lora"
        slug, number = start, 2
        while (self.root / slug).exists():
            slug, number = f"{start}-{number}", number + 1
        return slug


def plain_name(name: str) -> str:
    """A name that Remix Studio accepts. One it refuses would keep the whole runner from going online."""
    kept = "".join(" " if unicodedata.category(letter) == "Cc" or letter in "<>" else letter for letter in name)
    return " ".join(kept.split())[:200].strip() or "LoRA"


def check(file: Path, bases: list[str], *, allow_partial: bool = False) -> dict:
    """Compare a file with each base it is meant for. Returns what Lora keeps of the answer."""
    lora = lora_files.read(file)
    unfit: set[str] = set()
    width, only_time = None, False
    for id in bases:
        base = BASES[id]
        fit = lora_files.compare(lora, base)
        if not fit.layers:
            raise LoraError(f"This LoRA is not for {base.name}: none of its layers fit")
        if fit.unfit and not allow_partial:
            some = ", ".join(fit.unfit[:3])
            raise LoraError(f"{len(fit.unfit)} layers of this LoRA do not fit {base.name}, for example {some}. "
                            "It may be made for another model. To use only the rest, add --allow-partial")
        unfit.update(fit.unfit)
        width, only_time = fit.time_width or width, fit.only_time
    return {"time_width": width, "only_time": only_time, "partial": bool(unfit)}


def check_fits(lora: Lora, version: Version) -> None:
    if version.lora_base is None:
        raise LoraError(f"{version.name} takes no LoRAs")
    if not lora.fits(version):
        raise LoraError(f"{lora.name} is for {', '.join(lora.bases)}, which {version.name} is not")

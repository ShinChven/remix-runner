"""Go online, take tasks one at a time, and report on them.

Three threads share one Worker:

- the work thread claims a task, renders it and uploads the result
- the heartbeat thread keeps the session and the task's lease alive, and hears about cancellations
- the events thread sends progress and log lines, and holds them while the server is out of reach

The main thread only waits for Ctrl-C. The first one finishes the current task, a second one returns
it to the queue at once.
"""

from __future__ import annotations

import random
import secrets
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime

from pydantic import ValidationError

from . import __version__
from .cache import InputCache
from .client import ApiError, Client, Gone, Offline, Refused
from .config import Settings
from .console import Console
from .errors import Cancelled, InvalidRequest, ModelNotReady, RunnerError
from .hardware import detect
from .logs import event
from .loras import MAX_LORAS, Loras
from .models import MODELS, all_versions
from .models.base import GenerateRequest, Model, Progress, Version
from .models.stages import keep_awake, work_folder
from .protocol import (
    CompleteRequest,
    EventsRequest,
    FailRequest,
    HeldTask,
    LogEvent,
    ModelManifest,
    ProgressEvent,
    SessionRequest,
    Task,
    Timings,
)
from .store import Store

# After a server restart, runners come back spread over this long, not all at once.
RECONNECT_SECONDS = 30
# How long to wait for another machine, or this one before a crash, to let go of the credential.
CREDENTIAL_WAIT_SECONDS = 120
# Errors the server itself answers with, in a row, before giving up on one call.
SERVER_ERRORS = 10
EVENTS_EVERY_SECONDS = 1
MAX_HELD_EVENTS = 1000
EVENTS_PER_REQUEST = 100
STOPPED = "runner_stopped"


class CurrentTask:
    """One attempt at a task, and the events waiting to be sent for it."""

    def __init__(self, id: str, attempt: int):
        self.id = id
        self.held = HeldTask(id=id, attempt=attempt)
        self.cancel = threading.Event()
        self.gone = False
        self._seq = 0
        self._events: list[ProgressEvent | LogEvent] = []
        self._lock = threading.Lock()
        self._sending = threading.Lock()

    def progress(self, progress: Progress, cached: bool | None = None) -> None:
        self._add(ProgressEvent, stage=progress.stage, step=progress.step, total=progress.total, cached=cached)

    def log(self, message: str, level: str = "info") -> None:
        self._add(LogEvent, level=level, message=message[:2000])

    def _add(self, kind, **fields) -> None:
        with self._lock:
            self._seq += 1
            now = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            self._events.append(kind(seq=self._seq, time=now, **fields))
            del self._events[:-MAX_HELD_EVENTS]

    def flush(self, client: Client) -> None:
        """Send what is waiting. Events stay until the server has them."""
        with self._sending:
            while True:
                with self._lock:
                    batch = self._events[:EVENTS_PER_REQUEST]
                if not batch:
                    return
                try:
                    client.send_events(self.id, EventsRequest(attempt=self.held.attempt, events=batch))
                except (Gone, Refused, Offline):
                    raise
                except RunnerError as error:
                    event("events refused", 30, task=self.id, error=str(error))
                with self._lock:
                    last = batch[-1].seq
                    self._events = [item for item in self._events if item.seq > last]


class Worker:
    def __init__(self, client: Client, cache: InputCache, store: Store, settings: Settings, installation_id: str,
                 console: Console):
        self.client = client
        self.cache = cache
        self.store = store
        self.loras = Loras(store)
        self.settings = settings
        self.installation_id = installation_id
        self.console = console
        self.timings = Timings()
        self.stopping = threading.Event()
        self.finished = threading.Event()
        self.beat = threading.Event()
        self.current: CurrentTask | None = None
        self.error: RunnerError | None = None
        self._session = ""
        self._offered: list[ModelManifest] = []
        self._session_lock = threading.Lock()
        self._online = False
        self._notice: str | None = None

    # The main thread

    def run(self, *, models_coming: bool = False) -> None:
        """With `models_coming` it goes online without a model, and offers one as soon as it is ready."""
        if not models_coming and not self._ready_models():
            raise ModelNotReady("No model version is ready. Run: remix-runner doctor")
        threads = [threading.Thread(target=self._guard, args=(work,), name=work.__name__, daemon=True)
                   for work in (self._work, self._heartbeats, self._events)]
        for thread in threads:
            thread.start()
        while not self.finished.wait(0.2):
            if self.stopping.is_set() and self.current is None:
                break
        # Ends a waiting claim at once, and returns whatever this runner still holds.
        self.stopping.set()
        self.finished.set()
        self.beat.set()
        if current := self.current:
            current.cancel.set()
        self._close_session()
        threads[0].join(10)
        if self.error:
            raise self.error
        self.console.say("Offline")

    def stop(self) -> None:
        """Take no more tasks, and end after the current one."""
        self.stopping.set()

    def stop_now(self) -> None:
        """Give the current task back and end."""
        self.stopping.set()
        if current := self.current:
            current.cancel.set()

    def _guard(self, work: Callable[[], None]) -> None:
        try:
            work()
        except Exception as error:
            event("runner stopped by an error", 40, thread=work.__name__, error=f"{type(error).__name__}: {error}")
            self.error = self.error or (error if isinstance(error, RunnerError) else
                                        RunnerError(f"Unexpected error: {type(error).__name__}: {error}"))
            self.stop_now()
            if work == self._work:
                self.finished.set()
        else:
            if work == self._work:
                self.finished.set()

    # Session

    def _ready_models(self) -> list[ModelManifest]:
        hardware, state = detect(), self.store.read()
        manifests = []
        for model, version in all_versions():
            deployment = state.get(version.key)
            if not deployment or not deployment.active:
                continue
            if deployment.current != version.revision or deployment.revisions[deployment.current].problem():
                continue
            if model.check_machine(version, hardware):
                continue
            manifests.append(self._offer(model, version))
        return manifests

    def _offer(self, model: Model, version: Version) -> ModelManifest:
        """What the model can do, with the LoRAs this machine has for it."""
        offer = model.manifest(version, small_images=self.settings.small_images)
        return offer.model_copy(update={"loras": self.loras.offer(version)}) if version.lora_base else offer

    def _open_session(self, replacing: str) -> None:
        """Go online, or come back after the server forgot the session. Two threads may notice at once."""
        with self._session_lock:
            if self._session != replacing or self.finished.is_set():
                return
            offered = self._ready_models()
            request = SessionRequest(
                installation_id=self.installation_id, runner_version=__version__, hardware=detect(), slots=1,
                models=offered,
            )
            began = time.monotonic()
            while True:
                try:
                    reply = self.client.open_session(request)
                    break
                except ApiError as error:
                    if error.code != "credential_in_use" or time.monotonic() - began > CREDENTIAL_WAIT_SECONDS:
                        raise
                    self.console.say("This credential is online on another machine. Waiting for it to go offline")
                    if self.stopping.wait(10):
                        raise Cancelled from None
            self._session, self._offered, self.timings = reply.session_id, offered, reply.timings
        # The server gives back tasks that a new session does not list, so list them now.
        self.beat.set()
        event("online", server=self.client.server, models=[f"{m.id}@{m.version}" for m in offered])
        self._mark_online(True)
        self._show_notice(reply.notice)

    def _close_session(self) -> None:
        if not self._session:
            return
        try:
            self.client.close_session(self._session)
        except RunnerError as error:
            event("could not close the session", 30, error=str(error))

    def _mark_online(self, online: bool, reason: str = "") -> None:
        if online == self._online:
            return
        self._online = online
        if online:
            self.console.say(f"Online at {self.client.server}")
        else:
            event("connection lost", 30, error=reason)
            self.console.say(f"Connection lost: {reason}. Trying again")

    def _show_notice(self, notice: str | None) -> None:
        if notice and notice != self._notice:
            self.console.say(notice)
        self._notice = notice

    def _wait_to_retry(self, error: Offline, attempt: int, stop: threading.Event) -> None:
        self._mark_online(False, str(error))
        stop.wait(max(error.retry_after, random.uniform(1, min(RECONNECT_SECONDS, 4 * 2**min(attempt, 5)))))

    # The heartbeat thread

    def _heartbeats(self) -> None:
        failures = 0
        while not self.finished.is_set():
            wait = 1 if not self._session else self.timings.heartbeat_seconds
            if failures:
                wait = min(wait, random.uniform(1, 10))
            self.beat.wait(wait)
            self.beat.clear()
            session, current = self._session, self.current
            if not session or self.finished.is_set():
                continue
            try:
                reply = self.client.heartbeat(session, [current.held] if current else [])
            except Offline as error:
                failures += 1
                self._mark_online(False, str(error))
                continue
            except Gone:
                try:
                    self._open_session(replacing=session)
                except Offline:
                    failures += 1
                continue
            except Cancelled:
                return
            failures = 0
            self.timings = reply.timings
            self._mark_online(True)
            self._show_notice(reply.notice)
            if current and current.held in reply.cancelled:
                current.gone = True
                current.cancel.set()

    # The events thread

    def _events(self) -> None:
        while not self.finished.wait(EVENTS_EVERY_SECONDS):
            current = self.current
            if not current or current.gone:
                continue
            try:
                current.flush(self.client)
            except Offline:
                self.finished.wait(random.uniform(1, 5))
            except Gone:
                current.gone = True
                current.cancel.set()

    # The work thread

    def _work(self) -> None:
        failures = 0
        while not self.stopping.is_set():
            session, asked = self._session, time.monotonic()
            try:
                # A version was deployed, activated or broken, or a LoRA added or removed, since the server last heard.
                if not session or self._ready_models() != self._offered:
                    self._open_session(replacing=session)
                    session = self._session
                raw = self.client.claim(session, self.timings.claim_wait_seconds)
            except Offline as error:
                failures += 1
                self._wait_to_retry(error, failures, self.stopping)
                continue
            except Gone:
                if self.stopping.is_set():
                    return
                try:
                    self._open_session(replacing=session)
                except Offline as error:
                    failures += 1
                    self._wait_to_retry(error, failures, self.stopping)
                continue
            except Cancelled:
                return
            failures = 0
            self._mark_online(True)
            if raw is None:
                # An answer that came at once means the server is shutting down.
                if time.monotonic() - asked < 1:
                    self.stopping.wait(1)
                continue
            if self.stopping.is_set():
                return  # Closing the session gives it back.
            self._handle(raw)

    def _handle(self, raw: dict) -> None:
        try:
            current = CurrentTask(raw["id"], raw["attempt"])
        except (KeyError, ValidationError) as error:
            raise RunnerError("The server sent a task without an ID") from error
        self.current = current
        began = time.monotonic()
        try:
            self._render(raw, current)
        except Cancelled:
            if current.gone or not self.stopping.is_set():
                self.console.say("The job was cancelled")
                event("task cancelled", task=current.id)
            else:
                self.console.say("Returning the job to the queue")
                self._report_failure(current, STOPPED, "The runner was stopped", True, insist=False)
        except Gone:
            self.console.say("The job was deleted, or another runner took it over")
            event("task gone", task=current.id)
        except Refused:
            raise
        except Exception as error:
            known = isinstance(error, RunnerError)
            message = str(error) if known else f"Unexpected error: {type(error).__name__}"
            code, retryable = (error.code, error.retryable) if known else ("generation_failed", True)
            event("task failed", 40, task=current.id, code=code, error=message if known else repr(error))
            self.console.say(f"Failed: {message}")
            current.log(message, "error")
            self._report_failure(current, code, message, retryable, insist=True)
        else:
            seconds = round(time.monotonic() - began)
            event("task finished", task=current.id, seconds=seconds)
            self.console.say(f"Done in {seconds // 60} min {seconds % 60} s")
        finally:
            self.current = None

    def _render(self, raw: dict, current: CurrentTask) -> None:
        try:
            task = Task.model_validate(raw)
        except ValidationError as error:
            fields = ", ".join(sorted({".".join(map(str, item["loc"])) for item in error.errors()}))
            raise InvalidRequest(f"This runner does not understand part of the job ({fields}). Update the runner") \
                from None
        model, version = self._find(task)
        size, duration, scale = self._check(task, model, version)
        shown = "{}x{}".format(*size) if size else f"enlarged {scale}"
        suffix = "mp4" if task.output.type == "video" else "png"
        event("task started", task=task.id, attempt=task.attempt, version=version.key, size=shown,
              inputs=len(task.inputs), loras=len(task.options.loras))
        self.console.restart()
        self.console.say(f"Job {task.id[:8]}: {version.name}, {shown}, {len(task.inputs)} input files")

        def report(progress: Progress, cached: bool | None = None) -> None:
            self.console.progress(progress)
            current.progress(progress, cached)

        def stopped() -> bool:
            return current.cancel.is_set()

        wanted = [(item.key, item.strength) for item in task.options.loras]
        with keep_awake(), self.cache.task() as fetch, work_folder() as work, self.store.in_use(version) as files, \
                self.loras.in_use(version, wanted) as loras:
            for lora in loras:
                self.console.say(f"With LoRA {lora.name}, strength {lora.strength:g}")
                current.log(f"With LoRA {lora.name}, strength {lora.strength:g}")
            references, frames = [], {}
            for item in task.inputs:
                def download(to, item=item):
                    self._insist(lambda: self.client.download(task, item, to, stopped), current)

                path, cached = fetch(item.sha256, download)
                if item.role == "reference":
                    references.append(path)
                else:
                    frames[item.role] = path
                report(Progress("inputs", item.index + 1, len(task.inputs)), cached)
                current.log(f"Reference {item.index + 1}: {'already here' if cached else 'downloaded'}")
            width, height = size or model.upscaled_size(references[0], scale)
            seed = task.options.seed if task.options.seed is not None else secrets.randbelow(2**32)
            request = GenerateRequest(
                prompt=task.prompt, width=width, height=height, seed=seed, output=work / f"result.{suffix}",
                references=tuple(references), **frames, duration=duration,
                stall_seconds=self.settings.stall_minutes * 60, loras=loras, scale=scale,
            )
            result = model.generate(version, files, request, report, current.cancel)
            stages = ", ".join(f"{stage} {seconds:.0f} s" for stage, seconds in result.stage_seconds.items())
            current.log(f"Rendered {result.width}x{result.height} with seed {result.seed} ({stages})")

            report(Progress("upload"))
            mime_type = f"{task.output.type}/{suffix}"
            self._insist(lambda: self.client.upload(task, result.path, mime_type, stopped), current)
            self._insist(lambda: current.flush(self.client), current)
            done = CompleteRequest(attempt=task.attempt, seed=result.seed, width=result.width, height=result.height,
                                   stage_seconds=result.stage_seconds)
            self._insist(lambda: self.client.complete(task.id, done), current)

    def _find(self, task: Task) -> tuple[Model, Version]:
        model = MODELS.get(task.model)
        version = model.versions.get(task.version) if model else None
        if not version:
            raise ModelNotReady(f"{task.model}@{task.version} is not on this runner")
        return model, version

    def _check(
        self, task: Task, model: Model, version: Version,
    ) -> tuple[tuple[int, int] | None, int | None, str | None]:
        """The server may only ask for what this version offers. Returns the size, length and scale to render.

        There is no size yet for a model that enlarges: it follows from a file that is still to be downloaded.
        """
        offer = model.manifest(version, small_images=self.settings.small_images)
        if task.output.type not in offer.outputs:
            raise InvalidRequest(f"{version.name} cannot make a {task.output.type}")
        if len(task.inputs) > offer.input_limits.max_files:
            raise InvalidRequest(f"{version.name} accepts at most {offer.input_limits.max_files} reference files")
        for item in task.inputs:
            limit = getattr(offer.input_limits, item.type)
            if limit is None or item.role not in limit.roles:
                raise InvalidRequest(f"{version.name} cannot use a {item.type} as {item.role.replace('_', ' ')}")
        frames = [item.role for item in task.inputs if item.role != "reference"]
        if len(set(frames)) != len(frames):
            raise InvalidRequest("A video has one start frame and one end frame at most")
        wanted = [item.key for item in task.options.loras]
        if wanted and version.lora_base is None:
            raise InvalidRequest(f"{version.name} takes no LoRAs")
        if len(wanted) > MAX_LORAS or len(set(wanted)) != len(wanted):
            raise InvalidRequest(f"A job can use up to {MAX_LORAS} different LoRAs")
        if offer.task == "upscale":
            if len(task.inputs) != 1:
                raise InvalidRequest(f"{version.name} enlarges one file at a time, not {len(task.inputs)}")
            video = task.output.type == "video"
            choices = offer.options.resolutions if video else offer.options.qualities
            choice = (task.options.resolution if video else task.options.quality) or choices[0]
            if choice not in choices:
                raise InvalidRequest(f"{version.name} does not offer '{choice}'. Use {' or '.join(choices)}")
            return None, None, choice
        if not task.prompt.strip():
            raise InvalidRequest("The prompt is empty")
        ratio = task.options.aspect_ratio or offer.options.aspect_ratios[0]
        if task.output.type == "video":
            resolution = task.options.resolution or offer.options.resolutions[0]
            duration = task.options.duration or offer.options.durations[0]
            if resolution not in offer.options.resolutions:
                raise InvalidRequest(f"{version.name} does not offer resolution '{resolution}'")
            if duration not in offer.options.durations:
                raise InvalidRequest(f"{version.name} does not offer {duration} seconds")
            return model.output_size(ratio, resolution), duration, None
        quality = task.options.quality or offer.options.qualities[0]
        if quality not in offer.options.qualities:
            raise InvalidRequest(f"{version.name} does not offer quality '{quality}' here")
        return model.output_size(ratio, quality), None, None

    def _report_failure(self, current: CurrentTask, code: str, message: str, retryable: bool, *, insist: bool) -> None:
        request = FailRequest(attempt=current.held.attempt, code=code, message=message[:2000], retryable=retryable)
        try:
            if insist:
                self._insist(lambda: current.flush(self.client), current)
                self._insist(lambda: self.client.fail(current.id, request), current)
            else:
                self.client.fail(current.id, request, timeout=5)
        except (RunnerError, Cancelled) as error:
            if isinstance(error, Refused):
                raise
            # The server gives the task to another runner when this one stops listing it.
            event("could not report a failure", 30, task=current.id, error=str(error))

    def _insist(self, call: Callable[[], None], current: CurrentTask) -> None:
        """Repeat a call until the server can be reached again, so finished work survives a lost connection."""
        attempt = answered = 0
        while True:
            if current.cancel.is_set():
                raise Cancelled
            try:
                return call()
            except Offline as error:
                if current.cancel.is_set():
                    raise Cancelled from None
                answered = answered + 1 if error.answered else 0
                if answered >= SERVER_ERRORS:
                    raise
                attempt += 1
                self._wait_to_retry(error, attempt, current.cancel)

"""Commands."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import getpass
import os
import re
import secrets
import shutil
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from . import __version__, aria, credentials, service
from .cache import InputCache
from .client import Client, server_address
from .config import SOURCES, Settings, data_dir, load_settings
from .console import Console
from .deploy import Deployer, set_active
from .errors import Cancelled, InvalidRequest, RunnerError
from .hardware import detect
from .logs import event, setup_logging
from .models import all_versions, find_version
from .models.base import GenerateRequest
from .store import Store
from .worker import Worker

DEFAULT_MODEL = "minimax-h3-image@int8"


def catch_stop(cancel: threading.Event) -> None:
    """The first Ctrl-C stops cleanly. A second one interrupts whatever is still going on."""

    def stop(signum, frame):
        if cancel.is_set():
            raise KeyboardInterrupt
        cancel.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)


def cmd_models_list(args, settings, store, cancel) -> None:
    state = store.read()
    rows = []
    for _, version in all_versions():
        deployment = state.get(version.key)
        if deployment is None:
            status = "available"
        else:
            status = "active" if deployment.active else "deployed"
            if deployment.active and (problem := deployment.revisions[deployment.current].problem()):
                status = f"broken: {problem}"
        mark = " (experimental)" if version.experimental else ""
        rows.append((version.key, f"{version.total_bytes / 1e9:.1f} GB", status, version.name + mark))
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    for row in rows:
        print("  ".join([*(cell.ljust(width) for cell, width in zip(row, widths, strict=False)), row[3]]))


def _deployer(store: Store, cancel: threading.Event) -> Deployer:
    console = Console()
    return Deployer(store, cancel=cancel, say=console.say, transfer=console.transfer)


def cmd_models_deploy(args, settings, store, cancel) -> None:
    model, version = find_version(args.version)
    deployer = _deployer(store, cancel)
    if args.downloader == "aria2c":
        deployer.aria2c = aria.find()
        if not deployer.aria2c:
            raise RunnerError("aria2c is not installed. Install aria2, for example with brew or apt")
    deployer.deploy(model, version, args.source or settings.download_source)
    print(f"{version.key} is active")


def cmd_models_import(args, settings, store, cancel) -> None:
    model, version = find_version(args.version)
    _deployer(store, cancel).import_from(model, version, args.folder, move=args.move)
    print(f"{version.key} is active, using the files " + ("moved from " if args.move else "in ") + str(args.folder))


def cmd_models_activate(args, settings, store, cancel) -> None:
    _, version = find_version(args.version)
    set_active(store, version, True, args.revision)
    print(f"{version.key} is active")


def cmd_models_deactivate(args, settings, store, cancel) -> None:
    _, version = find_version(args.version)
    set_active(store, version, False)
    print(f"{version.key} is no longer offered. Its files are kept")


def cmd_models_remove(args, settings, store, cancel) -> None:
    _, version = find_version(args.version)
    if not args.yes:
        if not sys.stdin.isatty():
            raise RunnerError("Add --yes to remove without being asked")
        answer = input(f"Delete the downloaded files of {version.key}? Imported files are kept. [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Nothing was removed")
            return
    freed = _deployer(store, cancel).remove(version, args.revision)
    print(f"Removed {args.revision or version.key}. Freed {freed / 1e9:.1f} GB")


def _cache(settings: Settings) -> InputCache:
    return InputCache(data_dir() / "inputs", int(settings.cache_gb * 1e9))


def cmd_register(args, settings, store, cancel) -> None:
    def ask(value: str | None, question: str, read=input) -> str:
        if value:
            return value.strip()
        if not sys.stdin.isatty():
            raise RunnerError(f"{question} is missing. Set it in the environment or run this in a terminal")
        return read(f"{question}: ").strip()

    print("In Remix Studio, open Connected apps > Runners and add a runner. Then copy its details here.")
    server = server_address(ask(args.server, "Server address"))
    client_id = ask(args.client_id, "Client ID")
    secret = ask(os.environ.get(credentials.CLIENT_SECRET), "Client secret (not shown)", getpass.getpass)
    client = Client(server, client_id, secret)
    try:
        client.sign_in()
    finally:
        client.close()
    credential = credentials.Credential(server, client_id, secret)
    if credentials.has_keychain():
        credentials.save(credential)
        print("Signed in. The secret is saved in the Keychain")
    else:
        print(f"Signed in. This system has no Keychain, so set {credentials.SERVER}, {credentials.CLIENT_ID} and "
              f"{credentials.CLIENT_SECRET} before each start")
    event("registered", server=server)
    print("Go online with: remix-runner start")


@contextlib.contextmanager
def _only_one():
    data_dir().mkdir(parents=True, exist_ok=True)
    with (data_dir() / "start.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RunnerError("The runner is online, perhaps as a service. Stop it first") from None
        yield


def cmd_start(args, settings, store, cancel) -> None:
    with _only_one():
        credential = credentials.load()
        cache = _cache(settings)
        cache.prepare(credential.owner)
        console = Console()
        client = Client(credential.server, credential.client_id, credential.client_secret)
        worker = Worker(client, cache, store, settings, credentials.installation_id(), console)

        def interrupted(signum, frame):
            if worker.stopping.is_set():
                worker.stop_now()
            else:
                worker.stop()
                if worker.current:
                    console.say("Finishing the current job first. Press Ctrl-C again to return it to the queue")

        signal.signal(signal.SIGINT, interrupted)
        signal.signal(signal.SIGTERM, lambda signum, frame: worker.stop_now())
        try:
            worker.run()
        finally:
            client.close()


def cmd_cache_clear(args, settings, store, cancel) -> None:
    with _only_one():
        print(f"Freed {_cache(settings).clear() / 1e6:.0f} MB")


def cmd_service_install(args, settings, store, cancel) -> None:
    for name in (credentials.SERVER, credentials.CLIENT_ID, credentials.CLIENT_SECRET):
        os.environ.pop(name, None)  # The service will not have them.
    credentials.load()
    path = service.install()
    print(f"The runner is online, and starts by itself when you log in ({path})")


def cmd_service_uninstall(args, settings, store, cancel) -> None:
    print("The runner no longer starts by itself" if service.uninstall() else "The service was not installed")


def cmd_doctor(args, settings, store, cancel) -> int:
    hardware = detect()
    problems = []
    print(f"Runner    {__version__}, Python {sys.version.split()[0]}")
    print(f"Machine   {hardware.device}, {hardware.memory_gb} GB, {hardware.platform}")
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    print(f"Disk      {shutil.disk_usage(settings.models_dir).free / 1e9:.1f} GB free")
    print(f"Models    {settings.models_dir}")
    state, active = store.read(), 0
    for model, version in all_versions():
        deployment = state.get(version.key)
        if deployment is None or not deployment.active:
            continue
        found = model.check_machine(version, hardware)
        if problem := deployment.revisions[deployment.current].problem():
            found.append(problem)
        active += 1
        print(f"  {version.key}: {'; '.join(found) or 'ready'}")
        problems += found
    if not active:
        problems.append("no model version is active")
        print("  No model version is active. Run: remix-runner models deploy " + DEFAULT_MODEL)
    try:
        credential = credentials.load()
        print(f"Server    {credential.server}")
        client = Client(credential.server, credential.client_id, credential.client_secret)
        try:
            client.sign_in()
            print("  Signed in")
        finally:
            client.close()
    except RunnerError as error:
        problems.append(str(error))
        print(f"  {error}")
    return 1 if problems else 0


def cmd_run_local(args, settings, store, cancel) -> None:
    model, version = find_version(args.model)
    prompt = args.prompt
    if args.prompt_file:
        try:
            prompt = args.prompt_file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as error:
            raise InvalidRequest(f"Cannot read {args.prompt_file}: {error}") from error
    width, height = model.output_size(args.aspect_ratio, args.quality)
    seed = args.seed if args.seed is not None else secrets.randbelow(2**32)
    output = args.output or Path("outputs") / f"{datetime.now():%Y%m%d-%H%M%S}-s{seed}.png"
    if output.exists():
        raise InvalidRequest(f"{output} already exists")
    output.parent.mkdir(parents=True, exist_ok=True)

    console = Console()
    console.say(f"{version.name}, {width}x{height}, seed {seed}, {len(args.image)} reference images")
    fields = dict(version=version.key, width=width, height=height, references=len(args.image))
    event("local run started", **fields)
    began = time.monotonic()
    with store.in_use(version) as files:
        request = GenerateRequest(
            prompt=prompt, width=width, height=height, seed=seed, output=output,
            references=tuple(args.image), stall_seconds=settings.stall_minutes * 60,
        )
        result = model.generate(version, files, request, console.progress, cancel)
    total = time.monotonic() - began
    event("local run finished", **fields, seconds=round(total, 1), stage_seconds=result.stage_seconds)
    stages = ", ".join(f"{stage} {seconds:.0f} s" for stage, seconds in result.stage_seconds.items())
    console.say(f"Done in {int(total // 60)} min {total % 60:.0f} s ({stages})")
    print(result.path)


def _seed(text: str) -> int:
    if not re.fullmatch(r"\d+", text) or int(text) >= 2**32:
        raise argparse.ArgumentTypeError("must be a whole number from 0 to 4294967295")
    return int(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="remix-runner", description="Run open image models locally")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="command")

    models = commands.add_parser("models", help="deploy and manage model versions")
    actions = models.add_subparsers(required=True, metavar="action")
    actions.add_parser("list", help="show available, deployed and active versions").set_defaults(run=cmd_models_list)

    def action(name, run, help):
        command = actions.add_parser(name, help=help)
        command.add_argument("version", help=f"for example {DEFAULT_MODEL}")
        command.set_defaults(run=run)
        return command

    deploy = action("deploy", cmd_models_deploy, "download, verify and activate")
    deploy.add_argument("--source", choices=SOURCES, help="where to download from first")
    deploy.add_argument("--downloader", choices=("builtin", "aria2c"), default="builtin",
                        help="aria2c uses 16 connections per file and must be installed (default: builtin)")
    importing = action("import", cmd_models_import, "use files already on disk, without copying them")
    importing.add_argument("--from", dest="folder", type=Path, required=True, metavar="FOLDER")
    importing.add_argument("--move", action="store_true", help="move the files into the runner's own space")
    action("activate", cmd_models_activate, "offer it again").add_argument("--revision", help="go back to this one")
    action("deactivate", cmd_models_deactivate, "stop offering it but keep the files")
    remove = action("remove", cmd_models_remove, "delete its downloaded files")
    remove.add_argument("--revision", help="remove only this older revision")
    remove.add_argument("--yes", action="store_true", help="do not ask")

    commands.add_parser("doctor", help="check hardware, disk, model files and connection").set_defaults(run=cmd_doctor)

    register = commands.add_parser("register", help="connect this runner to Remix Studio")
    register.add_argument("--server", default=os.environ.get(credentials.SERVER), help="for example https://studio.example.com")
    register.add_argument("--client-id", default=os.environ.get(credentials.CLIENT_ID))
    register.set_defaults(run=cmd_register)
    commands.add_parser("start", help="go online and work until stopped").set_defaults(run=cmd_start)
    cache = commands.add_parser("cache", help="reference files kept for the next job")
    cache.add_subparsers(required=True, metavar="action").add_parser(
        "clear", help="delete them").set_defaults(run=cmd_cache_clear)
    at_login = commands.add_parser("service", help="start at login (Mac)")
    services = at_login.add_subparsers(required=True, metavar="action")
    services.add_parser("install", help="start now and at every login").set_defaults(run=cmd_service_install)
    services.add_parser("uninstall", help="stop and do not start again").set_defaults(run=cmd_service_uninstall)

    local = commands.add_parser("run-local", help="generate an image without the server")
    local.add_argument("--model", default=DEFAULT_MODEL, help=f"default {DEFAULT_MODEL}")
    text = local.add_mutually_exclusive_group(required=True)
    text.add_argument("--prompt")
    text.add_argument("--prompt-file", type=Path)
    local.add_argument("--image", type=Path, action="append", default=[],
                       help="a reference image; repeat for <Picture 2>, <Picture 3>, ...")
    local.add_argument("--aspect-ratio", default="1:1", help="default 1:1")
    local.add_argument("--quality", default="2K", help="2K (default), 4K, or 0.5K for a quick test")
    local.add_argument("--seed", type=_seed, help="default: random")
    local.add_argument("--output", type=Path, help="default: a new file in outputs/")
    local.set_defaults(run=cmd_run_local)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cancel = threading.Event()
    catch_stop(cancel)
    try:
        setup_logging()
        settings = load_settings()
        return args.run(args, settings, Store(settings.models_dir), cancel) or 0
    except RunnerError as error:
        event("command failed", 40, code=error.code, error=str(error))
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (Cancelled, KeyboardInterrupt):
        event("command stopped by the user")
        print("Stopped", file=sys.stderr)
        return 130

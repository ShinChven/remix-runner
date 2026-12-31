"""The commands `loras` and `civitai`."""

from __future__ import annotations

import argparse
import contextlib
import getpass
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from . import aria, credentials, lora_files
from .civitai import LOGIN, Civitai, CivitaiError, File, Link, ModelVersion, NotFound, parse
from .console import Console
from .deploy import Deployer
from .errors import RunnerError
from .lora_files import BASES
from .loras import Lora, Loras, check
from .models import all_versions
from .protocol import LoraOffer

# Checked before anything is downloaded, with the same limits that Remix Studio is told.
NAME_LIMIT, STRENGTH_LIMIT = 200, 4


@contextlib.contextmanager
def _civitai(cancel, say) -> Iterator[Civitai]:
    token = credentials.civitai_token()
    if token:
        credentials.check_civitai_token(token)
    client = Civitai(token, cancel, say)
    try:
        yield client
    finally:
        client.close()


def _can_ask() -> bool:
    return sys.stdin.isatty()


def _choose[T](question: str, options: Sequence[T], label: Callable[[T], str], otherwise: str,
               default: int | None = None) -> T:
    """Let the user pick one of several. `otherwise` says what to do when nobody can answer."""
    if not _can_ask():
        raise RunnerError(f"{question} {otherwise}")
    print(question)
    for number, option in enumerate(options, 1):
        print(f"  {number}. {label(option)}")
    hint = f" [{default + 1}]" if default is not None else ""
    while True:
        answer = input(f"Number{hint}: ").strip()
        if not answer and default is not None:
            return options[default]
        if answer.isascii() and answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print(f"Type a number from 1 to {len(options)}")


def _agree(question: str, yes: bool) -> bool:
    if yes:
        return True
    if not _can_ask():
        raise RunnerError("Add --yes to go on without being asked")
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def _choose_bases(given: list[str] | None, suggested: list[str]) -> list[str]:
    """The main models a LoRA is for: what the user named, or else what they choose now."""
    if given:
        return list(dict.fromkeys(given))
    ids = list(BASES)
    likely = suggested[0] if suggested else None
    return [_choose(
        "Which main model is this LoRA for?", ids,
        lambda id: f"{BASES[id].name} ({id})" + (" - likely" if id == likely else ""),
        "Say it with --for, for example --for " + (likely or ids[0]),
        default=ids.index(likely) if likely else None,
    )]


# Civitai


def cmd_civitai_login(args, settings, store, cancel) -> None:
    if not _can_ask():
        raise RunnerError(f"Run this in a terminal, or set {credentials.CIVITAI_TOKEN}")
    print("Make a token on civitai.com, in your account settings under API keys")
    token = getpass.getpass("Civitai token (not shown): ").strip()
    credentials.check_civitai_token(token)
    client = Civitai(token, cancel, Console().say)
    try:
        user = client.user()
    finally:
        client.close()
    credentials.save_civitai_token(token)
    print(f"Civitai accepts the token of {user}. It is saved in "
          f"{'the Keychain' if credentials.has_keychain() else 'a file only you can read'}")


def cmd_civitai_logout(args, settings, store, cancel) -> None:
    print("The Civitai token is deleted from this machine" if credentials.forget_civitai_token() else
          "There was no saved Civitai token")


def cmd_loras_search(args, settings, store, cancel) -> None:
    labels = list(dict.fromkeys(BASES[id].civitai for id in args.bases or BASES))
    with _civitai(cancel, Console().say) as civitai:
        found = civitai.search(args.words, labels)
    if not found:
        print("Civitai has no such LoRA for " + ", ".join(labels))
        return
    for version in found:
        size = max(file.bytes for file in version.files) / 1e6
        print(f"{version.title}\n  {version.base_model}, {size:.0f} MB, {version.page}")


# Adding


def cmd_loras_add(args, settings, store, cancel) -> None:
    console, loras = Console(), Loras(store)
    if args.name is not None and not 0 < len(args.name.strip()) <= NAME_LIMIT:
        raise RunnerError(f"A name has 1 to {NAME_LIMIT} characters")
    with _civitai(cancel, console.say) as civitai:
        path = Path(args.lora).expanduser()
        add = _add_file if path.exists() else _add_from_civitai
        lora = add(args, path if path.exists() else parse(args.lora), loras, civitai, store, cancel, console)
    if lora is None:
        print("Nothing was added")
        return
    print(f"Added {lora.name} as {lora.slug}, for {', '.join(lora.bases)}")
    if lora.trigger:
        print(f"Words for the prompt: {lora.trigger}")
    _say_where_it_works(lora, store)


def _add_file(args, path: Path, loras: Loras, civitai: Civitai, store, cancel, console: Console) -> Lora:
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        raise RunnerError("Only .safetensors files can be added")
    lora_files.read(path)  # Before a question, or copying it.
    copy, sha256 = loras.copy_in(path, cancel)
    try:
        known = None
        if not args.no_lookup:
            try:
                known = civitai.by_sha256(sha256)
            except CivitaiError as error:
                console.say(f"Could not look the file up on Civitai: {error}")
        if known:
            print(f"Civitai knows this file: {known.title}, for {known.base_model}")
        bases = _choose_bases(args.bases, known.suggested if known else [])
        return _keep(args, copy, sha256, bases, loras, known, path.stem)
    finally:
        copy.unlink(missing_ok=True)


def _add_from_civitai(args, link: Link, loras: Loras, civitai: Civitai, store, cancel, console: Console) -> Lora | None:
    version = _find_version(link, args.bases, civitai)
    if version.type != "LORA":
        raise RunnerError(f"{version.title} is a {version.type or 'model of an unknown type'}. Only LoRAs can be added")
    if version.closed:
        console.say(version.closed)
    if not version.suggested and not args.bases:
        raise RunnerError(f"{version.title} is for {version.base_model}, which no model here uses. "
                          "If you know that it fits one, say so with --for")
    bases = _choose_bases(args.bases, version.suggested)
    if version.base_model not in {BASES[id].civitai for id in bases}:
        console.say(f"Note: Civitai says that this LoRA is for {version.base_model}")
    file = _find_file(version, link.file)
    if (old := loras.by_sha256(file.sha256 or "")) and not loras.problem(old):
        copy, _ = loras.copy_in(loras.path(old), cancel)  # Nothing to download. Only what it is for can change.
        try:
            return _keep(args, copy, old.sha256, bases, loras, version, old.name)
        finally:
            copy.unlink(missing_ok=True)
    if not civitai.token:
        raise RunnerError(f"Civitai needs your token for downloads. {LOGIN}")
    loras.check_disk(file.bytes)
    print(f"{version.title}\n  for {version.base_model}, {file.name}, {file.bytes / 1e6:.0f} MB\n  {version.page}")
    if not _agree("Download it?", args.yes):
        return None
    deployer = Deployer(store, cancel=cancel, say=console.say, transfer=console.transfer)
    if args.downloader == "aria2c":
        deployer.aria2c = aria.find()
        if not deployer.aria2c:
            raise RunnerError("aria2c is not installed. Install aria2, for example with brew or apt")
    done = civitai.download(version, file, loras, deployer)
    try:
        return _keep(args, done, file.sha256, bases, loras, version, version.title)
    finally:
        done.unlink(missing_ok=True)


def _keep(args, file: Path, sha256: str, bases: list[str], loras: Loras, known: ModelVersion | None,
          name: str) -> Lora:
    trigger = args.trigger if args.trigger is not None else known.trigger if known else None
    return loras.add(
        file, sha256, (args.name or (known.title if known else name)).strip()[:NAME_LIMIT], bases,
        allow_partial=args.allow_partial, strength=args.strength, trigger=(trigger or "").strip()[:1000] or None,
        source=known.page if known else None, air=known.air if known else None,
    )


def _find_version(link: Link, bases: list[str] | None, civitai: Civitai) -> ModelVersion:
    if link.number is not None:
        link = _what_number(link.number, civitai)
    if link.version is not None:
        version = civitai.version(link.version)
        if link.model not in (None, version.model):
            raise RunnerError(f"Version {link.version} belongs to another model on Civitai than the link says")
        return version
    versions = civitai.versions(link.model)
    if not versions:
        raise RunnerError("This model has no published version on Civitai")
    if bases:
        labels = {BASES[id].civitai for id in bases}
        versions = [version for version in versions if version.base_model in labels] or versions
        if len(versions) == 1:
            return versions[0]
    elif len(versions) == 1:
        return versions[0]
    return _choose(f"{versions[0].model_name} has several versions. Which one?", versions,
                   lambda version: f"{version.name}, for {version.base_model} (version {version.id})",
                   "Give the link of one version, which has modelVersionId in it")


def _what_number(number: int, civitai: Civitai) -> Link:
    """A plain number is a version, unless there is also a model with it, or only that."""
    found: list[tuple[str, Link]] = []
    with contextlib.suppress(NotFound):
        found.append((f"Version: {civitai.version(number).title}", Link(version=number)))
    with contextlib.suppress(NotFound):
        if versions := civitai.versions(number):
            found.append((f"Model: {versions[0].model_name}", Link(model=number)))
    if not found:
        raise NotFound(f"Civitai has no version or model {number}")
    if len(found) == 1:
        return found[0][1]
    return _choose(f"{number} is both a version and a model on Civitai. Which one?", found, lambda item: item[0],
                   "Give the link of the page instead")[1]


def _find_file(version: ModelVersion, wanted: int | None) -> File:
    if not version.files:
        raise RunnerError(f"{version.title} has no .safetensors file. Only those can be added")
    if wanted is not None:
        for file in version.files:
            if file.id == wanted:
                return file
        raise RunnerError(f"{version.title} has no .safetensors file with the number {wanted}")
    if len(version.files) == 1:
        return version.files[0]
    return _choose(f"{version.title} has several files. Which one?", version.files,
                   lambda file: f"{file.name}, {file.bytes / 1e6:.0f} MB (file {file.id})",
                   f"Name one with its number, for example {version.air or 'the AIR'}+{version.files[0].id}")


def _say_where_it_works(lora: Lora, store) -> None:
    active = [version for _, version in all_versions()
              if (found := store.read().get(version.key)) and found.active and lora.fits(version)]
    for version in active:
        left_out = ". Its time layers are for another form of the model and are left out" \
            if lora.is_partial(version) and not lora.partial else ""
        print(f"  Works with {version.key}{left_out}")
    if lora.partial:
        print("  Some of its layers fit no model here and are left out")
    if not active:
        fitting = [version.key for _, version in all_versions() if lora.fits(version)]
        print("  No active model can use it yet. These could: " + ", ".join(fitting))


# Keeping


def cmd_loras_list(args, settings, store, cancel) -> None:
    loras = Loras(store)
    found = loras.all()
    if not found:
        print("There are no LoRAs yet. Add one with: remix-runner loras add <Civitai link or file>")
        return
    width = max(len(lora.slug) for lora in found)
    for lora in found:
        state = loras.problem(lora) or ", ".join(lora.bases)
        print(f"{lora.slug.ljust(width)}  {lora.bytes / 1e6:6.0f} MB  strength {lora.strength:g}  {state}")
        if lora.trigger:
            print(f"{' ' * width}  words for the prompt: {lora.trigger}")


def cmd_loras_remove(args, settings, store, cancel) -> None:
    loras = Loras(store)
    lora = loras.find(args.lora)
    if not _agree(f"Delete {lora.name} from this machine?", args.yes):
        print("Nothing was removed")
        return
    print(f"Removed {lora.slug}. Freed {loras.remove(lora) / 1e6:.0f} MB")


def cmd_loras_check(args, settings, store, cancel) -> None:
    """Without adding it, for a file on disk."""
    for id in args.bases or BASES:
        try:
            found = check(args.file, [id], allow_partial=True)
            print(f"{id}: " + ("some layers fit" if found["partial"] else "fits"))
        except lora_files.LoraError as error:
            print(f"{id}: {error}")


def strength(text: str) -> float:
    try:
        value = float(text)
        LoraOffer(key="0" * 64, name="check", strength=value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number from -{STRENGTH_LIMIT} to {STRENGTH_LIMIT}") from None
    return value


def add_commands(commands) -> None:
    loras = commands.add_parser("loras", help="add and manage your own LoRAs")
    actions = loras.add_subparsers(required=True, metavar="action")

    def for_model(command, help: str) -> None:
        command.add_argument("--for", dest="bases", action="append", choices=list(BASES), metavar="MODEL",
                             help=f"{help}: {', '.join(BASES)}; repeat for several")

    add = actions.add_parser("add", help="add a LoRA from Civitai, or a file you have")
    add.add_argument("lora", help="a Civitai link, AIR or version number, or a .safetensors file")
    for_model(add, "the main model it is for, instead of being asked")
    add.add_argument("--name", help="what to call it (default: its name on Civitai, or the file's)")
    add.add_argument("--trigger", help="the words its author says to use in the prompt")
    add.add_argument("--strength", type=strength, help="what to start with (default: 1)")
    add.add_argument("--allow-partial", action="store_true", help="add it although some of its layers do not fit")
    add.add_argument("--no-lookup", action="store_true", help="do not ask Civitai about the SHA-256 of a file you have")
    add.add_argument("--downloader", choices=("builtin", "aria2c"), default="builtin",
                     help="aria2c uses 16 connections and must be installed (default: builtin)")
    add.add_argument("--yes", action="store_true", help="download without being asked")
    add.set_defaults(run=cmd_loras_add)
    search = actions.add_parser("search", help="find LoRAs on Civitai")
    search.add_argument("words")
    for_model(search, "only for this main model")
    search.set_defaults(run=cmd_loras_search)
    actions.add_parser("list", help="show your LoRAs").set_defaults(run=cmd_loras_list)
    checking = actions.add_parser("check", help="see which main models a file fits, without adding it")
    checking.add_argument("file", type=Path)
    for_model(checking, "only compare with this main model")
    checking.set_defaults(run=cmd_loras_check)
    remove = actions.add_parser("remove", help="delete a LoRA")
    remove.add_argument("lora", help="its name in the list")
    remove.add_argument("--yes", action="store_true", help="do not ask")
    remove.set_defaults(run=cmd_loras_remove)

    civitai = commands.add_parser("civitai", help="your Civitai token, which downloads need")
    tokens = civitai.add_subparsers(required=True, metavar="action")
    tokens.add_parser("login", help="save your token").set_defaults(run=cmd_civitai_login)
    tokens.add_parser("logout", help="delete it from this machine").set_defaults(run=cmd_civitai_logout)

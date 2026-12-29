"""Where things live, and the settings in config.toml."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .errors import RunnerError

SOURCES = ("modelscope", "huggingface")


def _folder(variable: str, default: str) -> Path:
    return Path(os.environ.get(variable) or default).expanduser().absolute()


def config_dir() -> Path:
    return _folder("REMIX_RUNNER_CONFIG", "~/.config/remix-runner")


def data_dir() -> Path:
    return _folder("REMIX_RUNNER_DATA", "~/.local/share/remix-runner")


@dataclass(frozen=True)
class Settings:
    models_dir: Path
    download_source: str = "modelscope"
    # A stage that reports nothing for this long is stopped.
    stall_minutes: float = 30
    # Reference files kept for the next job. 0 deletes them after each one.
    cache_gb: float = 2
    # Also offer 0.5K, for quick tests. The model is made for 2K and more.
    small_images: bool = False
    # Written by `remix-runner register`. The secret is never in this file.
    server: str | None = None
    client_id: str | None = None


def load_settings() -> Settings:
    path = config_dir() / "config.toml"
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raw = {}
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise RunnerError(f"{path} is not valid TOML: {error}") from error

    source = raw.get("download_source", "modelscope")
    if source not in SOURCES:
        raise RunnerError(f"{path}: download_source must be one of {', '.join(SOURCES)}")
    stall, cache_gb = raw.get("stall_minutes", 30), raw.get("cache_gb", 2)
    if isinstance(stall, bool) or not isinstance(stall, int | float) or stall <= 0:
        raise RunnerError(f"{path}: stall_minutes must be a number above 0")
    if isinstance(cache_gb, bool) or not isinstance(cache_gb, int | float) or cache_gb < 0:
        raise RunnerError(f"{path}: cache_gb must be 0 or more")
    small_images = raw.get("small_images", False)
    if not isinstance(small_images, bool):
        raise RunnerError(f"{path}: small_images must be true or false")
    server, client_id = raw.get("server"), raw.get("client_id")
    if not isinstance(server, str | None) or not isinstance(client_id, str | None):
        raise RunnerError(f"{path}: server and client_id must be in quotes")
    models_dir = raw.get("models_dir", str(data_dir() / "models"))
    if not isinstance(models_dir, str):
        raise RunnerError(f"{path}: models_dir must be a path in quotes")
    return Settings(Path(models_dir).expanduser().absolute(), source, stall, cache_gb, small_images, server, client_id)

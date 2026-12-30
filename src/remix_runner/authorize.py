"""Connect this runner: show a link, and wait until the user has authorized it in the browser."""

from __future__ import annotations

import platform
import re
import threading
import time
from collections.abc import Callable
from datetime import datetime

from .client import AuthorizationRequest, Client, LinkExpired, Offline
from .credentials import Credential, installation_id
from .errors import Cancelled
from .hardware import detect, on_colab


def machine_name() -> str:
    """What the runner is called in Remix Studio unless the user chooses a name."""
    if on_colab():
        return "Google Colab"
    return re.sub(r"[^\w .-]", "", platform.node()).removesuffix(".local").strip()[:100] or "Runner"


def authorize(server: str, name: str, cancel: threading.Event, say: Callable[[str], None]) -> Credential:
    """Waits as long as it takes, with a new link whenever the last one expires. Ends if the user declines."""
    client = Client(server)
    try:
        request = _show_link(client, name, say)
        while True:
            try:
                return _wait(client, request, cancel, say)
            except LinkExpired:
                say("That link has expired")
            while True:
                try:
                    request = _show_link(client, name, say)
                    break
                except Offline as error:
                    if cancel.wait(max(30, error.retry_after)):
                        raise Cancelled from None
    finally:
        client.close()


def _show_link(client: Client, name: str, say: Callable[[str], None]) -> AuthorizationRequest:
    request = client.start_authorization(name, installation_id(), detect())
    say(f"\nOpen this link in your browser and choose Authorize:\n\n  {request.link}\n")
    return request


def _wait(client: Client, request: AuthorizationRequest, cancel: threading.Event,
          say: Callable[[str], None]) -> Credential:
    deadline = time.monotonic() + request.seconds
    pause = request.interval
    while not cancel.wait(pause):
        pause = request.interval
        try:
            if collected := client.collect_credential(request):
                credential, ends_at = collected
                say("Authorized" + (f" until {datetime.fromtimestamp(ends_at):%Y-%m-%d}" if ends_at else ""))
                return credential
        except Offline as error:
            pause = max(pause, error.retry_after)
        if time.monotonic() >= deadline:
            raise LinkExpired("The link has expired")
    raise Cancelled

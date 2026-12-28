"""The work at Modal: where it may go, handing it over, and getting the reply."""

import tomllib
from collections.abc import Generator
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import Any

import aiohttp
import modal
from grpclib.exceptions import StreamTerminatedError
from modal import exception

from . import RECOGNIZER, Failure
from .config import Workspace

MONTHLY_CREDIT = 30  # dollars, on Modal's Starter plan
ASK_AGAIN = 5  # seconds after which to ask whether the work still runs


class Lost(Exception):
    """A call ended without a text, or cannot be asked for it."""


@contextmanager
def explained() -> Generator[None]:
    try:
        yield
    except (exception.AuthError, exception.PermissionDeniedError) as error:
        raise Failure(f"Modal refuses the login: {error}", 77) from error
    except (
        exception.ConnectionError,
        exception.ServiceError,
        exception.ResourceExhaustedError,
        StreamTerminatedError,
        aiohttp.ClientError,
        TimeoutError,
    ) as error:
        raise Failure(f"Modal is not available: {error!r}", 75) from error


class Remote:
    def __init__(self, workspaces: list[Workspace], allowed: list[str] | None):
        self.workspaces = {workspace.name: workspace for workspace in workspaces}
        self.allowed = allowed
        self.clients: dict[str, modal.Client] = {}
        self.workers: dict[str, Any] = {}

    def client(self, name: str) -> modal.Client:
        if name not in self.clients:
            profile = self.workspaces[name].profile
            login = tomllib.loads((Path.home() / ".modal.toml").read_text())[profile]
            self.clients[name] = modal.Client.from_credentials(
                login["token_id"], login["token_secret"]
            )
        return self.clients[name]

    @cached_property
    def chosen(self) -> str:
        """The first workspace where work costs nothing."""
        names = [
            n for n in self.workspaces if self.allowed is None or n in self.allowed
        ]
        if not names:
            raise Failure("no workspace is listed that this may use", 77)
        refusals = []
        for name in names:
            try:
                self.check_free(name)
                return name
            except Failure as refusal:
                refusals.append(refusal)
        later = any(refusal.code == 75 for refusal in refusals)
        raise Failure("; ".join(map(str, refusals)), 75 if later else 77)

    def check_free(self, name: str) -> None:
        with explained():
            workspace = modal.Workspace.from_context(client=self.client(name))
            workspace.hydrate()
            bill = workspace.billing.summary()
        if workspace.name != name:
            raise Failure(f"the login for {name} is for {workspace.name}", 77)
        if bill.billed_cost:
            raise Failure(f"{name} shows a charge of ${bill.billed_cost}", 77)
        if MONTHLY_CREDIT + bill.adjustments.get("Credits", 0) <= 0:
            raise Failure(f"{name} has no free credit left", 75)

    def submit(self, kind: str, data: bytes, lang: str | None) -> str:
        """Hand over one unit. The answer is how to ask for it, today or tomorrow."""
        name = self.chosen
        with explained():
            if kind not in self.workers:
                worker = "Speech" if kind == "recording" else "OCR"
                found = modal.Cls.from_name(
                    RECOGNIZER, worker, client=self.client(name)
                )
                self.workers[kind] = found()
            unit = {"data": data, "lang": lang}
            return f"{name} {self.workers[kind].recognize.spawn(unit).object_id}"

    def fetch(self, number: str) -> dict:
        """Get the reply. This sends nothing, so it may be from any workspace."""
        name, call_id = number.split()
        if name not in self.workspaces:
            raise Lost(f"{name} is not listed any more")
        try:
            with explained():
                call = modal.FunctionCall.from_id(call_id, client=self.client(name))
                while True:
                    try:
                        # Asked without a time, the library never says that a call is gone.
                        reply = call.get(timeout=ASK_AGAIN)
                        break
                    except TimeoutError as error:
                        if error.args:  # The library gives none. This is the worker's.
                            raise Lost(repr(error)) from error
        except (Failure, Lost):
            raise
        except (Exception, exception.InputCancellation) as error:
            raise Lost(f"{type(error).__name__}: {error}") from error
        if "error" in reply:
            raise Lost(reply["error"])
        return reply

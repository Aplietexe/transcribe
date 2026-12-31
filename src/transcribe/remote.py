"""The work at Modal: where it may go, handing it over, and getting the reply."""

import asyncio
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
    def __init__(self) -> None:
        self.clients: dict[str, modal.Client] = {}
        self.workers: dict[str, tuple[str, Any]] = {}
        self._chosen: str | Failure | None = None
        self._client_lock = asyncio.Lock()
        self._worker_lock = asyncio.Lock()

    @cached_property
    def profiles(self) -> dict[str, str]:
        """The listed workspaces, in order, with the profile that logs in to each."""
        listed = (Path.home() / ".config/transcribe/config.toml").read_text()
        workspaces = tomllib.loads(listed).get("workspace", [])
        return {workspace["name"]: workspace["profile"] for workspace in workspaces}

    async def client(self, name: str) -> modal.Client:
        if name not in self.clients:
            async with self._client_lock:
                if name not in self.clients:
                    logins = tomllib.loads((Path.home() / ".modal.toml").read_text())
                    login = logins[self.profiles[name]]
                    self.clients[name] = await modal.Client.from_credentials.aio(
                        login["token_id"], login["token_secret"]
                    )
        return self.clients[name]

    async def choose(self) -> str:
        """The first workspace where work costs nothing."""
        if self._chosen is None:
            refusals = []
            for name in self.profiles:
                try:
                    await self.check_free(name)
                    self._chosen = name
                    break
                except Failure as refusal:
                    refusals.append(refusal)
            else:
                later = any(refusal.code == 75 for refusal in refusals)
                why = "; ".join(map(str, refusals)) or "no workspace is listed"
                self._chosen = Failure(why, 75 if later else 77)
        if isinstance(self._chosen, Failure):
            raise self._chosen
        return self._chosen

    async def check_free(self, name: str) -> None:
        with explained():
            workspace = modal.Workspace.from_context(client=await self.client(name))
            await workspace.hydrate.aio()
            bill = await workspace.billing.summary.aio()
        if workspace.name != name:
            raise Failure(f"the login for {name} is for {workspace.name}", 77)
        if bill.billed_cost:
            raise Failure(f"{name} shows a charge of ${bill.billed_cost}", 77)
        if MONTHLY_CREDIT + bill.adjustments.get("Credits", 0) <= 0:
            raise Failure(f"{name} has no free credit left", 75)

    async def worker(self, kind: str) -> tuple[str, Any]:
        if kind not in self.workers:
            async with self._worker_lock:
                if kind not in self.workers:
                    name = await self.choose()
                    with explained():
                        cls_name = "Speech" if kind == "recording" else "OCR"
                        found = modal.Cls.from_name(
                            RECOGNIZER, cls_name, client=await self.client(name)
                        )
                        await found.hydrate.aio()
                        self.workers[kind] = (name, found().recognize)
        return self.workers[kind]

    async def submit(self, kind: str, data: bytes, lang: str | None) -> str:
        """Hand over one unit. The answer is how to ask for it, today or tomorrow."""
        name, recognize = await self.worker(kind)
        with explained():
            unit = {"data": data, "lang": lang}
            call = await recognize.spawn.aio(unit)
            return f"{name} {call.object_id}"

    async def fetch(self, number: str) -> dict:
        name, call_id = number.split()
        try:
            with explained():
                call = modal.FunctionCall.from_id(
                    call_id, client=await self.client(name)
                )
                while True:
                    try:
                        # Asked without a time, the library never says that a call is gone.
                        reply = await call.get.aio(timeout=ASK_AGAIN)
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

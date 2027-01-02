"""The work at Modal: where it may go, handing it over, and getting the reply."""

import asyncio
import tomllib
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple
from uuid import uuid4

import aiohttp
import modal
from grpclib import protocol
from grpclib.exceptions import StreamTerminatedError
from modal import exception

from . import RECOGNIZER, Failure

MONTHLY_CREDIT = 30  # dollars, on Modal's Starter plan
ASK_AGAIN = 5  # seconds after which to ask whether the work still runs


end = protocol.H2Protocol.connection_lost


def end_all(self: protocol.H2Protocol, exc: BaseException | None) -> None:
    """Grpclib ends the requests it has begun to send. Those behind them would wait forever."""
    end(self, exc)
    self.connection.write_ready.set()


protocol.H2Protocol.connection_lost = end_all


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


class Worker(NamedTuple):
    workspace: str
    reader: Any
    pages: modal.Dict  # Where a page waits for its reader.


class Remote:
    def __init__(self) -> None:
        self.clients: dict[str, modal.Client] = {}
        self._client_lock = asyncio.Lock()
        self._worker: asyncio.Task[Worker] | None = None
        self._started = False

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

    def worker(self, kind: str) -> asyncio.Task[Worker]:
        """Who reads the file. The look-up starts with the first question."""
        if self._worker is None:
            self._worker = asyncio.create_task(self.choose(kind))
            # Nobody needs the answer, good or bad, when every page is empty. The run can then
            # end before Modal's library begins to look, and Python would warn about that.
            self._worker.add_done_callback(
                lambda done: None if done.cancelled() else done.exception()
            )
            warnings.filterwarnings("ignore", "coroutine .* was never awaited")
        return self._worker

    async def choose(self, kind: str) -> Worker:
        """The worker in the first workspace where work costs nothing."""
        refusals = []
        for name in self.profiles:
            refusal, worker = await asyncio.gather(
                self.check_free(name), self.find(name, kind), return_exceptions=True
            )
            if isinstance(refusal, Failure):
                refusals.append(refusal)
            elif isinstance(refusal, BaseException):
                raise refusal
            elif isinstance(worker, BaseException):
                raise worker
            else:
                return worker
        later = any(refusal.code == 75 for refusal in refusals)
        why = "; ".join(map(str, refusals)) or "no workspace is listed"
        raise Failure(why, 75 if later else 77)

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

    async def find(self, name: str, kind: str) -> Worker:
        with explained():
            client = await self.client(name)
            reader = modal.Cls.from_name(
                RECOGNIZER, "Speech" if kind == "recording" else "OCR", client=client
            )
            await reader.hydrate.aio()
            # Modal makes it with the first page, so only where work is free.
            pages = modal.Dict.from_name(
                RECOGNIZER, create_if_missing=True, client=client
            )
            return Worker(name, reader(), pages)

    async def submit(self, kind: str, data: bytes, lang: str | None) -> str:
        """Hand over one unit. The answer is how to ask for it, today or tomorrow."""
        worker = await self.worker(kind)
        with explained():
            if kind == "recording":
                unit = {"data": data, "lang": lang}
                call = await worker.reader.recognize.spawn.aio(unit)
            else:
                # Modal keeps large arguments of calls in files, and a worker fetches those one
                # after the other. Far away that takes longer than reading a page.
                page = str(uuid4())
                put = worker.pages.put.aio(page, data)
                await asyncio.gather(self.start(worker), put)
                call = await worker.reader.recognize.spawn.aio(worker.pages, page)
            return f"{worker.workspace} {call.object_id}"

    async def start(self, worker: Worker) -> None:
        if not self._started:
            self._started = True
            await worker.reader.start.spawn.aio()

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

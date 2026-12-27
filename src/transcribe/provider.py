import asyncio
import tomllib
import traceback
from contextlib import AsyncExitStack
from decimal import Decimal
from pathlib import Path

import modal
from grpclib.exceptions import StreamTerminatedError

from .billing import (
    AccountWithLookup,
    NotSubmitted,
    TerminalFailure,
    balance,
    submit_timeout,
)
from .config import Workspace
from .model import APP, Failure, Request

QUEUE_FULL_MESSAGE = "Could not create function call - the input queue seems to be full"
_AUTH_ERRORS = (modal.exception.AuthError, modal.exception.PermissionDeniedError)


def _is_transient(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            OSError,
            StreamTerminatedError,
            modal.exception.ConnectionError,
            modal.exception.TimeoutError,
            modal.exception.ServiceError,
        ),
    )


def classify_submit(exc: BaseException) -> NotSubmitted | None:
    if QUEUE_FULL_MESSAGE in str(exc):
        return NotSubmitted("Modal input queue is full", 75)
    if isinstance(exc, modal.exception.ResourceExhaustedError):
        return NotSubmitted("Modal capacity or credit limit reached", 75)
    if isinstance(exc, _AUTH_ERRORS):
        return NotSubmitted("Modal rejected authorization", 77)
    if isinstance(exc, modal.exception.NotFoundError):
        return NotSubmitted("Modal worker deployment not found", 75)
    if isinstance(exc, modal.exception.InvalidError):
        return NotSubmitted(f"Modal rejected request ({type(exc).__name__})", 1)
    frames = traceback.extract_tb(exc.__traceback__)
    if any(frame.filename.endswith("blob_utils.py") for frame in frames):
        return NotSubmitted(f"Modal blob upload failed ({type(exc).__name__})", 75)
    return None


def classify_fetch(call_id: str, exc: BaseException) -> TerminalFailure | None:
    if isinstance(exc, modal.exception.InputCancellation):
        return TerminalFailure(f"call {call_id} was cancelled")
    frames = traceback.extract_tb(exc.__traceback__)
    remote_traceback = hasattr(exc, "__line_cache__") or any(
        frame.filename.startswith("<ta-") for frame in frames
    )
    # Modal 1.7.1 downloads blobs inside _process_result before checking worker status.
    if not remote_traceback and any(
        frame.filename.endswith("blob_utils.py") for frame in frames
    ):
        return None
    if isinstance(exc.__cause__, ModuleNotFoundError):
        if isinstance(exc, modal.exception.DeserializationError):
            return None
        # Only a failed worker's unreadable exception gets both SDK wrappers.
        if isinstance(exc, modal.exception.ExecutionError) and not isinstance(
            exc.__context__, modal.exception.DeserializationError
        ):
            return None
    terminal_types = (
        modal.exception.ExecutionError,
        modal.exception.FunctionTimeoutError,
        modal.exception.OutputExpiredError,
        modal.exception.RemoteError,
        modal.exception.InternalFailure,
        modal.exception.NotFoundError,
        modal.exception.DeserializationError,
    )
    if isinstance(exc, terminal_types):
        return TerminalFailure(f"call {call_id} ended with {type(exc).__name__}")
    raised_by_processor = (
        bool(frames)
        and frames[-1].name == "_process_result"
        and frames[-1].filename.endswith("function_utils.py")
    )
    if isinstance(exc, Exception) and (remote_traceback or raised_by_processor):
        return TerminalFailure(f"worker failed in {call_id} ({type(exc).__name__})")
    return None


CONNECT_TIMEOUT = 90
BILLING_TIMEOUT = 60


class ModalAccount(AccountWithLookup):
    def __init__(self, client: modal.Client, workspace: modal.Workspace, app_name: str):
        self.client = client
        self.workspace = workspace
        self.app_name = app_name
        self._workers: dict[str, asyncio.Task[modal.Cls]] = {}

    @classmethod
    async def connect(
        cls,
        route: Workspace,
        lifetime: AsyncExitStack,
        *,
        app_name: str = APP,
    ) -> "ModalAccount":
        try:
            with (Path.home() / ".modal.toml").open("rb") as f:
                auth = tomllib.load(f)[route.profile]
            token_id = auth["token_id"]
            token_secret = auth["token_secret"]
        except Exception as e:
            raise Failure(f"could not read profile {route.profile}", 77) from e
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT):
                client = await modal.Client.from_credentials.aio(token_id, token_secret)
                lifetime.push_async_callback(client.close.aio)
                workspace = modal.Workspace.from_context(client=client)
                await workspace.hydrate.aio()
        except Exception as e:
            if _is_transient(e):
                raise Failure(
                    f"Modal unreachable while verifying {route.profile}", 75
                ) from e
            raise Failure(f"could not verify profile {route.profile}", 77) from e
        if workspace.name != route.name:
            raise Failure("authenticated workspace differs from enrollment", 77)
        account = cls(client, workspace, app_name)
        lifetime.push_async_callback(account._close_lookups)
        return account

    async def remaining(self) -> Decimal:
        try:
            async with asyncio.timeout(BILLING_TIMEOUT):
                summary = await self.workspace.billing.summary.aio()
        except Exception as e:
            if _is_transient(e):
                raise Failure("Modal billing unreachable", 75) from e
            raise Failure("unable to verify billing", 77) from e
        return balance(summary.billed_cost, summary.adjustments)

    async def _close_lookups(self) -> None:
        for lookup in self._workers.values():
            lookup.cancel()
        await asyncio.gather(*self._workers.values(), return_exceptions=True)
        self._workers.clear()

    async def _lookup(self, name: str) -> modal.Cls:
        async with asyncio.timeout(CONNECT_TIMEOUT):
            worker = modal.Cls.from_name(
                self.app_name, name, environment_name="main", client=self.client
            )
            await worker.hydrate.aio()
            return worker

    async def submit(self, request: Request, data: bytes) -> str:
        name = "Speech" if request.kind == "speech" else "OCR"
        lookup = self._workers.get(name)
        if lookup is None or (lookup.done() and lookup.exception() is not None):
            lookup = self._workers[name] = asyncio.create_task(self._lookup(name))
        try:
            worker = await asyncio.shield(lookup)
        except _AUTH_ERRORS as e:
            raise NotSubmitted("Modal rejected authorization", 77) from e
        except Exception as e:
            raise NotSubmitted(
                f"{self.app_name}/{name} unavailable in {self.workspace.name}", 75
            ) from e
        if self.admit is not None:
            await self.admit(request)
        try:
            async with submit_timeout(data):
                call = await worker().recognize.spawn.aio(
                    {"data": data, "lang": request.lang}
                )
        except Exception as e:
            if (
                isinstance(e, modal.exception.NotFoundError)
                and self._workers.get(name) is lookup
            ):
                del self._workers[name]
            classified = classify_submit(e)
            if classified is not None:
                raise classified from e
            raise
        return call.object_id

    async def fetch(self, call_id: str) -> object:
        call = modal.FunctionCall.from_id(call_id, client=self.client)
        try:
            return await call.get.aio(timeout=4500)
        except (modal.exception.InputCancellation, Exception) as exc:
            classified = classify_fetch(call_id, exc)
            if classified is not None:
                raise classified from exc
            raise

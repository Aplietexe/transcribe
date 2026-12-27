import asyncio
import tomllib
import traceback
from contextlib import AsyncExitStack
from decimal import Decimal
from pathlib import Path

import modal

from .billing import NotSubmitted, TerminalFailure, balance
from .config import Workspace
from .model import APP, Failure, Request

QUEUE_FULL_MESSAGE = "Could not create function call - the input queue seems to be full"


def _is_transient(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            OSError,
            modal.exception.ConnectionError,
            modal.exception.TimeoutError,
            modal.exception.ServiceError,
        ),
    )


def unit(request: Request, data: bytes) -> dict[str, bytes | str]:
    return {"data": data, "lang": request.lang}


def classify_submit(exc: BaseException) -> NotSubmitted | None:
    if QUEUE_FULL_MESSAGE in str(exc):
        return NotSubmitted("Modal input queue is full", 75)
    if isinstance(exc, modal.exception.ResourceExhaustedError):
        return NotSubmitted("Modal capacity or credit limit reached", 75)
    if isinstance(
        exc, (modal.exception.AuthError, modal.exception.PermissionDeniedError)
    ):
        return NotSubmitted("Modal rejected authorization", 77)
    if isinstance(exc, modal.exception.RequestSizeError):
        return NotSubmitted("Modal rejected oversized input", 2)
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
    if isinstance(exc, modal.exception.ExecutionError):
        if isinstance(exc.__cause__, ModuleNotFoundError):
            return None
        return TerminalFailure(f"call {call_id} ended with ExecutionError")
    terminal_types: tuple[type[BaseException], ...] = (
        modal.exception.FunctionTimeoutError,
        modal.exception.OutputExpiredError,
        modal.exception.RemoteError,
        modal.exception.InternalFailure,
        modal.exception.NotFoundError,
        modal.exception.DeserializationError,
    )
    if hasattr(modal.exception, "FunctionCallError"):
        terminal_types = (*terminal_types, modal.exception.FunctionCallError)
    if isinstance(exc, terminal_types):
        return TerminalFailure(f"call {call_id} ended with {type(exc).__name__}")
    if isinstance(exc, Exception) and not _is_transient(exc):
        if hasattr(exc, "__line_cache__"):
            return TerminalFailure(f"worker failed in {call_id} ({type(exc).__name__})")
        frames = traceback.extract_tb(exc.__traceback__)
        if any(
            frame.filename.startswith("<ta-")
            or (
                frame.name == "_process_result"
                and frame.filename.endswith("function_utils.py")
            )
            for frame in frames
        ):
            return TerminalFailure(f"worker failed in {call_id} ({type(exc).__name__})")
    return None


CONNECT_TIMEOUT = 90
BILLING_TIMEOUT = 60


class ModalAccount:
    def __init__(
        self,
        client: modal.Client,
        workspace: modal.Workspace,
        *,
        app_name: str = APP,
        environment: str = "main",
    ):
        self.client = client
        self.workspace = workspace
        self.app_name = app_name
        self.environment = environment
        self._workers: dict[tuple[str, str], modal.Cls] = {}
        self._worker_lock = asyncio.Lock()

    async def close(self) -> None:
        self._workers.clear()
        await self.client.close.aio()

    @classmethod
    async def connect(
        cls,
        route: Workspace,
        lifetime: AsyncExitStack,
        *,
        config_path: Path | None = None,
        app_name: str = APP,
        environment: str = "main",
    ) -> "ModalAccount":
        modal_toml = config_path or (Path.home() / ".modal.toml")
        try:
            with modal_toml.open("rb") as f:
                auth = tomllib.load(f)[route.profile]
            token_id = auth["token_id"]
            token_secret = auth["token_secret"]
        except Exception as e:
            raise Failure(f"could not read profile {route.profile}", 77) from e
        async with AsyncExitStack() as init:
            try:
                async with asyncio.timeout(CONNECT_TIMEOUT):
                    client = await modal.Client.from_credentials.aio(
                        token_id, token_secret
                    )
                    init.push_async_callback(client.close.aio)
                    workspace = modal.Workspace.from_context(client=client)
                    await workspace.hydrate.aio()
            except (
                modal.exception.AuthError,
                modal.exception.PermissionDeniedError,
            ) as e:
                raise Failure(f"could not verify profile {route.profile}", 77) from e
            except Exception as e:
                if _is_transient(e):
                    raise Failure(
                        f"Modal unreachable while verifying {route.profile}", 75
                    ) from e
                raise Failure(f"could not verify profile {route.profile}", 77) from e
            if workspace.name != route.name:
                raise Failure("authenticated workspace differs from enrollment", 77)
            account = cls(client, workspace, app_name=app_name, environment=environment)
            init.pop_all()
            lifetime.push_async_callback(account.close)
            return account

    async def remaining(self) -> Decimal:
        try:
            async with asyncio.timeout(BILLING_TIMEOUT):
                summary = await self.workspace.billing.summary.aio()
        except (modal.exception.AuthError, modal.exception.PermissionDeniedError) as e:
            raise Failure("unable to verify billing", 77) from e
        except Exception as e:
            if _is_transient(e):
                raise Failure("Modal billing unreachable", 75) from e
            raise Failure("unable to verify billing", 77) from e
        return balance(summary.billed_cost, summary.adjustments)

    async def _worker(self, name: str) -> modal.Cls:
        key = (self.app_name, name)
        worker = self._workers.get(key)
        if worker is not None:
            return worker
        async with self._worker_lock:
            worker = self._workers.get(key)
            if worker is not None:
                return worker
            worker = modal.Cls.from_name(
                self.app_name,
                name,
                environment_name=self.environment,
                client=self.client,
            )
            await worker.hydrate.aio()
            self._workers[key] = worker
            return worker

    async def submit(self, request: Request, data: bytes) -> str:
        name = "Speech" if request.kind == "speech" else "OCR"
        key = (self.app_name, name)
        try:
            worker = await self._worker(name)
        except Exception as e:
            raise NotSubmitted(
                f"{self.app_name}/{name} unavailable in {self.workspace.name}", 75
            ) from e
        try:
            call = await worker().recognize.spawn.aio(unit(request, data))
        except Exception as e:
            if (
                isinstance(e, modal.exception.NotFoundError)
                and self._workers.get(key) is worker
            ):
                self._workers.pop(key, None)
            classified = classify_submit(e)
            if classified is not None:
                raise classified from e
            raise
        return call.object_id

    async def fetch(self, call_id: str) -> object:
        call = modal.FunctionCall.from_id(call_id, client=self.client)
        try:
            return await call.get.aio(timeout=4500)
        except modal.exception.InputCancellation as exc:
            classified = classify_fetch(call_id, exc)
            assert classified is not None
            raise classified from exc
        except Exception as exc:
            classified = classify_fetch(call_id, exc)
            if classified is not None:
                raise classified from exc
            raise

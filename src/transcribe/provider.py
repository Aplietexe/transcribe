import asyncio
import tomllib
import traceback
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack, suppress
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Self

import grpclib.client
import grpclib.exceptions
import modal
import modal.client
import modal.config
from google.protobuf import (
    descriptor,
    descriptor_pb2,
    descriptor_pool,
    empty_pb2,
    message_factory,
    symbol_database,
)
from google.protobuf.message import Message
from modal._grpc_client import UnaryUnaryWrapper, grpc_error_converter
from modal._utils.async_utils import synchronizer
from modal._utils.grpc_utils import (
    Retry,
    _retry_transient_errors,
    create_channel_with_fallbacks,
)
from modal_proto import api_pb2

from .billing import NotSubmitted, TerminalFailure, balance
from .config import Workspace
from .model import APP, Failure, Request

QUEUE_FULL_MESSAGE = "Could not create function call - the input queue seems to be full"

_WORKSPACE_LOOKUP_METHOD = "/modal.client.ModalClient/WorkspaceNameLookup"
_BILLING_SUMMARY_METHOD = "/modal.client.ModalClient/WorkspaceBillingSummary"
_SLIM_BILLING_FULL_NAME = "transcribe.slim.SlimBillingSummaryResponse"

_ = (descriptor_pb2, empty_pb2)
_EMPTY_PROTO: type[Message] = symbol_database.Default().GetSymbol(
    "google.protobuf.Empty"
)


def _build_slim_billing_proto() -> type[Message]:
    """Build a minimal protobuf reply type decoding only billed_cost and adjustments.

    Skips the potentially massive metered_cost_breakdown map at the C/UPB wire layer.
    """
    fd_type = descriptor.FieldDescriptor
    src = api_pb2.WorkspaceBillingSummaryResponse.DESCRIPTOR
    billed_field = src.fields_by_name["billed_cost"]
    adj_field = src.fields_by_name["adjustments"]
    assert billed_field.type == fd_type.TYPE_STRING
    adj_entry = adj_field.message_type
    assert adj_entry is not None
    assert adj_entry.fields_by_name["key"].type == fd_type.TYPE_STRING
    assert adj_entry.fields_by_name["value"].type == fd_type.TYPE_STRING

    pool = descriptor_pool.Default()
    try:
        existing = pool.FindMessageTypeByName(_SLIM_BILLING_FULL_NAME)
        return message_factory.GetMessageClass(existing)
    except KeyError:
        pass

    file_proto_cls: Any = symbol_database.Default().GetSymbol(
        "google.protobuf.FileDescriptorProto"
    )
    fdp = file_proto_cls()
    fdp.name = "transcribe_slim_billing.proto"
    fdp.package = "transcribe.slim"
    fdp.syntax = "proto3"

    msg = fdp.message_type.add()
    msg.name = "SlimBillingSummaryResponse"

    f_billed = msg.field.add()
    f_billed.name = "billed_cost"
    f_billed.number = billed_field.number
    f_billed.label = fd_type.LABEL_OPTIONAL
    f_billed.type = fd_type.TYPE_STRING

    entry = msg.nested_type.add()
    entry.name = "AdjustmentsEntry"
    entry.options.map_entry = True
    ek = entry.field.add()
    ek.name = "key"
    ek.number = 1
    ek.label = fd_type.LABEL_OPTIONAL
    ek.type = fd_type.TYPE_STRING
    ev = entry.field.add()
    ev.name = "value"
    ev.number = 2
    ev.label = fd_type.LABEL_OPTIONAL
    ev.type = fd_type.TYPE_STRING

    f_adj = msg.field.add()
    f_adj.name = "adjustments"
    f_adj.number = adj_field.number
    f_adj.label = fd_type.LABEL_REPEATED
    f_adj.type = fd_type.TYPE_MESSAGE
    f_adj.type_name = f".{_SLIM_BILLING_FULL_NAME}.AdjustmentsEntry"

    fd = pool.Add(fdp)
    return message_factory.GetMessageClass(
        fd.message_types_by_name["SlimBillingSummaryResponse"]
    )


_SLIM_BILLING_PROTO = _build_slim_billing_proto()


def _current_cycle_request() -> api_pb2.WorkspaceBillingSummaryRequest:
    cycle = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    request = api_pb2.WorkspaceBillingSummaryRequest()
    request.start_timestamp.FromDatetime(cycle)
    return request


def _balance_from_proto(summary: Any) -> Decimal:
    try:
        billed = Decimal(summary.billed_cost)
        adjustments: dict[str, Decimal] = {}
        raw_adjustments = summary.adjustments
        for key in ("Credits", "Plan Cost"):
            if key in raw_adjustments:
                raw = raw_adjustments[key]
                adjustments[key] = Decimal("0" if raw == "" else raw)
    except Exception as e:
        raise Failure("unable to verify billing", 77) from e
    return balance(billed, adjustments)


async def _fetch_slim_billing_raw(client: modal.client._Client) -> Message:
    channel = await client._get_channel(client.server_url)
    method = grpclib.client.UnaryUnaryMethod(
        channel,
        _BILLING_SUMMARY_METHOD,
        api_pb2.WorkspaceBillingSummaryRequest,
        _SLIM_BILLING_PROTO,
    )
    wrapper = UnaryUnaryWrapper(method, client, client.server_url)
    return await wrapper(_current_cycle_request())


_fetch_slim_billing = synchronizer.create_blocking(_fetch_slim_billing_raw)


def _extract_credentials(
    profiles: Mapping[str, object], profile: str
) -> tuple[str, str]:
    try:
        auth = profiles[profile]
        if not isinstance(auth, Mapping):
            raise TypeError("profile entry must be a table")
        token_id = auth["token_id"]
        token_secret = auth["token_secret"]
        if not isinstance(token_id, str) or not isinstance(token_secret, str):
            raise TypeError("credentials must be strings")
    except Exception as e:
        raise Failure(f"could not read profile {profile}", 77) from e
    return token_id, token_secret


async def _close_client_safely(client: modal.Client) -> None:
    with suppress(Exception):
        await client.close.aio()


def _is_transient(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            OSError,
            grpclib.exceptions.StreamTerminatedError,
            modal.exception.ConnectionError,
            modal.exception.TimeoutError,
            modal.exception.ServiceError,
        ),
    )


def _control_plane_failure(
    exc: Exception, auth_msg: str, transient_msg: str
) -> Failure:
    if isinstance(
        exc, (modal.exception.AuthError, modal.exception.PermissionDeniedError)
    ):
        return Failure(auth_msg, 77)
    if _is_transient(exc):
        return Failure(transient_msg, 75)
    return Failure(auth_msg, 77)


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
        workspace: modal.Workspace | str,
        *,
        app_name: str = APP,
        environment: str = "main",
        on_close: Callable[["ModalAccount"], None] | None = None,
    ):
        self.client = client
        self.workspace = workspace
        self.workspace_name = (
            workspace if isinstance(workspace, str) else (workspace.name or "")
        )
        self.app_name = app_name
        self.environment = environment
        self._on_close = on_close
        self._workers: dict[tuple[str, str, str], Any] = {}
        self._worker_locks: dict[tuple[str, str, str], asyncio.Lock] = {}
        self._closed = False

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._workers.clear()
        self._worker_locks.clear()
        if self._on_close is not None:
            self._on_close(self)
        await self.client.close.aio()

    @classmethod
    async def _connect_with_credentials(
        cls,
        route: Workspace,
        token_id: str,
        token_secret: str,
        *,
        app_name: str = APP,
        environment: str = "main",
        on_close: Callable[["ModalAccount"], None] | None = None,
    ) -> Self:
        client: modal.Client | None = None
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT):
                client = await modal.Client.from_credentials.aio(token_id, token_secret)
                workspace = modal.Workspace.from_context(client=client)
                await workspace.hydrate.aio()
        except BaseException as e:
            if client is not None:
                await _close_client_safely(client)
            if not isinstance(e, Exception):
                raise
            raise _control_plane_failure(
                e,
                f"could not verify profile {route.profile}",
                f"Modal unreachable while verifying {route.profile}",
            ) from e
        if workspace.name != route.name:
            await _close_client_safely(client)
            raise Failure("authenticated workspace differs from enrollment", 77)
        return cls(
            client,
            workspace,
            app_name=app_name,
            environment=environment,
            on_close=on_close,
        )

    @classmethod
    async def connect(
        cls,
        route: Workspace,
        lifetime: AsyncExitStack,
        *,
        config_path: Path | None = None,
        app_name: str = APP,
        environment: str = "main",
    ) -> Self:
        modal_toml = config_path or (Path.home() / ".modal.toml")
        try:
            with modal_toml.open("rb") as f:
                profiles = tomllib.load(f)
        except Exception as e:
            raise Failure(f"could not read profile {route.profile}", 77) from e
        token_id, token_secret = _extract_credentials(profiles, route.profile)
        account = await cls._connect_with_credentials(
            route,
            token_id,
            token_secret,
            app_name=app_name,
            environment=environment,
        )
        lifetime.push_async_callback(account.close)
        return account

    async def remaining(self) -> Decimal:
        try:
            async with asyncio.timeout(BILLING_TIMEOUT):
                summary = await _fetch_slim_billing.aio(self.client)
        except Exception as e:
            raise _control_plane_failure(
                e, "unable to verify billing", "Modal billing unreachable"
            ) from e
        return _balance_from_proto(summary)

    async def _worker_method(self, name: str) -> Any:
        key = (self.app_name, self.environment, name)
        method = self._workers.get(key)
        if method is not None:
            return method
        lock = self._worker_locks.setdefault(key, asyncio.Lock())
        async with lock:
            method = self._workers.get(key)
            if method is not None:
                return method
            try:
                worker = modal.Cls.from_name(
                    self.app_name,
                    name,
                    environment_name=self.environment,
                    client=self.client,
                )
                await worker.hydrate.aio()
                method = worker().recognize
            except Exception as e:
                raise NotSubmitted(
                    f"{self.app_name}/{name} unavailable in {self.workspace_name}", 75
                ) from e
            self._workers[key] = method
            return method

    async def submit(self, request: Request, data: bytes) -> str:
        name = "Speech" if request.kind == "speech" else "OCR"
        key = (self.app_name, self.environment, name)
        method = await self._worker_method(name)
        try:
            call = await method.spawn.aio(unit(request, data))
        except Exception as e:
            if (
                isinstance(e, modal.exception.NotFoundError)
                and self._workers.get(key) is method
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


class ModalSession:
    """Session-scoped Modal credential cache, shared HTTP/2 workspace prober, and client registry."""

    def __init__(
        self,
        lifetime: AsyncExitStack,
        *,
        config_path: Path | None = None,
        app_name: str = APP,
        environment: str = "main",
    ):
        self._config_path = config_path or (Path.home() / ".modal.toml")
        self._app_name = app_name
        self._environment = environment
        self._profiles: dict[str, object] | None = None
        self._profiles_error: Exception | None = None
        self._accounts: set[ModalAccount] = set()
        self._probe_channel_task: asyncio.Task[grpclib.client.Channel] | None = None
        self._probe_lock = asyncio.Lock()
        lifetime.push_async_callback(self.close)

    def _credentials(self, route: Workspace) -> tuple[str, str]:
        if self._profiles is None:
            try:
                with self._config_path.open("rb") as f:
                    self._profiles = tomllib.load(f)
            except (OSError, tomllib.TOMLDecodeError) as e:
                self._profiles_error = e
                self._profiles = {}
        if self._profiles_error is not None:
            raise Failure(
                f"could not read profile {route.profile}", 77
            ) from self._profiles_error
        return _extract_credentials(self._profiles, route.profile)

    async def _open_probe_channel(self) -> grpclib.client.Channel:
        server_url = modal.config.config["server_url"]
        metadata = modal.client._get_metadata(
            api_pb2.CLIENT_TYPE_CLIENT,
            None,
            modal.__version__,
        )
        async with asyncio.timeout(CONNECT_TIMEOUT):
            return await create_channel_with_fallbacks(server_url, metadata)

    async def _get_probe_channel(self) -> grpclib.client.Channel:
        async with self._probe_lock:
            task = self._probe_channel_task
            if task is None:
                task = asyncio.create_task(self._open_probe_channel())
                self._probe_channel_task = task
        return await asyncio.shield(task)

    async def probe(self, route: Workspace) -> Decimal:
        token_id, token_secret = self._credentials(route)
        try:
            channel = await self._get_probe_channel()
        except Exception as e:
            raise _control_plane_failure(
                e,
                f"could not verify profile {route.profile}",
                f"Modal unreachable while verifying {route.profile}",
            ) from e

        auth_meta = [
            ("x-modal-token-id", token_id),
            ("x-modal-token-secret", token_secret),
        ]
        lookup_method = grpclib.client.UnaryUnaryMethod(
            channel,
            _WORKSPACE_LOOKUP_METHOD,
            _EMPTY_PROTO,
            api_pb2.WorkspaceNameLookupResponse,
        )
        billing_method = grpclib.client.UnaryUnaryMethod(
            channel,
            _BILLING_SUMMARY_METHOD,
            api_pb2.WorkspaceBillingSummaryRequest,
            _SLIM_BILLING_PROTO,
        )

        async def _lookup() -> str | None:
            try:
                async with asyncio.timeout(CONNECT_TIMEOUT):
                    with grpc_error_converter():
                        resp = await _retry_transient_errors(
                            lookup_method,
                            _EMPTY_PROTO(),
                            retry=Retry(),
                            metadata=auth_meta,
                        )
            except Exception as e:
                raise _control_plane_failure(
                    e,
                    f"could not verify profile {route.profile}",
                    f"Modal unreachable while verifying {route.profile}",
                ) from e
            return resp.username or None

        async def _billing() -> Message:
            try:
                async with asyncio.timeout(BILLING_TIMEOUT):
                    with grpc_error_converter():
                        return await _retry_transient_errors(
                            billing_method,
                            _current_cycle_request(),
                            retry=Retry(),
                            metadata=auth_meta,
                        )
            except Exception as e:
                raise _control_plane_failure(
                    e, "unable to verify billing", "Modal billing unreachable"
                ) from e

        lookup_task = asyncio.create_task(_lookup())
        billing_task = asyncio.create_task(_billing())
        try:
            name = await lookup_task
            if name != route.name:
                raise Failure("authenticated workspace differs from enrollment", 77)
            summary = await billing_task
        finally:
            for task in (lookup_task, billing_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(lookup_task, billing_task, return_exceptions=True)
        return _balance_from_proto(summary)

    async def open_verified(self, route: Workspace) -> ModalAccount:
        token_id, token_secret = self._credentials(route)
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT):
                client = await modal.Client.from_credentials.aio(token_id, token_secret)
        except Exception as e:
            raise _control_plane_failure(
                e,
                f"could not verify profile {route.profile}",
                f"Modal unreachable while verifying {route.profile}",
            ) from e
        account = ModalAccount(
            client,
            route.name,
            app_name=self._app_name,
            environment=self._environment,
            on_close=self._accounts.discard,
        )
        self._accounts.add(account)
        return account

    async def connect(self, route: Workspace) -> ModalAccount:
        token_id, token_secret = self._credentials(route)
        account = await ModalAccount._connect_with_credentials(
            route,
            token_id,
            token_secret,
            app_name=self._app_name,
            environment=self._environment,
            on_close=self._accounts.discard,
        )
        self._accounts.add(account)
        return account

    async def close_probe(self) -> None:
        task = self._probe_channel_task
        self._probe_channel_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
            with suppress(BaseException):
                await task
        if task.done() and not task.cancelled() and task.exception() is None:
            with suppress(Exception):
                task.result().close()
            await asyncio.sleep(0)

    async def close(self) -> None:
        await self.close_probe()
        results = await asyncio.gather(
            *(account.close() for account in list(self._accounts)),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

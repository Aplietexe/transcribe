"""Local loopback/Unix-socket fake Modal gRPC control plane for offline testing.

Drives the unmodified ``modal==1.7.1`` SDK (gRPC channel, protobuf serialization,
``WorkspaceBillingSummary._from_proto``, blob uploads, ``FunctionMap``,
``FunctionGetOutputs``, ``_process_result``, and ``client.close``) with zero
network traffic and zero monkeypatching of Modal classes.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import threading
import time
from collections.abc import Callable, Generator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

from google.protobuf import symbol_database
from google.protobuf.message import Message
from grpclib.const import Cardinality, Handler, Status
from grpclib.exceptions import GRPCError
from grpclib.server import Server, Stream
from modal._serialization import deserialize, serialize
from modal_proto import api_pb2
from PIL import Image

from workers import app as workers

Empty: type[Message] = symbol_database.Default().GetSymbol("google.protobuf.Empty")


@dataclass
class WorkspaceSpec:
    name: str
    token_id: str
    token_secret: str
    billed_cost: str = "0E-8"
    metered_cost: str = "4.81000000"
    adjustments: dict[str, str] = field(
        default_factory=lambda: {
            "Credits": "-4.81000000",
            "Free Storage": "0",
            "Plan Cost": "0",
        }
    )
    apps: dict[tuple[str, str], set[str]] = field(
        default_factory=lambda: {(workers.APP, "main"): {"OCR", "Speech"}}
    )
    billing_error: tuple[Status, str] | None = None
    lookup_error: tuple[Status, str] | None = None
    class_error: tuple[Status, str] | None = None
    submit_error: tuple[Status, str] | None = None
    queue_full: bool = False
    accept_then_drop: bool = False
    reset_lookup: bool = False


@dataclass
class CallRecord:
    call_id: str
    workspace: str
    app_name: str
    worker: str
    lang: str
    data: bytes
    sha256: str
    blob_backed: bool
    reply: object | None = None
    generic_result: api_pb2.GenericResult | None = None
    fetch_error: tuple[Status, str] | None = None
    fetches: int = 0
    expired: bool = False
    seconds: float = 0
    accepted_at: float = field(default_factory=time.monotonic)


def _provenance(call: CallRecord, settings: str, revision: str) -> dict[str, str]:
    return {
        "app": workers.APP,
        "settings": settings,
        "revision": revision,
        "sha256": call.sha256,
    }


def default_handler(call: CallRecord) -> dict[str, Any]:
    """Produce a valid worker reply (with provenance) from the submitted bytes."""
    if call.worker == "Speech":
        lang = "es" if call.lang == "es" else "en"
        word_end = 1.0
        return {
            "language": lang,
            "segments": [
                {
                    "start": 0.0,
                    "end": word_end,
                    "text": f"speech {call.sha256[:8]}",
                    "words": [
                        {"word": "speech", "start": 0.0, "end": round(word_end / 2, 3)},
                        {
                            "word": call.sha256[:8],
                            "start": round(word_end / 2, 3),
                            "end": word_end,
                        },
                    ],
                }
            ],
            "warnings": [],
            "provenance": {
                **_provenance(call, workers.SPEECH_SETTINGS, workers.ASR_ID),
                "input_id": f"in-{call.call_id}",
            },
        }
    width, height = 64, 64
    marker = call.sha256[:8]
    try:
        with Image.open(io.BytesIO(call.data)) as img:
            width, height = img.size
            rgb = img.convert("RGB")
            px = rgb.getpixel((width // 2, height // 2))
            marker = f"{marker} rgb={px}"
    except OSError:
        pass
    return {
        "html": f'<div data-label="Text"><p>page {marker}</p></div>',
        "width": width,
        "height": height,
        "warnings": [],
        "provenance": _provenance(call, workers.OCR_SETTINGS, workers.OCR_ID),
    }


class _BlobStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.uploads: list[tuple[str, int]] = []
        self.put_attempts = 0
        self.fail_put: bool = False
        self.get_attempts: list[str] = []
        self.fail_get = False
        self._lock = threading.Lock()
        self.base_url: str

    @contextmanager
    def serve(self) -> Generator[None]:
        store = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                blob_id = self.path.lstrip("/")
                with store._lock:
                    store.get_attempts.append(blob_id)
                    body = store.blobs.get(blob_id)
                if store.fail_get or body is None:
                    self.send_error(503 if store.fail_get else 404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_PUT(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                blob_id = self.path.lstrip("/")
                with store._lock:
                    store.put_attempts += 1
                if store.fail_put:
                    self.send_response(503)
                    self.end_headers()
                    return
                with store._lock:
                    store.blobs[blob_id] = body
                    store.uploads.append((blob_id, len(body)))
                etag = hashlib.md5(body).hexdigest()
                self.send_response(200)
                self.send_header("ETag", f'"{etag}"')
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            self.base_url = f"http://127.0.0.1:{server.server_port}"
            thread = threading.Thread(
                target=server.serve_forever, args=(0.01,), daemon=True
            )
            thread.start()
            try:
                yield
            finally:
                server.shutdown()
                thread.join(timeout=5)


class FakeModalService:
    """Implements the subset of Modal's gRPC control plane used by ModalAccount."""

    def __mapping__(self) -> dict[str, Handler]:
        return {
            "/modal.client.ModalClient/WorkspaceNameLookup": Handler(
                self.WorkspaceNameLookup,
                Cardinality.UNARY_UNARY,
                Empty,
                api_pb2.WorkspaceNameLookupResponse,
            ),
            "/modal.client.ModalClient/WorkspaceBillingSummary": Handler(
                self.WorkspaceBillingSummary,
                Cardinality.UNARY_UNARY,
                api_pb2.WorkspaceBillingSummaryRequest,
                api_pb2.WorkspaceBillingSummaryResponse,
            ),
            "/modal.client.ModalClient/ClassGet": Handler(
                self.ClassGet,
                Cardinality.UNARY_UNARY,
                api_pb2.ClassGetRequest,
                api_pb2.ClassGetResponse,
            ),
            "/modal.client.ModalClient/FunctionGet": Handler(
                self.FunctionGet,
                Cardinality.UNARY_UNARY,
                api_pb2.FunctionGetRequest,
                api_pb2.FunctionGetResponse,
            ),
            "/modal.client.ModalClient/BlobCreate": Handler(
                self.BlobCreate,
                Cardinality.UNARY_UNARY,
                api_pb2.BlobCreateRequest,
                api_pb2.BlobCreateResponse,
            ),
            "/modal.client.ModalClient/BlobGet": Handler(
                self.BlobGet,
                Cardinality.UNARY_UNARY,
                api_pb2.BlobGetRequest,
                api_pb2.BlobGetResponse,
            ),
            "/modal.client.ModalClient/FunctionMap": Handler(
                self.FunctionMap,
                Cardinality.UNARY_UNARY,
                api_pb2.FunctionMapRequest,
                api_pb2.FunctionMapResponse,
            ),
            "/modal.client.ModalClient/FunctionPutInputs": Handler(
                self.FunctionPutInputs,
                Cardinality.UNARY_UNARY,
                api_pb2.FunctionPutInputsRequest,
                api_pb2.FunctionPutInputsResponse,
            ),
            "/modal.client.ModalClient/FunctionGetOutputs": Handler(
                self.FunctionGetOutputs,
                Cardinality.UNARY_UNARY,
                api_pb2.FunctionGetOutputsRequest,
                api_pb2.FunctionGetOutputsResponse,
            ),
        }

    def __init__(
        self,
        workspaces: list[WorkspaceSpec],
        blobs: _BlobStore,
    ) -> None:
        self.workspaces_by_token: dict[tuple[str, str], WorkspaceSpec] = {
            (w.token_id, w.token_secret): w for w in workspaces
        }
        self.workspaces: dict[str, WorkspaceSpec] = {w.name: w for w in workspaces}
        self.blobs = blobs
        self.blob_threshold = 8192

        self.handler: Callable[[CallRecord], dict[str, Any]] = default_handler
        self.on_submit: Callable[[CallRecord], None] | None = None
        self.fetch_gate_events: dict[str, threading.Event] = {}

        self.lookups: list[str] = []
        self.billing_reads: list[str] = []
        self.class_lookups: list[str] = []
        self.submit_attempts = 0
        self.queue_rejections: list[str] = []
        self.calls: dict[str, CallRecord] = {}
        self.accepted: list[CallRecord] = []
        self._idempotency: dict[tuple[str, str], str] = {}
        self._func_meta: dict[str, tuple[str, str, str]] = {}
        self._seq = 0
        self._blob_seq = 0
        self._lock = threading.Lock()

    def _auth(self, stream: Stream[Any, Any]) -> WorkspaceSpec:
        meta = stream.metadata or {}
        token_id = str(meta.get("x-modal-token-id", ""))
        token_secret = str(meta.get("x-modal-token-secret", ""))
        ws = self.workspaces_by_token.get((token_id, token_secret))
        if ws is None:
            raise GRPCError(Status.UNAUTHENTICATED, "Invalid token credentials")
        return ws

    async def WorkspaceNameLookup(self, stream: Stream[Any, Any]) -> None:
        await stream.recv_message()
        ws = self._auth(stream)
        with self._lock:
            self.lookups.append(ws.name)
        if ws.reset_lookup:
            await stream.cancel()
            return
        if ws.lookup_error is not None:
            raise GRPCError(*ws.lookup_error)
        await stream.send_message(
            api_pb2.WorkspaceNameLookupResponse(
                workspace_name=ws.name, username=ws.name
            )
        )

    async def WorkspaceBillingSummary(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        ws = self._auth(stream)
        with self._lock:
            self.billing_reads.append(ws.name)
        if ws.billing_error is not None:
            raise GRPCError(*ws.billing_error)
        resp = api_pb2.WorkspaceBillingSummaryResponse(
            metered_cost=ws.metered_cost,
            billed_cost=ws.billed_cost,
            adjustments=ws.adjustments,
        )
        resp.start_timestamp.CopyFrom(req.start_timestamp)
        resp.end_timestamp.FromDatetime(datetime.now(UTC))
        await stream.send_message(resp)

    async def ClassGet(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        ws = self._auth(stream)
        with self._lock:
            self.class_lookups.append(req.object_tag)
        if ws.class_error is not None:
            raise GRPCError(*ws.class_error)
        classes = ws.apps.get((req.app_name, req.environment_name or "main"), set())
        if req.object_tag not in classes:
            raise GRPCError(
                Status.NOT_FOUND,
                f"Class {req.object_tag} not found in {req.app_name}/{req.environment_name}",
            )
        await stream.send_message(
            api_pb2.ClassGetResponse(
                class_id=f"cs-{ws.name}-{req.object_tag}",
                handle_metadata=api_pb2.ClassHandleMetadata(),
            )
        )

    async def FunctionGet(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        ws = self._auth(stream)
        cls_name = req.object_tag.removesuffix(".*")
        classes = ws.apps.get((req.app_name, req.environment_name or "main"), set())
        if cls_name not in classes:
            raise GRPCError(
                Status.NOT_FOUND,
                f"Function {req.object_tag} not found in {req.app_name}",
            )
        func_id = f"fu-{ws.name}-{req.app_name}-{cls_name}"
        with self._lock:
            self._func_meta[func_id] = (ws.name, req.app_name, cls_name)
        method_meta = api_pb2.FunctionHandleMetadata(
            function_name=f"{cls_name}.recognize",
            function_type=api_pb2.Function.FUNCTION_TYPE_FUNCTION,
            is_method=True,
            use_method_name="recognize",
            app_id=f"ap-{ws.name}-{req.app_name}",
            max_object_size_bytes=self.blob_threshold,
            max_async_object_size_bytes=self.blob_threshold,
            supported_input_formats=[api_pb2.DATA_FORMAT_PICKLE],
            supported_output_formats=[api_pb2.DATA_FORMAT_PICKLE],
        )
        await stream.send_message(
            api_pb2.FunctionGetResponse(
                function_id=func_id,
                handle_metadata=api_pb2.FunctionHandleMetadata(
                    function_name=req.object_tag,
                    function_type=api_pb2.Function.FUNCTION_TYPE_FUNCTION,
                    app_id=f"ap-{ws.name}-{req.app_name}",
                    max_object_size_bytes=self.blob_threshold,
                    max_async_object_size_bytes=self.blob_threshold,
                    supported_input_formats=[api_pb2.DATA_FORMAT_PICKLE],
                    supported_output_formats=[api_pb2.DATA_FORMAT_PICKLE],
                    method_handle_metadata={"recognize": method_meta},
                ),
                function=api_pb2.FunctionData(
                    ranked_functions=[
                        api_pb2.FunctionData.RankedFunction(
                            function=api_pb2.Function(function_name=req.object_tag)
                        )
                    ]
                ),
            )
        )

    async def BlobCreate(self, stream: Stream[Any, Any]) -> None:
        await stream.recv_message()
        self._auth(stream)
        with self._lock:
            self._blob_seq += 1
            blob_id = f"bl-{self._blob_seq}"
        url = f"{self.blobs.base_url}/{blob_id}"
        await stream.send_message(
            api_pb2.BlobCreateResponse(
                blob_ids=[blob_id],
                upload_urls=api_pb2.UploadUrlList(items=[url]),
            )
        )

    async def BlobGet(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        self._auth(stream)
        await stream.send_message(
            api_pb2.BlobGetResponse(download_url=f"{self.blobs.base_url}/{req.blob_id}")
        )

    def _decode_input(
        self, item: api_pb2.FunctionPutInputsItem, worker: str
    ) -> tuple[bytes, str, bool]:
        fn_input = item.input
        assert fn_input.method_name == "recognize"
        blob_backed = bool(fn_input.args_blob_id)
        raw = self.blobs.blobs[fn_input.args_blob_id] if blob_backed else fn_input.args
        args, kwargs = deserialize(raw, None)
        assert not kwargs and len(args) == 1
        langs = ("auto", *workers.ALIGNERS) if worker == "Speech" else ("auto",)
        try:
            data, lang = workers.checked(args[0], langs)
        except workers.Rejected as exc:
            raise GRPCError(Status.INVALID_ARGUMENT, str(exc)) from exc
        return data, lang, blob_backed

    async def FunctionMap(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        ws = self._auth(stream)
        (item,) = req.pipelined_inputs
        with self._lock:
            meta = self._func_meta.get(req.function_id)
            if meta is None or meta[0] != ws.name:
                raise GRPCError(Status.NOT_FOUND, f"Unknown function {req.function_id}")
            _, app_name, worker = meta
            self.submit_attempts += 1
            if worker not in ws.apps.get((app_name, "main"), set()):
                raise GRPCError(Status.NOT_FOUND, f"Missing worker {worker}")

        if ws.submit_error is not None:
            raise GRPCError(*ws.submit_error)
        if ws.queue_full:
            await stream.send_message(
                api_pb2.FunctionMapResponse(
                    function_call_id=f"fc-{req.function_id}-full"
                )
            )
            return

        key = str((stream.metadata or {}).get("x-idempotency-key", ""))
        with self._lock:
            call_id = self._idempotency.get((ws.name, key))
            if call_id is None:
                data, lang, blob_backed = self._decode_input(item, worker)
                self._seq += 1
                call_id = f"fc-{self._seq}"
                record = CallRecord(
                    call_id=call_id,
                    workspace=ws.name,
                    app_name=app_name,
                    worker=worker,
                    lang=lang,
                    data=data,
                    sha256=hashlib.sha256(data).hexdigest(),
                    blob_backed=blob_backed,
                )
                self.calls[call_id] = record
                self.accepted.append(record)
                if key:
                    self._idempotency[(ws.name, key)] = call_id
            else:
                record = None

        if record is not None and self.on_submit is not None:
            self.on_submit(record)
        if ws.accept_then_drop:
            raise GRPCError(Status.UNAVAILABLE, "connection lost after acceptance")
        await stream.send_message(
            api_pb2.FunctionMapResponse(
                function_call_id=call_id,
                pipelined_inputs=[
                    api_pb2.FunctionPutInputsResponseItem(
                        idx=item.idx, input_id=f"in-{call_id}"
                    )
                ],
            )
        )

    async def FunctionPutInputs(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        ws = self._auth(stream)
        assert ws.queue_full and req.function_call_id == f"fc-{req.function_id}-full"
        (item,) = req.inputs
        owner, _, worker = self._func_meta[req.function_id]
        assert owner == ws.name
        self._decode_input(item, worker)
        self.queue_rejections.append(req.function_call_id)
        await stream.send_message(api_pb2.FunctionPutInputsResponse())

    async def FunctionGetOutputs(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        ws = self._auth(stream)
        with self._lock:
            record = self.calls.get(req.function_call_id)
        if record is None or record.workspace != ws.name:
            raise GRPCError(
                Status.NOT_FOUND, f"Function call {req.function_call_id} not found"
            )
        record.fetches += 1
        gate = self.fetch_gate_events.get(record.call_id)
        # Like Modal, wait no longer than asked and then say whether the work still runs.
        if gate is not None:
            running = not await asyncio.to_thread(gate.wait, req.timeout)
        else:
            left = record.accepted_at + record.seconds - time.monotonic()
            running = left > req.timeout
            await asyncio.sleep(max(0, min(left, req.timeout)))
        if running:
            await stream.send_message(
                api_pb2.FunctionGetOutputsResponse(num_unfinished_inputs=1)
            )
            return
        if record.fetch_error is not None:
            raise GRPCError(*record.fetch_error)
        if record.expired:
            await asyncio.sleep(req.timeout)
            await stream.send_message(api_pb2.FunctionGetOutputsResponse())
            return
        if record.generic_result is not None:
            result = record.generic_result
        else:
            reply = record.reply if record.reply is not None else self.handler(record)
            record.reply = reply
            payload = serialize(reply)
            result = api_pb2.GenericResult(
                status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS,
                data=payload,
            )
        await stream.send_message(
            api_pb2.FunctionGetOutputsResponse(
                outputs=[
                    api_pb2.FunctionGetOutputsItem(
                        idx=0,
                        input_id=f"in-{record.call_id}",
                        data_format=api_pb2.DATA_FORMAT_PICKLE,
                        result=result,
                    )
                ],
                num_unfinished_inputs=0,
            )
        )


class FakeModalServer:
    """Context manager running FakeModalService in a background thread over unix://."""

    def __init__(
        self,
        socket_dir: Path,
        workspaces: list[WorkspaceSpec] | None = None,
    ) -> None:
        self.socket_path = socket_dir / "modal.sock"
        self.server_url = f"unix://{self.socket_path}"
        self.blobs = _BlobStore()
        specs = workspaces or [
            WorkspaceSpec(
                name="owner",
                token_id="ak-owner",
                token_secret="as-owner",
            ),
            WorkspaceSpec(
                name="alt",
                token_id="ak-alt",
                token_secret="as-alt",
            ),
        ]
        self._specs = specs
        self.service = FakeModalService(specs, self.blobs)
        self._ready: Future[None] = Future()
        self._shutdown: Future[None] = Future()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def write_modal_toml(self, home: Path) -> Path:
        mapping = {"primary" if w.name == "owner" else w.name: w for w in self._specs}
        lines = []
        for idx, (profile, ws) in enumerate(mapping.items()):
            lines.append(f"[{profile}]")
            lines.append(f'token_id = "{ws.token_id}"')
            lines.append(f'token_secret = "{ws.token_secret}"')
            lines.append(f'server_url = "{self.server_url}"')
            if idx == 0:
                lines.append("active = true")
            lines.append("")
        path = home / ".modal.toml"
        path.write_text("\n".join(lines), encoding="utf-8")
        path.chmod(0o600)
        return path

    def configure_in_process(self, monkeypatch: Any, home: Path) -> Path:
        import modal.config

        for var in tuple(os.environ):
            if var.startswith("MODAL_"):
                monkeypatch.delenv(var, raising=False)
        toml = self.write_modal_toml(home)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("MODAL_SERVER_URL", self.server_url)
        monkeypatch.setattr(modal.config, "user_config_path", str(toml))
        monkeypatch.setattr(
            modal.config, "_user_config", modal.config._read_user_config()
        )
        monkeypatch.setattr(
            modal.config, "_profile", modal.config._config_active_profile()
        )
        return toml

    def set_credit(self, workspace: str, remaining: Decimal) -> None:
        used = remaining - Decimal(30)
        self.service.workspaces[workspace].adjustments["Credits"] = f"{used:.8f}"

    async def _serve(self) -> None:
        with self.blobs.serve():
            server = Server([self.service])
            await server.start(path=str(self.socket_path))
            try:
                async with server:
                    self._ready.set_result(None)
                    await asyncio.wrap_future(self._shutdown)
            finally:
                self.socket_path.unlink(missing_ok=True)

    def _run(self) -> None:
        try:
            asyncio.run(self._serve())
        except BaseException as exc:
            if self._ready.done():
                raise
            self._ready.set_exception(exc)

    def start(self) -> Self:
        self._thread.start()
        try:
            self._ready.result(timeout=10)
        except BaseException:
            self.stop()
            raise
        return self

    def stop(self) -> None:
        if not self._shutdown.done():
            self._shutdown.set_result(None)
        self._thread.join(timeout=10)
        assert not self._thread.is_alive(), "FakeModalServer failed to stop"

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()

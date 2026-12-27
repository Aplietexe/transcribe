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
import socket
import threading
from collections.abc import Callable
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

from transcribe.model import APP, ASR, OCR, OCR_SETTINGS, SPEECH_SETTINGS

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
    metered_cost_breakdown: dict[str, str] = field(default_factory=dict)
    apps: dict[tuple[str, str], set[str]] = field(
        default_factory=lambda: {(APP, "main"): {"OCR", "Speech"}}
    )
    billing_error: tuple[Status, str] | None = None
    lookup_error: tuple[Status, str] | None = None
    submit_error: tuple[Status, str] | None = None
    accept_then_drop: bool = False


@dataclass
class CallRecord:
    call_id: str
    workspace: str
    app_name: str
    worker: str
    method: str
    lang: str
    data: bytes
    sha256: str
    blob_backed: bool
    status: str = "accepted"
    reply: object | None = None
    generic_result: api_pb2.GenericResult | None = None
    fetch_error: tuple[Status, str] | None = None
    fetches: int = 0
    release: asyncio.Event | None = None


def default_handler(call: CallRecord) -> dict[str, Any]:
    """Produce a valid worker reply (with provenance) from the submitted bytes."""
    if call.worker == "Speech":
        lang = "es" if call.lang == "es" else "en"
        dur = round(len(call.data) / 32000, 3)
        word_end = max(0.1, min(dur, 1.0)) if dur else 0.5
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
                "app": call.app_name,
                "settings": SPEECH_SETTINGS,
                "revision": ASR,
                "sha256": call.sha256,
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
        "provenance": {
            "app": call.app_name,
            "settings": OCR_SETTINGS,
            "revision": OCR,
            "sha256": call.sha256,
            "input_id": f"in-{call.call_id}",
        },
    }


def _loopback_available() -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return True
    except OSError:
        return False
    finally:
        sock.close()


class _BlobStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.uploads: list[tuple[str, int]] = []
        self.downloads: list[str] = []
        self.fail_put: bool = False
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str | None = None

    def start(self) -> None:
        if not _loopback_available():
            return
        store = self

        class Handler(BaseHTTPRequestHandler):
            def do_PUT(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                blob_id = self.path.lstrip("/")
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

            def do_GET(self) -> None:
                blob_id = self.path.lstrip("/")
                with store._lock:
                    body = store.blobs.get(blob_id)
                    if body is not None:
                        store.downloads.append(blob_id)
                if body is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class FakeModalService:
    """Implements the subset of Modal's gRPC control plane used by ModalAccount."""

    def __mapping__(self) -> dict[str, Handler]:
        return {
            "/modal.client.ModalClient/ClientHello": Handler(
                self.ClientHello,
                Cardinality.UNARY_UNARY,
                Empty,
                api_pb2.ClientHelloResponse,
            ),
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
            "/modal.client.ModalClient/FunctionBlobCreate": Handler(
                self.FunctionBlobCreate,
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
            "/modal.client.ModalClient/FunctionBlobGet": Handler(
                self.FunctionBlobGet,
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
        *,
        blob_threshold: int | None = None,
    ) -> None:
        self.workspaces_by_token: dict[tuple[str, str], WorkspaceSpec] = {
            (w.token_id, w.token_secret): w for w in workspaces
        }
        self.workspaces: dict[str, WorkspaceSpec] = {w.name: w for w in workspaces}
        self.blobs = blobs
        if blob_threshold is not None:
            self.blob_threshold = blob_threshold
        elif blobs.base_url is not None:
            self.blob_threshold = 8192
        else:
            self.blob_threshold = 64 * 1024 * 1024

        self.handler: Callable[[CallRecord], dict[str, Any]] = default_handler
        self.on_submit: Callable[[CallRecord], None] | None = None
        self.on_fetch: Callable[[CallRecord], None] | None = None
        self.hold_predicates: list[Callable[[CallRecord], bool]] = []
        self.fetch_gate_events: dict[str, threading.Event] = {}
        self.submit_hook: Callable[[WorkspaceSpec, CallRecord], None] | None = None

        self.lookups: list[str] = []
        self.billing_reads: list[str] = []
        self.class_lookups: list[tuple[str, str, str, str]] = []
        self.function_lookups: list[tuple[str, str, str, str]] = []
        self.submit_attempts: list[tuple[str, str, int]] = []
        self.calls: dict[str, CallRecord] = {}
        self.accepted: list[CallRecord] = []
        self._idempotency: dict[tuple[str, str], str] = {}
        self._func_meta: dict[str, tuple[str, str, str, str]] = {}
        self._seq = 0
        self._blob_seq = 0
        self._lock = threading.Lock()
        self.loop: asyncio.AbstractEventLoop | None = None

    def _auth(self, stream: Stream[Any, Any]) -> WorkspaceSpec:
        meta = stream.metadata or {}
        token_id = str(meta.get("x-modal-token-id", ""))
        token_secret = str(meta.get("x-modal-token-secret", ""))
        ws = self.workspaces_by_token.get((token_id, token_secret))
        if ws is None:
            raise GRPCError(Status.UNAUTHENTICATED, "Invalid token credentials")
        return ws

    async def ClientHello(self, stream: Stream[Any, Any]) -> None:
        await stream.recv_message()
        self._auth(stream)
        await stream.send_message(api_pb2.ClientHelloResponse())

    async def WorkspaceNameLookup(self, stream: Stream[Any, Any]) -> None:
        await stream.recv_message()
        ws = self._auth(stream)
        with self._lock:
            self.lookups.append(ws.name)
        if ws.lookup_error is not None:
            raise GRPCError(*ws.lookup_error)
        await stream.send_message(
            api_pb2.WorkspaceNameLookupResponse(
                workspace_name=ws.name, username=ws.name
            )
        )

    async def WorkspaceBillingSummary(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        ws = self._auth(stream)
        with self._lock:
            self.billing_reads.append(ws.name)
        if ws.billing_error is not None:
            raise GRPCError(*ws.billing_error)
        resp = api_pb2.WorkspaceBillingSummaryResponse(
            metered_cost=ws.metered_cost,
            billed_cost=ws.billed_cost,
            adjustments=ws.adjustments,
            metered_cost_breakdown=ws.metered_cost_breakdown,
        )
        if req is not None and req.start_timestamp.seconds != 0:
            resp.start_timestamp.CopyFrom(req.start_timestamp)
        else:
            now = datetime.now(UTC).replace(
                day=1, hour=0, minute=0, second=0, microsecond=0
            )
            resp.start_timestamp.FromDatetime(now)
        resp.end_timestamp.FromDatetime(datetime.now(UTC))
        await stream.send_message(resp)

    async def ClassGet(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        ws = self._auth(stream)
        with self._lock:
            self.class_lookups.append(
                (ws.name, req.app_name, req.environment_name, req.object_tag)
            )
        classes = ws.apps.get((req.app_name, req.environment_name or "main"), set())
        if req.object_tag not in classes:
            raise GRPCError(
                Status.NOT_FOUND,
                f"Class {req.object_tag} not found in {req.app_name}/{req.environment_name}",
            )
        method_meta = api_pb2.FunctionHandleMetadata(
            function_name=f"{req.object_tag}.recognize",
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
            api_pb2.ClassGetResponse(
                class_id=f"cs-{ws.name}-{req.object_tag}",
                handle_metadata=api_pb2.ClassHandleMetadata(
                    class_function_id=f"fu-{ws.name}-{req.app_name}-{req.object_tag}",
                    class_function_metadata=api_pb2.FunctionHandleMetadata(
                        function_name=f"{req.object_tag}.*",
                        function_type=api_pb2.Function.FUNCTION_TYPE_FUNCTION,
                        app_id=f"ap-{ws.name}-{req.app_name}",
                        max_object_size_bytes=self.blob_threshold,
                        max_async_object_size_bytes=self.blob_threshold,
                        supported_input_formats=[api_pb2.DATA_FORMAT_PICKLE],
                        supported_output_formats=[api_pb2.DATA_FORMAT_PICKLE],
                        method_handle_metadata={"recognize": method_meta},
                    ),
                ),
            )
        )

    async def FunctionGet(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        ws = self._auth(stream)
        cls_name = req.object_tag.removesuffix(".*")
        env_name = req.environment_name or "main"
        classes = ws.apps.get((req.app_name, env_name), set())
        if cls_name not in classes:
            raise GRPCError(
                Status.NOT_FOUND,
                f"Function {req.object_tag} not found in {req.app_name}",
            )
        func_id = f"fu-{ws.name}-{req.app_name}-{cls_name}"
        with self._lock:
            self.function_lookups.append(
                (ws.name, req.app_name, req.environment_name, req.object_tag)
            )
            self._func_meta[func_id] = (ws.name, req.app_name, env_name, cls_name)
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
        if self.blobs.base_url is None:
            raise GRPCError(Status.UNAVAILABLE, "blob store unavailable")
        with self._lock:
            self._blob_seq += 1
            blob_id = f"bl-{self._blob_seq}"
        url = f"{self.blobs.base_url}/{blob_id}"
        await stream.send_message(
            api_pb2.BlobCreateResponse(
                blob_id=blob_id,
                blob_ids=[blob_id],
                upload_url=url,
                upload_urls=api_pb2.UploadUrlList(items=[url]),
            )
        )

    async def FunctionBlobCreate(self, stream: Stream[Any, Any]) -> None:
        await self.BlobCreate(stream)

    async def BlobGet(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        self._auth(stream)
        if self.blobs.base_url is None:
            raise GRPCError(Status.UNAVAILABLE, "blob store unavailable")
        await stream.send_message(
            api_pb2.BlobGetResponse(download_url=f"{self.blobs.base_url}/{req.blob_id}")
        )

    async def FunctionBlobGet(self, stream: Stream[Any, Any]) -> None:
        await self.BlobGet(stream)

    def _decode_input(
        self, item: api_pb2.FunctionPutInputsItem
    ) -> tuple[str, dict[str, Any], bool]:
        fn_input = item.input
        blob_backed = bool(fn_input.args_blob_id)
        raw = self.blobs.blobs[fn_input.args_blob_id] if blob_backed else fn_input.args
        args, kwargs = deserialize(raw, None)
        assert not kwargs and len(args) == 1 and isinstance(args[0], dict)
        return fn_input.method_name, args[0], blob_backed

    async def FunctionMap(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        ws = self._auth(stream)
        with self._lock:
            meta = self._func_meta.get(req.function_id)
            if meta is None or meta[0] != ws.name:
                raise GRPCError(Status.NOT_FOUND, f"Unknown function {req.function_id}")
            _, app_name, env_name, worker = meta
            if worker not in ws.apps.get((app_name, env_name), set()):
                raise GRPCError(
                    Status.NOT_FOUND,
                    f"Function {req.function_id} not deployed in {app_name}/{env_name}",
                )
            self.submit_attempts.append((ws.name, worker, len(req.pipelined_inputs)))

        if ws.submit_error is not None:
            raise GRPCError(*ws.submit_error)

        meta = stream.metadata or {}
        idem_key = str(meta.get("x-idempotency-key", ""))
        existing_id: str | None = None
        if idem_key:
            with self._lock:
                existing_id = self._idempotency.get((ws.name, idem_key))

        if existing_id is not None:
            call_id = existing_id
            pipelined_out = (
                [
                    api_pb2.FunctionPutInputsResponseItem(
                        idx=req.pipelined_inputs[0].idx, input_id=f"in-{call_id}"
                    )
                ]
                if req.pipelined_inputs
                else []
            )
            if ws.accept_then_drop:
                raise GRPCError(Status.UNAVAILABLE, "connection lost after acceptance")
            await stream.send_message(
                api_pb2.FunctionMapResponse(
                    function_call_id=call_id,
                    pipelined_inputs=pipelined_out,
                )
            )
            return

        with self._lock:
            self._seq += 1
            call_id = f"fc-{self._seq}"
            if idem_key:
                self._idempotency[(ws.name, idem_key)] = call_id

        pipelined_out: list[api_pb2.FunctionPutInputsResponseItem] = []
        if req.pipelined_inputs:
            item = req.pipelined_inputs[0]
            method, unit_dict, blob_backed = self._decode_input(item)
            data = unit_dict["data"]
            lang = unit_dict["lang"]
            assert isinstance(data, bytes) and isinstance(lang, str)
            record = CallRecord(
                call_id=call_id,
                workspace=ws.name,
                app_name=app_name,
                worker=worker,
                method=method,
                lang=lang,
                data=data,
                sha256=hashlib.sha256(data).hexdigest(),
                blob_backed=blob_backed,
            )
            with self._lock:
                self.calls[call_id] = record
                self.accepted.append(record)
            if self.submit_hook is not None:
                self.submit_hook(ws, record)
            if self.on_submit is not None:
                self.on_submit(record)
            pipelined_out.append(
                api_pb2.FunctionPutInputsResponseItem(
                    idx=item.idx, input_id=f"in-{call_id}"
                )
            )
            if ws.accept_then_drop:
                raise GRPCError(Status.UNAVAILABLE, "connection lost after acceptance")
        else:
            with self._lock:
                self.calls[call_id] = CallRecord(
                    call_id=call_id,
                    workspace=ws.name,
                    app_name=app_name,
                    worker=worker,
                    method="recognize",
                    lang="auto",
                    data=b"",
                    sha256="",
                    blob_backed=False,
                    status="mapped",
                )

        await stream.send_message(
            api_pb2.FunctionMapResponse(
                function_call_id=call_id,
                pipelined_inputs=pipelined_out,
            )
        )

    async def FunctionPutInputs(self, stream: Stream[Any, Any]) -> None:
        req = await stream.recv_message()
        assert req is not None
        ws = self._auth(stream)
        with self._lock:
            existing = self.calls.get(req.function_call_id)
        if existing is None or existing.workspace != ws.name:
            raise GRPCError(Status.NOT_FOUND, f"Unknown call {req.function_call_id}")
        item = req.inputs[0]
        method, unit_dict, blob_backed = self._decode_input(item)
        data = unit_dict["data"]
        lang = unit_dict["lang"]
        record = CallRecord(
            call_id=existing.call_id,
            workspace=ws.name,
            app_name=existing.app_name,
            worker=existing.worker,
            method=method,
            lang=lang,
            data=data,
            sha256=hashlib.sha256(data).hexdigest(),
            blob_backed=blob_backed,
        )
        with self._lock:
            self.calls[existing.call_id] = record
            self.accepted.append(record)
        if self.submit_hook is not None:
            self.submit_hook(ws, record)
        if self.on_submit is not None:
            self.on_submit(record)
        if ws.accept_then_drop:
            raise GRPCError(Status.UNAVAILABLE, "connection lost after acceptance")
        await stream.send_message(
            api_pb2.FunctionPutInputsResponse(
                inputs=[
                    api_pb2.FunctionPutInputsResponseItem(
                        idx=item.idx, input_id=f"in-{existing.call_id}"
                    )
                ]
            )
        )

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
        with self._lock:
            record.fetches += 1
        if self.on_fetch is not None:
            self.on_fetch(record)
        gate = self.fetch_gate_events.get(record.call_id)
        if gate is not None:
            await asyncio.to_thread(gate.wait, 30.0)
        if record.fetch_error is not None:
            raise GRPCError(*record.fetch_error)
        if record.generic_result is not None:
            result = record.generic_result
        else:
            reply = record.reply if record.reply is not None else self.handler(record)
            record.reply = reply
            payload = serialize(reply)
            if len(payload) > self.blob_threshold and self.blobs.base_url is not None:
                with self._lock:
                    self._blob_seq += 1
                    blob_id = f"bl-out-{self._blob_seq}"
                    self.blobs.blobs[blob_id] = payload
                result = api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS,
                    data_blob_id=blob_id,
                )
            else:
                result = api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS,
                    data=payload,
                )
        await stream.send_message(
            api_pb2.FunctionGetOutputsResponse(
                idxs=[0],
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
        *,
        blob_threshold: int | None = None,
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
                adjustments={
                    "Credits": "-2.00000000",
                    "Free Storage": "0",
                    "Plan Cost": "0",
                },
            ),
        ]
        self._blob_threshold = blob_threshold
        self._specs = specs
        self.service: FakeModalService
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: Server | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None

    def write_modal_toml(
        self, home: Path, profiles: dict[str, WorkspaceSpec] | None = None
    ) -> Path:
        mapping = profiles or {
            "primary" if w.name == "owner" else w.name: w for w in self._specs
        }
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

        toml = self.write_modal_toml(home)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("MODAL_SERVER_URL", self.server_url)
        monkeypatch.setattr(modal.config, "user_config_path", str(toml))
        return toml

    def set_credit(self, workspace: str, remaining: Decimal) -> None:
        used = remaining - Decimal(30)
        self.service.workspaces[workspace].adjustments["Credits"] = f"{used:.8f}"

    def start(self) -> Self:
        self.blobs.start()
        self.service = FakeModalService(
            self._specs, self.blobs, blob_threshold=self._blob_threshold
        )

        def runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self.service.loop = loop
            server = Server([self.service])
            self._server = server
            try:
                loop.run_until_complete(server.start(path=str(self.socket_path)))
            except BaseException as exc:
                self._error = exc
                loop.close()
                raise
            finally:
                self._ready.set()
            try:
                loop.run_forever()
            finally:
                server.close()
                loop.run_until_complete(server.wait_closed())
                loop.close()

        self._thread = threading.Thread(target=runner, daemon=True)
        self._thread.start()
        assert self._ready.wait(timeout=10), "FakeModalServer failed to start"
        if self._error is not None:
            raise self._error
        return self

    def stop(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None
        self.blobs.stop()
        self.socket_path.unlink(missing_ok=True)

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()

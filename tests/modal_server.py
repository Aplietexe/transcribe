"""A stand-in for Modal. The real library of Modal talks to it, over a socket."""

import asyncio
import hashlib
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

from google.protobuf.empty_pb2 import Empty
from grpclib.const import Cardinality, Handler, Status
from grpclib.exceptions import GRPCError
from grpclib.server import Server, Stream
from modal._serialization import deserialize, serialize
from modal_proto import api_pb2 as api

from tests import marks

LARGE = 8192  # Bytes. Larger units travel as a file, like at Modal.


@dataclass
class Workspace:
    name: str
    credit: float = 25.19
    charge: str = "0E-8"
    refuses: bool = False
    down: bool = False
    belongs_to: str = ""


@dataclass
class Call:
    workspace: str
    worker: str
    unit: dict
    accepted: float = field(default_factory=time.monotonic)


class ModalServer:
    def __init__(self, folder: Path, names: tuple[str, ...] = ("one", "two")):
        self.socket = folder / "modal.sock"
        self.workspaces = {name: Workspace(name) for name in names}
        self.model: Callable[[Call], dict | Exception] = lambda call: marks.read(
            call.unit
        )
        self.seconds = 0.0  # How long the work takes.
        self.forgets = False  # Whether finished work is gone.
        self.breaks = False  # Whether the connection will break, full of pages.
        self.calls: list[Call] = []
        self.requests: list[tuple[str, str]] = []  # Who asked for what.
        self.files: dict[str, bytes] = {}
        self.pages: dict[str, bytes] = {}
        self.ready: Future[asyncio.AbstractEventLoop] = Future()

    # What Modal answers.

    async def WorkspaceNameLookup(self, account: Workspace, request) -> Any:
        name = account.belongs_to or account.name
        return api.WorkspaceNameLookupResponse(workspace_name=name, username=name)

    async def WorkspaceBillingSummary(self, account: Workspace, request) -> Any:
        used = f"{30 - account.credit:.8f}"
        return api.WorkspaceBillingSummaryResponse(
            metered_cost=used,
            billed_cost=account.charge,
            adjustments={"Credits": f"-{used}", "Free Storage": "0", "Plan Cost": "0"},
            start_timestamp=request.start_timestamp,
            end_timestamp=request.start_timestamp,
        )

    async def ClassGet(self, account: Workspace, request) -> Any:
        return api.ClassGetResponse(class_id=f"cs-{request.object_tag}")

    async def FunctionGet(self, account: Workspace, request) -> Any:
        about: dict[str, Any] = {
            "function_name": request.object_tag,
            "function_type": api.Function.FUNCTION_TYPE_FUNCTION,
            "max_object_size_bytes": LARGE,
            "max_async_object_size_bytes": LARGE,
            "supported_input_formats": [api.DATA_FORMAT_PICKLE],
            "supported_output_formats": [api.DATA_FORMAT_PICKLE],
        }
        methods = {
            name: api.FunctionHandleMetadata(
                is_method=True, use_method_name=name, **about
            )
            for name in ("recognize", "start")
        }
        ranked = api.FunctionData.RankedFunction(function=api.Function())
        return api.FunctionGetResponse(
            function=api.FunctionData(ranked_functions=[ranked]),
            function_id=f"fu-{request.object_tag.removesuffix('.*')}",
            handle_metadata=api.FunctionHandleMetadata(
                method_handle_metadata=methods, **about
            ),
        )

    async def DictGetOrCreate(self, account: Workspace, request) -> Any:
        return api.DictGetOrCreateResponse(dict_id=f"di-{account.name}")

    async def DictUpdate(self, account: Workspace, request) -> Any:
        for entry in request.updates:
            page = deserialize(entry.key, None)
            self.pages[page] = deserialize(entry.value, None)
        return api.DictUpdateResponse(created=True)

    async def BlobCreate(self, account: Workspace, request) -> Any:
        name = f"bl-{len(self.files)}-{time.monotonic_ns()}"
        urls = api.UploadUrlList(items=[f"{self.web}/{name}"])
        return api.BlobCreateResponse(blob_ids=[name], upload_urls=urls)

    async def FunctionMap(self, account: Workspace, request) -> Any:
        (item,) = request.pipelined_inputs
        given = item.input.args or self.files[item.input.args_blob_id]
        worker = request.function_id.removeprefix("fu-")
        match deserialize(given, None)[0]:
            case (_, page):
                unit = {"data": self.pages[page], "lang": None}
                self.calls.append(Call(account.name, worker, unit))
            case (unit,):
                self.calls.append(Call(account.name, worker, unit))
        number = f"fc-{len(self.calls)}"
        done = api.FunctionPutInputsResponseItem(idx=item.idx, input_id=f"in-{number}")
        return api.FunctionMapResponse(function_call_id=number, pipelined_inputs=[done])

    async def FunctionGetOutputs(self, account: Workspace, request) -> Any:
        call = self.calls[int(request.function_call_id.removeprefix("fc-")) - 1]
        if self.forgets:
            await asyncio.sleep(request.timeout)
            return api.FunctionGetOutputsResponse()
        # Like Modal, wait no longer than asked and then say that the work still runs.
        left = call.accepted + self.seconds - time.monotonic()
        await asyncio.sleep(max(0, min(left, request.timeout)))
        if left > request.timeout:
            return api.FunctionGetOutputsResponse(num_unfinished_inputs=1)
        status = api.GenericResult.GENERIC_STATUS_SUCCESS
        reply = self.model(call)
        if isinstance(reply, Exception):
            status = api.GenericResult.GENERIC_STATUS_FAILURE
        output = api.FunctionGetOutputsItem(
            data_format=api.DATA_FORMAT_PICKLE,
            result=api.GenericResult(status=status, data=serialize(reply)),
        )
        return api.FunctionGetOutputsResponse(outputs=[output])

    # How the library reaches it.

    def handler(self, name: str) -> Handler:
        async def answer(stream: Stream[Any, Any]) -> None:
            request = await stream.recv_message()
            login = str((stream.metadata or {}).get("x-modal-token-id"))
            account = self.workspaces[login]
            self.requests.append((account.name, name))
            if account.refuses:
                raise GRPCError(Status.UNAUTHENTICATED, "wrong token")
            if account.down:
                raise GRPCError(Status.UNAVAILABLE, "no answer")
            reply = await getattr(self, name)(account, request)
            if self.breaks and name == "DictUpdate":
                self.breaks = False
                line = stream._stream._transport
                line.pause_reading()
                await asyncio.sleep(0.3)  # The next pages fill it meanwhile.
                asyncio.get_running_loop().call_later(0.3, line.abort)
            await stream.send_message(reply)

        given = getattr(api, f"{name}Request", Empty)
        return Handler(
            answer, Cardinality.UNARY_UNARY, given, getattr(api, f"{name}Response")
        )

    def __mapping__(self) -> dict[str, Handler]:
        names = "WorkspaceNameLookup WorkspaceBillingSummary ClassGet FunctionGet"
        names += " DictGetOrCreate DictUpdate BlobCreate FunctionMap FunctionGetOutputs"
        return {
            f"/modal.client.ModalClient/{name}": self.handler(name)
            for name in names.split()
        }

    async def serve(self) -> None:
        server = Server([self])
        await server.start(path=str(self.socket))
        self.stop = asyncio.Event()
        self.ready.set_result(asyncio.get_running_loop())
        await self.stop.wait()
        server.close()

    def __enter__(self) -> Self:
        files = self.files

        class Web(BaseHTTPRequestHandler):
            def do_PUT(self) -> None:
                size = int(self.headers["Content-Length"])
                body = self.rfile.read(size)
                files[self.path.strip("/")] = body
                self.send_response(200)
                self.send_header("ETag", hashlib.md5(body).hexdigest())
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Web)
        self.web = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.thread = threading.Thread(target=asyncio.run, args=(self.serve(),))
        self.thread.start()
        self.loop = self.ready.result()
        return self

    def __exit__(self, *_: object) -> None:
        self.loop.call_soon_threadsafe(self.stop.set)
        self.thread.join()
        self.http.shutdown()
        self.http.server_close()

    def set_up(self, home: Path) -> dict[str, str]:
        """Log a home folder in to every workspace, and return what the environment needs."""
        logins, listed = "", ""
        for name in self.workspaces:
            logins += f'[login-{name}]\ntoken_id = "{name}"\ntoken_secret = "s"\n'
            listed += f'[[workspace]]\nprofile = "login-{name}"\nname = "{name}"\n'
        (home / ".modal.toml").write_text(logins + "[any]\nactive = true\n")
        (home / ".modal.toml").chmod(0o600)
        config = home / ".config/transcribe/config.toml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(listed)
        return {"HOME": str(home), "MODAL_SERVER_URL": f"unix://{self.socket}"}

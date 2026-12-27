import io
import struct
from typing import IO, Annotated, Any, Literal

import pydantic_core
from pydantic import Discriminator, Field, Tag, TypeAdapter, ValidationError

from .model import (
    ExactProtocol,
    ExitCode,
    Failure,
    Record,
    Result,
    Speech,
    speech_to_raw_dict,
    validate_speech_payload,
    validation_error,
)

MAGIC = b"TR01"
MAX_MEDIA = 1024**3
_INIT_READ_CHUNK = 65536
_MAX_READ_CHUNK = 1024 * 1024
_SEND_COALESCE_LIMIT = 65536


class Hello(Record):
    kind: Literal["hello"] = "hello"
    protocol: ExactProtocol = 1
    version: str
    cache_root: str
    config_path: str


class Need(Record):
    page: int = Field(gt=0)
    kind: Literal["need"] = "need"


class Done(Record):
    page: int = Field(gt=0)
    result: Result

    def model_dump_json(self, **kwargs: Any) -> str:
        if not kwargs and isinstance(self.result, Speech):
            raw = speech_to_raw_dict(self.result)
            if raw is not None:
                return pydantic_core.to_json(
                    {"page": self.page, "result": raw}
                ).decode()
        return super().model_dump_json(**kwargs)


class Error(Record):
    message: str
    code: ExitCode


def _message_tag(value: Any) -> str | None:
    if isinstance(value, Done):
        return "done"
    if isinstance(value, Need):
        return "need"
    if isinstance(value, Error):
        return "error"
    if isinstance(value, dict):
        if "result" in value:
            return "done"
        if "message" in value or "code" in value:
            return "error"
        if "page" in value or "kind" in value:
            return "need"
    return None


type Message = Annotated[
    Annotated[Need, Tag("need")]
    | Annotated[Done, Tag("done")]
    | Annotated[Error, Tag("error")],
    Discriminator(_message_tag),
]

_message_adapter: TypeAdapter[Message] = TypeAdapter(Message)


class _MessageAdapter:
    def validate_json(self, data: str | bytes | bytearray) -> Message:
        try:
            obj = pydantic_core.from_json(data, allow_inf_nan=False)
        except ValueError:
            return _message_adapter.validate_json(data)
        if type(obj) is dict and len(obj) == 2 and "result" in obj and "page" in obj:
            page = obj["page"]
            res = obj["result"]
            if (
                type(page) is int
                and page > 0
                and type(res) is dict
                and "segments" in res
            ):
                try:
                    speech = validate_speech_payload(res, copy=False)
                except ValueError as exc:
                    raise validation_error("Done", str(exc)) from exc
                return Done.model_construct(
                    _fields_set={"page", "result"},
                    page=page,
                    result=speech,
                )
        return _message_adapter.validate_python(obj)

    def validate_python(self, obj: Any) -> Message:
        return _message_adapter.validate_python(obj)

    def dump_json(self, value: Message) -> bytes:
        if isinstance(value, Done) and isinstance(value.result, Speech):
            raw = speech_to_raw_dict(value.result)
            if raw is not None:
                return pydantic_core.to_json({"page": value.page, "result": raw})
        return _message_adapter.dump_json(value)

    def dump_python(self, value: Message, **kwargs: Any) -> Any:
        return _message_adapter.dump_python(value, **kwargs)


message = _MessageAdapter()


def read_exact(stream: IO[bytes], size: int) -> bytes:
    if size <= 0:
        return b""
    readinto = getattr(stream, "readinto", None)
    if not callable(readinto):
        chunks: list[bytes] = []
        remaining = size
        while remaining > 0:
            chunk = stream.read(min(remaining, _MAX_READ_CHUNK))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        if not chunks:
            return b""
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    cap = min(size, _INIT_READ_CHUNK)
    buf = bytearray(cap)
    view = memoryview(buf)
    out: io.BytesIO | None = None
    remaining = size
    while remaining > 0:
        want = min(remaining, cap)
        filled = 0
        while filled < want:
            n = readinto(view[filled:want])
            if not n:
                break
            filled += int(n)
        if filled == 0:
            break
        if (filled == size or filled < want) and out is None:
            return bytes(view[:filled])
        if out is None:
            out = io.BytesIO()
        out.write(view[:filled])
        remaining -= filled
        if filled < want:
            break
        if remaining > 0 and cap < _MAX_READ_CHUNK:
            cap = min(remaining, cap * 2, _MAX_READ_CHUNK)
            buf = bytearray(cap)
            view = memoryview(buf)
    return b"" if out is None else out.getvalue()


def _write_all(stream: IO[bytes], data: bytes) -> None:
    written = stream.write(data)
    if written is None or written == len(data):
        return
    if written == 0:
        raise BrokenPipeError("short write on stream")
    view = memoryview(data)
    total = written
    while total < len(view):
        n = stream.write(view[total:])
        if n is None:
            return
        if n == 0:
            raise BrokenPipeError("short write on stream")
        total += n


def decode_banner(data: bytes) -> str:
    if len(data) >= 4 and data[1::2].count(0) >= len(data) // 4:
        text = data.decode("utf-16-le", errors="replace")
    else:
        text = data.decode("utf-8", errors="replace")
    cleaned = " ".join(text.replace("\x00", "").split())
    return cleaned[:200]


def send_hello(stream: IO[bytes], hello: Hello) -> None:
    payload = hello.model_dump_json().encode()
    _write_all(stream, MAGIC + struct.pack(">I", len(payload)) + payload)
    stream.flush()


def receive_hello(stream: IO[bytes]) -> Hello:
    head = read_exact(stream, len(MAGIC))
    if not head:
        raise Failure("WSL helper closed before handshake", 75)
    if head != MAGIC:
        extra = stream.read(512) or b""
        snippet = decode_banner(head + extra)
        detail = f": {snippet}" if snippet else ""
        raise Failure(
            f"WSL helper unavailable or emitted unexpected output{detail}", 75
        )
    raw = receive(stream, 65536)
    try:
        return Hello.model_validate_json(raw)
    except ValidationError as exc:
        raise Failure(
            "WSL helper protocol mismatch, update client and helper", 75
        ) from exc


def send(stream: IO[bytes], data: bytes) -> None:
    header = struct.pack(">I", len(data))
    if len(data) <= _SEND_COALESCE_LIMIT:
        _write_all(stream, header + data)
    else:
        _write_all(stream, header)
        _write_all(stream, data)
    stream.flush()


def receive(stream: IO[bytes], limit: int = 64 * 1024**2) -> bytes:
    head = read_exact(stream, 4)
    if len(head) != 4:
        raise Failure("helper connection closed", 75)
    (size,) = struct.unpack(">I", head)
    if size > limit:
        raise Failure("frame exceeds size limit")
    data = read_exact(stream, size)
    if len(data) != size:
        raise Failure("interrupted transfer", 75)
    return data

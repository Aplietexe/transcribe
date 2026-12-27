import struct
from collections.abc import Iterable
from io import BufferedReader, BytesIO
from typing import IO, Literal, NamedTuple

from pydantic import Field, TypeAdapter, ValidationError

from .model import ExactProtocol, ExitCode, Failure, Record, Result

MAGIC = b"TR01"
MAX_MEDIA = 1024**3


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


class Error(Record):
    message: str
    code: ExitCode


message = TypeAdapter(Need | Done | Error)


def read_exact(stream: IO[bytes], size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def decode_banner(data: bytes) -> str:
    if len(data) >= 4 and data[1::2].count(0) >= len(data) // 4:
        text = data.decode("utf-16-le", errors="replace")
    else:
        text = data.decode("utf-8", errors="replace")
    cleaned = " ".join(text.replace("\x00", "").split())
    return cleaned[:200]


def send_hello(stream: IO[bytes], hello: Hello) -> None:
    stream.write(MAGIC)
    send(stream, hello.model_dump_json().encode())


def receive_hello(stream: IO[bytes]) -> Hello:
    head = b""
    while head != MAGIC:
        # Even peek() can block once the host is waiting for our request.
        pending = stream.peek(1) if isinstance(stream, BufferedReader) else b""
        size = min(len(pending), len(MAGIC) - len(head)) if pending else 1
        chunk = stream.read(size)
        if not chunk:
            break
        head += chunk
        if not MAGIC.startswith(head):
            if isinstance(stream, BytesIO):
                head += stream.read(512)
            else:
                head += pending[len(chunk) : 512]
            break
    if not head:
        raise Failure("WSL helper closed before handshake", 75)
    if head != MAGIC:
        snippet = decode_banner(head.partition(MAGIC)[0])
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


class Frame(NamedTuple):
    size: int
    chunks: Iterable[bytes]


def send(stream: IO[bytes], data: bytes | Frame) -> None:
    frame = Frame(len(data), (data,)) if isinstance(data, bytes) else data
    stream.write(struct.pack(">I", frame.size))
    for chunk in frame.chunks:
        stream.write(chunk)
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

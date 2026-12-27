import struct
import zlib
from typing import IO, Literal, NamedTuple

from pydantic import Field, TypeAdapter, ValidationError

from .model import (
    WIRE_PROTOCOL,
    ExitCode,
    Failure,
    Record,
    Result,
    WireProtocol,
)

MAGIC = b"TR01"
MAX_MEDIA = 1024**3
MAX_MESSAGE = 64 * 1024**2
PROTOCOL = WIRE_PROTOCOL
V2_CREDIT_WINDOW = 32
V2_ACK_BATCH = 4
V2_COMPRESS_THRESHOLD = 512
_SINGLE_WRITE_LIMIT = 65536
_V2_COMPRESSED_TAG = b"Z"
_V2_ACK_TAG = 0x41
_V2_MEDIA_TAG = 0x4D


class Hello(Record):
    kind: Literal["hello"] = "hello"
    protocol: WireProtocol = 1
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


class ClientAck(NamedTuple):
    count: int


class ClientMedia(NamedTuple):
    page: int
    data: bytes


type ClientFrame = ClientAck | ClientMedia
type HostMessage = Need | Done | Error

message: TypeAdapter[HostMessage] = TypeAdapter(Need | Done | Error)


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
    payload = hello.model_dump_json().encode()
    stream.write(MAGIC + struct.pack(">I", len(payload)) + payload)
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
    if len(data) <= _SINGLE_WRITE_LIMIT:
        stream.write(header + data)
    else:
        stream.write(header)
        stream.write(data)
    stream.flush()


def receive(stream: IO[bytes], limit: int = MAX_MESSAGE) -> bytes:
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


def encode_v2_json(raw: bytes) -> bytes:
    if len(raw) >= V2_COMPRESS_THRESHOLD:
        compressed = zlib.compress(raw, level=1)
        if len(compressed) + 1 < len(raw):
            return _V2_COMPRESSED_TAG + compressed
    return raw


def _decompress_bounded(data: bytes, limit: int) -> bytes:
    decomp = zlib.decompressobj()
    try:
        out = decomp.decompress(data, limit + 1)
        if len(out) > limit or decomp.unconsumed_tail:
            raise Failure("frame exceeds size limit")
        tail = decomp.flush()
    except zlib.error as exc:
        raise Failure("corrupt compressed frame", 75) from exc
    if len(out) + len(tail) > limit:
        raise Failure("frame exceeds size limit")
    if not decomp.eof or decomp.unused_data:
        raise Failure("corrupt compressed frame", 75)
    return out + tail


def decode_message(
    raw: bytes, *, protocol: int = 1, limit: int = MAX_MESSAGE
) -> HostMessage:
    if protocol == 2 and raw.startswith(_V2_COMPRESSED_TAG):
        raw = _decompress_bounded(raw[1:], limit)
    return message.validate_json(raw)


def send_v2_ack(stream: IO[bytes], count: int) -> None:
    if not 1 <= count <= V2_CREDIT_WINDOW:
        raise Failure("invalid acknowledgement")
    stream.write(struct.pack(">IBI", 5, _V2_ACK_TAG, count))
    stream.flush()


def send_v2_media(stream: IO[bytes], page: int, data: bytes) -> None:
    if page < 1:
        raise Failure("invalid media page")
    if not 0 < len(data) <= MAX_MEDIA:
        raise Failure("media payload is empty or exceeds 1 GiB", 2)
    header = struct.pack(">IBI", 5 + len(data), _V2_MEDIA_TAG, page)
    if len(data) <= _SINGLE_WRITE_LIMIT:
        stream.write(header + data)
    else:
        stream.write(header)
        stream.write(data)
    stream.flush()


def receive_v2_client_frame(stream: IO[bytes]) -> ClientFrame:
    head = read_exact(stream, 4)
    if len(head) != 4:
        raise Failure("helper connection closed", 75)
    (size,) = struct.unpack(">I", head)
    if size < 5:
        raise Failure("invalid client frame")
    if size > MAX_MEDIA + 5:
        raise Failure("frame exceeds size limit")
    tag_and_arg = read_exact(stream, 5)
    if len(tag_and_arg) != 5:
        raise Failure("interrupted transfer", 75)
    tag, arg = struct.unpack(">BI", tag_and_arg)
    if tag == _V2_ACK_TAG:
        if size != 5 or not 1 <= arg <= V2_CREDIT_WINDOW:
            raise Failure("invalid acknowledgement")
        return ClientAck(arg)
    if tag == _V2_MEDIA_TAG:
        if arg < 1:
            raise Failure("invalid media page")
        payload_size = size - 5
        data = read_exact(stream, payload_size)
        if len(data) != payload_size:
            raise Failure("interrupted transfer", 75)
        return ClientMedia(arg, data)
    raise Failure("invalid client frame")

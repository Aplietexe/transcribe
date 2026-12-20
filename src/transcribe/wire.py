import struct
from typing import IO, Literal

from pydantic import Field, TypeAdapter

from .model import Failure, Record, Result


class Need(Record):
    page: int = Field(gt=0)
    kind: Literal["need"] = "need"


class Done(Record):
    page: int = Field(gt=0)
    result: Result


class Error(Record):
    message: str
    code: Literal[1, 2, 75, 77]


message = TypeAdapter(Need | Done | Error)
MAX_MEDIA = 1024**3


def send(stream: IO[bytes], data: bytes) -> None:
    stream.write(struct.pack(">I", len(data)))
    stream.write(data)
    stream.flush()


def receive(stream: IO[bytes], limit: int = 64 * 1024**2) -> bytes:
    head = stream.read(4)
    if len(head) != 4:
        raise Failure("helper connection closed", 75)
    (size,) = struct.unpack(">I", head)
    if size > limit:
        raise Failure("frame exceeds size limit")
    data = stream.read(size)
    if len(data) != size:
        raise Failure("interrupted transfer", 75)
    return data

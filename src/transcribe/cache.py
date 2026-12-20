import asyncio
import fcntl
import os
import tempfile
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from .billing import NotSubmitted, Router
from .model import Digest, Failure, Layout, Record, Request, Result, Speech, Token


class Pending(Record):
    key: Digest
    workspace: Token
    call: Token | None = None


class Complete(Record):
    key: Digest
    result: Result


state = TypeAdapter(Pending | Complete)


def read(path: Path, key: str) -> Pending | Complete | None:
    try:
        entry = state.validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    except ValidationError as exc:
        raise Failure(f"invalid cache entry {key}, inspect before retrying") from exc
    if entry.key != key:
        raise Failure(f"cache key mismatch at {key}")
    return entry


def publish(path: Path, entry: Complete | Pending) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(entry.model_dump_json().encode())
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


@asynccontextmanager
async def claim(path: Path) -> AsyncGenerator[None]:
    with path.with_suffix(".lock").open("ab") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.1)
        yield


def validate(request: Request, result: Result) -> Result:
    if isinstance(result, Speech):
        if request.kind != "speech" or request.lang not in ("auto", result.language):
            raise Failure("unexpected speech result or language")
        if any(b.start < a.start for a, b in zip(result.segments, result.segments[1:])):
            raise Failure("speech segments are out of order")
    elif request.kind == "speech":
        raise Failure("expected speech result")
    return result


class Cache:
    def __init__(self, root: Path, router: Router):
        self.root = root
        self.router = router
        self.stopped: int | None = None

    async def recognize(
        self, request: Request, page: int, media: Callable[[int], Awaitable[bytes]]
    ) -> Result:
        key = request.key(page)
        folder = self.root / key[:2]
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        folder.mkdir(exist_ok=True, mode=0o700)
        path = folder / (key + ".json")
        if isinstance(hit := read(path, key), Complete):
            return validate(request, hit.result)
        async with claim(path):
            entry = read(path, key)
            if isinstance(entry, Complete):
                return validate(request, entry.result)
            if entry is None:
                if self.stopped:
                    raise Failure("submission stopped", self.stopped)
                try:
                    name, account = await self.router.choose(request)
                    data = await media(page)
                except Failure as exc:
                    self.stopped = exc.code
                    raise
                if self.stopped:
                    raise Failure("submission stopped", self.stopped)
                entry = Pending(key=key, workspace=name)
                publish(path, entry)
                try:
                    async with asyncio.timeout(300):
                        call = await account.submit(request, data)
                except NotSubmitted as exc:
                    self.stopped = exc.code
                    path.unlink()
                    raise
                except Exception as e:
                    self.stopped = 1
                    raise Failure(
                        f"submission uncertain for {key} on {name}, will not resubmit"
                    ) from e
                finally:
                    del data
                entry = Pending(key=key, workspace=name, call=call)
                publish(path, entry)
            else:
                if not entry.call:
                    raise Failure(
                        f"unresolved submission for {key} on {entry.workspace}, inspect before retrying"
                    )
                _, account = await self.router.choose(request, recover=entry.workspace)
            if not entry.call:
                raise Failure(f"missing provider call ID for {key}")
            try:
                raw = await account.fetch(entry.call)
            except Exception as e:
                raise Failure(
                    f"unable to retrieve {entry.call} on {entry.workspace}, rerun to resume"
                ) from e
            if isinstance(raw, dict) and isinstance(raw.get("error"), str):
                path.unlink()
                raise Failure(raw["error"][:300])
            try:
                result = (
                    Speech.model_validate(raw)
                    if request.kind == "speech"
                    else Layout.model_validate(raw)
                )
            except ValidationError as e:
                raise Failure(f"invalid worker result for {entry.call}") from e
            validate(request, result)
            publish(path, Complete(key=key, result=result))
            return result

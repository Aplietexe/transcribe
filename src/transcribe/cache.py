import asyncio
import fcntl
import os
import sys
import tempfile
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from .billing import Account, NotSubmitted, Router, TerminalFailure
from .model import Digest, Failure, Layout, Record, Request, Result, Speech, Token


class Pending(Record):
    key: Digest
    workspace: Token
    call: Token | None = None


class Complete(Record):
    key: Digest
    result: Result


class Failed(Record):
    key: Digest
    attempt: Token
    message: str
    code: int


type Entry = Pending | Complete | Failed
state = TypeAdapter(Entry)


def read(path: Path, key: str) -> Entry | None:
    try:
        entry = state.validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    except ValidationError as exc:
        raise Failure(f"invalid cache entry {key}, inspect before retrying") from exc
    if entry.key != key:
        raise Failure(f"cache key mismatch at {key}")
    return entry


def publish(path: Path, entry: Entry) -> None:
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


def record_failure(path: Path, key: str, exc: Failure) -> None:
    publish(path, Failed(key=key, attempt=uuid4().hex, message=str(exc), code=exc.code))


@asynccontextmanager
async def claim(
    path: Path, transfer: asyncio.Lock | None
) -> AsyncGenerator[AsyncExitStack]:
    reported = False
    with path.with_suffix(".lock").open("ab") as f:
        while True:
            async with AsyncExitStack() as turn:
                if transfer is not None:
                    await turn.enter_async_context(transfer)
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if not reported:
                        print(
                            "transcribe: waiting for another caller's result",
                            file=sys.stderr,
                        )
                        reported = True
                else:
                    yield turn
                    return
            await asyncio.sleep(0.1)


async def submit(
    path: Path, pending: Pending, account: Account, request: Request, data: bytes
) -> Pending:
    publish(path, pending)
    try:
        async with asyncio.timeout(300 + len(data) / 262144):
            call = await account.submit(request, data)
    except NotSubmitted as exc:
        record_failure(path, pending.key, exc)
        raise
    except Exception as exc:
        raise Failure(
            f"submission uncertain for {pending.key} on {pending.workspace}, will not resubmit"
        ) from exc
    entry = Pending(key=pending.key, workspace=pending.workspace, call=call)
    publish(path, entry)
    return entry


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
    def __init__(
        self, root: Path, router: Router, transfer: asyncio.Lock | None = None
    ):
        self.transfer = transfer
        self.root = root
        self.router = router
        self.stopped: Failure | None = None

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
        async with claim(path, self.transfer) as turn:
            entry = read(path, key)
            if isinstance(entry, Complete):
                return validate(request, entry.result)
            if isinstance(entry, Failed):
                if entry != hit:
                    raise Failure(entry.message, entry.code)
                entry = None
            if entry is None:
                if self.stopped:
                    raise self.stopped
                try:
                    name, account = await self.router.choose(request)
                    data = await media(page)
                    await turn.aclose()
                    if self.stopped:
                        raise self.stopped
                    pending = Pending(key=key, workspace=name)
                    saving = asyncio.create_task(
                        submit(path, pending, account, request, data)
                    )
                    del data
                    try:
                        entry = await asyncio.shield(saving)
                    except asyncio.CancelledError:
                        await asyncio.gather(saving, return_exceptions=True)
                        raise
                except Failure as exc:
                    if self.stopped is None:
                        self.stopped = Failure(
                            f"submission stopped by unit {page}: {exc}", exc.code
                        )
                    raise
            else:
                await turn.aclose()
                if not entry.call:
                    raise Failure(
                        f"unresolved submission for {key} on {entry.workspace}, inspect before retrying"
                    )
                _, account = await self.router.choose(request, recover=entry.workspace)
            if not entry.call:
                raise Failure(f"missing provider call ID for {key}")
            try:
                raw = await account.fetch(entry.call)
            except TerminalFailure as exc:
                record_failure(path, key, exc)
                raise
            except Exception as e:
                raise Failure(
                    f"unable to retrieve {entry.call} on {entry.workspace}, rerun to resume"
                ) from e
            if isinstance(raw, dict) and isinstance(raw.get("error"), str):
                rejected = Failure(raw["error"][:300])
                record_failure(path, key, rejected)
                raise rejected
            try:
                result = (
                    Speech.model_validate(raw)
                    if request.kind == "speech"
                    else Layout.model_validate(raw)
                )
                validate(request, result)
            except (ValidationError, Failure) as e:
                invalid = Failure(f"invalid worker result for {entry.call}")
                record_failure(path, key, invalid)
                raise invalid from e
            publish(path, Complete(key=key, result=result))
            return result

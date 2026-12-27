import asyncio
import fcntl
import hashlib
import os
import sys
import tempfile
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from .billing import NotSubmitted, Router, TerminalFailure
from .model import (
    APP,
    Digest,
    ExitCode,
    Failure,
    Layout,
    Provenance,
    Record,
    Request,
    Result,
    Speech,
    Token,
)
from .model import validate_result as validate


class Pending(Record):
    key: Digest
    workspace: Token
    call: Token | None = None
    payload: Digest | None = None


class Complete(Record):
    key: Digest
    result: Result


class Failed(Record):
    key: Digest
    attempt: Token
    message: str
    code: ExitCode


type Entry = Pending | Complete | Failed
state = TypeAdapter(Entry)


def read(path: Path, key: str) -> Entry | None:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    return decode(data, key)


def decode(data: bytes, key: str) -> Entry:
    try:
        entry = state.validate_json(data)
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
    publish(
        path,
        Failed(
            key=key,
            attempt=uuid4().hex,
            message=str(exc),
            code=exc.code,
        ),
    )


def hand_off_failure(current: Path, failure: Failed) -> None:
    # Callers that already saw this failure are waiting for the retry.
    for slot in current.parent.iterdir():
        if slot.name.startswith(f"{failure.key}.wait.") and slot != current:
            fd = os.open(slot, os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW)
            with os.fdopen(fd, "wb") as f:
                f.write(failure.model_dump_json().encode())
            slot.unlink()


@asynccontextmanager
async def claim(
    path: Path, slot: Path, transfer: asyncio.Lock | None
) -> AsyncGenerator[AsyncExitStack]:
    reported = False
    delay = 0.01
    flags = os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW
    with (
        path.with_suffix(".lock").open("ab") as f,
        os.fdopen(os.open(slot, flags, 0o600), "rb") as waiter,
    ):
        while True:
            async with AsyncExitStack() as turn:
                if transfer is not None:
                    await turn.enter_async_context(transfer)
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except BlockingIOError:
                    acquired = False
                # Only read after unlink. Later retries cannot overwrite this inode.
                if os.fstat(waiter.fileno()).st_nlink == 0 and (data := waiter.read()):
                    failure = decode(data, path.stem)
                    if not isinstance(failure, Failed):
                        raise Failure(f"invalid failure for {path.stem}")
                    raise Failure(failure.message, failure.code)
                if acquired:
                    yield turn
                    slot.unlink(missing_ok=True)
                    return
                if not reported:
                    print(
                        "transcribe: waiting for another caller's result",
                        file=sys.stderr,
                    )
                    reported = True
            await asyncio.sleep(delay)
            delay = min(delay * 2, 0.1)


async def submit(
    path: Path, pending: Pending, router: Router, request: Request, data: bytes
) -> Pending:
    publish(path, pending)
    try:
        async with asyncio.timeout(300 + len(data) / 262144):
            call = await router.submit(request, data)
    except NotSubmitted as exc:
        if router.stopped is None:
            router.stopped = Failure(str(exc), exc.code)
        record_failure(path, pending.key, exc)
        raise
    except Exception as exc:
        raise Failure(
            f"submission uncertain for {pending.key} on {pending.workspace}, will not resubmit"
        ) from exc
    entry = Pending(
        key=pending.key,
        workspace=pending.workspace,
        call=call,
        payload=pending.payload,
    )
    try:
        publish(path, entry)
    except OSError as exc:
        print(
            f"transcribe: accepted call {call} on {pending.workspace} could not be saved: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise Failure(
            f"unable to save receipt {call} for {pending.key} on {pending.workspace}"
        ) from exc
    return entry


def worker_result(request: Request, entry: Pending, raw: object) -> Result:
    if not isinstance(raw, dict):
        raise Failure(f"invalid worker result for {entry.call}")
    if isinstance(error := raw.get("error"), str):
        raise Failure(error[:300])
    body = dict(raw)
    meta = body.pop("provenance", None)
    try:
        provenance = Provenance.model_validate(meta)
    except ValidationError as exc:
        raise Failure(
            f"worker response missing valid provenance for {entry.call}, redeploy workers",
            75,
        ) from exc
    if (
        provenance.app != APP
        or provenance.settings != request.settings
        or provenance.revision != request.revision
        or (entry.payload is not None and provenance.sha256 != entry.payload)
    ):
        raise Failure(
            f"deployed worker build or payload mismatch for {entry.call}, redeploy workers",
            75,
        )
    try:
        result = (
            Speech.model_validate(body)
            if request.kind == "speech"
            else Layout.model_validate(body)
        )
        return validate(request, result)
    except (ValidationError, Failure) as exc:
        raise Failure(f"invalid worker result for {entry.call}") from exc


class Cache:
    def __init__(
        self, root: Path, router: Router, transfer: asyncio.Lock | None = None
    ):
        self.transfer = transfer
        self.root = root
        self.router = router

    async def recognize(
        self, request: Request, page: int, media: Callable[[int], Awaitable[bytes]]
    ) -> Result:
        key = request.key(page)
        folder = self.root / key[:2]
        path = folder / (key + ".json")
        if isinstance(hit := read(path, key), Complete):
            return validate(request, hit.result)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        folder.mkdir(exist_ok=True, mode=0o700)
        generation = f"after-{hit.attempt}" if isinstance(hit, Failed) else "pending"
        slot = path.with_suffix(f".wait.{generation}")
        async with claim(path, slot, self.transfer) as turn:
            entry = read(path, key)
            if isinstance(entry, Complete):
                return validate(request, entry.result)
            if isinstance(entry, Failed):
                if entry != hit:
                    raise Failure(entry.message, entry.code)
                entry = None
            if entry is None:
                if isinstance(hit, Failed):
                    hand_off_failure(slot, hit)
                if self.router.stopped:
                    raise self.router.stopped
                try:
                    name, account = await self.router.choose(request)
                    data = await media(page)
                    await turn.aclose()
                    if self.router.stopped:
                        raise self.router.stopped
                    pending = Pending(
                        key=key,
                        workspace=name,
                        payload=hashlib.sha256(data).hexdigest(),
                    )
                    saving = asyncio.create_task(
                        submit(path, pending, self.router, request, data)
                    )
                    del data
                    try:
                        entry = await asyncio.shield(saving)
                    except asyncio.CancelledError:
                        drain = asyncio.gather(saving, return_exceptions=True)
                        while not drain.done():
                            with suppress(asyncio.CancelledError):
                                await asyncio.shield(drain)
                        raise
                except Failure as exc:
                    if self.router.stopped is None:
                        self.router.stopped = Failure(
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
            try:
                result = worker_result(request, entry, raw)
            except Failure as exc:
                record_failure(path, key, exc)
                raise
            publish(path, Complete(key=key, result=result))
            return result

import asyncio
import fcntl
import hashlib
import os
import re
import sys
import tempfile
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

import pydantic_core
from pydantic import Discriminator, Tag, TypeAdapter, ValidationError

from .billing import Account, NotSubmitted, Router, TerminalFailure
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
    speech_to_raw_dict,
    validate_result,
    validate_speech_payload,
    validation_error,
)

_DIGEST_RE = re.compile(r"[a-f0-9]{64}")


class Pending(Record):
    key: Digest
    workspace: Token
    call: Token | None = None
    payload: Digest | None = None


class Complete(Record):
    key: Digest
    result: Result

    def model_dump_json(self, **kwargs: Any) -> str:
        if not kwargs and isinstance(self.result, Speech):
            raw = speech_to_raw_dict(self.result)
            if raw is not None:
                return pydantic_core.to_json({"key": self.key, "result": raw}).decode()
        return super().model_dump_json(**kwargs)


class Failed(Record):
    key: Digest
    attempt: Token
    message: str
    code: ExitCode


def _entry_tag(value: Any) -> str | None:
    if isinstance(value, Complete):
        return "complete"
    if isinstance(value, Pending):
        return "pending"
    if isinstance(value, Failed):
        return "failed"
    if isinstance(value, dict):
        if "result" in value:
            return "complete"
        if "workspace" in value:
            return "pending"
        if "attempt" in value or "message" in value or "code" in value:
            return "failed"
    return None


type Entry = Annotated[
    Annotated[Pending, Tag("pending")]
    | Annotated[Complete, Tag("complete")]
    | Annotated[Failed, Tag("failed")],
    Discriminator(_entry_tag),
]

_state_adapter: TypeAdapter[Entry] = TypeAdapter(Entry)


class _EntryAdapter:
    def validate_json(self, data: str | bytes | bytearray) -> Entry:
        try:
            obj = pydantic_core.from_json(data, allow_inf_nan=False)
        except ValueError:
            return _state_adapter.validate_json(data)
        if type(obj) is dict and len(obj) == 2 and "key" in obj and "result" in obj:
            entry_key = obj["key"]
            res = obj["result"]
            if (
                type(entry_key) is str
                and _DIGEST_RE.fullmatch(entry_key) is not None
                and type(res) is dict
                and "segments" in res
            ):
                try:
                    speech = validate_speech_payload(res, copy=False)
                except ValueError as exc:
                    raise validation_error("Complete", str(exc)) from exc
                return Complete.model_construct(
                    _fields_set={"key", "result"},
                    key=entry_key,
                    result=speech,
                )
        return _state_adapter.validate_python(obj)

    def validate_python(self, obj: Any) -> Entry:
        return _state_adapter.validate_python(obj)

    def dump_json(self, value: Entry) -> bytes:
        if isinstance(value, Complete) and isinstance(value.result, Speech):
            raw = speech_to_raw_dict(value.result)
            if raw is not None:
                return pydantic_core.to_json({"key": value.key, "result": raw})
        return _state_adapter.dump_json(value)

    def dump_python(self, value: Entry, **kwargs: Any) -> Any:
        return _state_adapter.dump_python(value, **kwargs)


state = _EntryAdapter()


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


def _safe_code(code: int) -> Literal[1, 2, 75, 77]:
    if code in (1, 2, 75, 77):
        return code
    return 1


def record_failure(path: Path, key: str, exc: Failure) -> None:
    publish(
        path,
        Failed(
            key=key,
            attempt=uuid4().hex,
            message=str(exc),
            code=_safe_code(exc.code),
        ),
    )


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


def validate(request: Request, result: Result) -> Result:
    return validate_result(request, result)


def _check_provenance(
    request: Request, entry: Pending, raw: dict[object, object]
) -> dict[object, object]:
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
    return body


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
                    pending = Pending(
                        key=key,
                        workspace=name,
                        payload=hashlib.sha256(data).hexdigest(),
                    )
                    saving = asyncio.create_task(
                        submit(path, pending, account, request, data)
                    )
                    del data
                    try:
                        entry = await asyncio.shield(saving)
                    except asyncio.CancelledError:
                        while not saving.done():
                            try:
                                await asyncio.gather(saving, return_exceptions=True)
                            except asyncio.CancelledError:
                                pass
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
            if not isinstance(raw, dict):
                invalid = Failure(f"invalid worker result for {entry.call}")
                record_failure(path, key, invalid)
                raise invalid
            try:
                body = _check_provenance(request, entry, raw)
            except Failure as mismatch:
                record_failure(path, key, mismatch)
                raise
            try:
                result = (
                    Speech.model_validate(body)
                    if request.kind == "speech"
                    else Layout.model_validate(body)
                )
                validate(request, result)
            except (ValidationError, Failure) as e:
                invalid = Failure(f"invalid worker result for {entry.call}")
                record_failure(path, key, invalid)
                raise invalid from e
            publish(path, Complete(key=key, result=result))
            return result

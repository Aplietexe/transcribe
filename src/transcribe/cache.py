import asyncio
import ctypes
import fcntl
import hashlib
import os
import struct
import sys
import tempfile
import weakref
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, suppress
from pathlib import Path
from typing import IO, Literal, Self
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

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
    validate_result,
)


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


_IN_CLOSE_WRITE = 0x00000008
_IN_UNMOUNT = 0x00002000
_IN_Q_OVERFLOW = 0x00004000
_IN_IGNORED = 0x00008000
_INOTIFY_HEADER = struct.Struct("=iIII")
_INOTIFY_SAFETY_TIMEOUT = 1.0
_FALLBACK_INITIAL_DELAY = 0.005
_FALLBACK_MAX_DELAY = 0.1

_LIBC: ctypes.CDLL | None = None
_LIBC_LOADED = False


def _load_inotify() -> ctypes.CDLL | None:
    global _LIBC, _LIBC_LOADED
    if sys.platform != "linux":
        return None
    if not _LIBC_LOADED:
        _LIBC_LOADED = True
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.inotify_init1.argtypes = [ctypes.c_int]
            libc.inotify_init1.restype = ctypes.c_int
            libc.inotify_add_watch.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            libc.inotify_add_watch.restype = ctypes.c_int
            libc.inotify_rm_watch.argtypes = [ctypes.c_int, ctypes.c_int]
            libc.inotify_rm_watch.restype = ctypes.c_int
            _LIBC = libc
        except (AttributeError, OSError):
            _LIBC = None
    return _LIBC


def _close_fd(fd: int) -> None:
    with suppress(OSError):
        os.close(fd)


async def _fallback_sleep(attempt: int) -> None:
    delay = min(_FALLBACK_INITIAL_DELAY * (1 << min(attempt, 6)), _FALLBACK_MAX_DELAY)
    await asyncio.sleep(delay)


class _LockWatcher:
    """Shared per-Cache Linux inotify watcher with safe exponential-backoff fallback."""

    def __init__(self) -> None:
        self._libc: ctypes.CDLL | None = None
        self._fd: int = -1
        self._loop: asyncio.AbstractEventLoop | None = None
        self._waiters: dict[int, set[asyncio.Event]] = {}
        self._finalizer: weakref.finalize | None = None

    def _ensure_fd(self) -> int:
        if self._fd >= 0:
            return self._fd
        libc = _load_inotify()
        if libc is None:
            return -1
        flags = getattr(os, "O_NONBLOCK", 0x800) | getattr(os, "O_CLOEXEC", 0x80000)
        fd = int(libc.inotify_init1(flags))
        if fd < 0:
            return -1
        self._libc = libc
        self._fd = fd
        self._finalizer = weakref.finalize(self, _close_fd, fd)
        return fd

    def _attach_reader(self, loop: asyncio.AbstractEventLoop, fd: int) -> None:
        if self._loop is loop:
            return
        if self._loop is not None:
            self._detach_reader(fd)
        loop.add_reader(fd, self._on_readable)
        self._loop = loop

    def _detach_reader(self, fd: int) -> None:
        loop = self._loop
        self._loop = None
        if loop is not None and not loop.is_closed():
            with suppress(OSError, RuntimeError, ValueError):
                loop.remove_reader(fd)

    def _on_readable(self) -> None:
        fd = self._fd
        if fd < 0:
            return
        header_size = _INOTIFY_HEADER.size
        while True:
            try:
                buf = os.read(fd, 4096)
            except BlockingIOError:
                return
            except OSError:
                self.close()
                return
            if not buf:
                return
            offset = 0
            end = len(buf)
            while offset + header_size <= end:
                wd, mask, _cookie, name_len = _INOTIFY_HEADER.unpack_from(buf, offset)
                offset += header_size + name_len
                if mask & _IN_Q_OVERFLOW:
                    for events in self._waiters.values():
                        for ev in events:
                            ev.set()
                elif mask & (_IN_CLOSE_WRITE | _IN_IGNORED | _IN_UNMOUNT) and (
                    events := self._waiters.get(wd)
                ):
                    for ev in events:
                        ev.set()

    async def wait(self, lock_file: IO[bytes], lock_path: Path, attempt: int) -> None:
        fd = self._ensure_fd()
        libc = self._libc
        if fd < 0 or libc is None:
            await _fallback_sleep(attempt)
            return

        loop = asyncio.get_running_loop()
        wd = int(libc.inotify_add_watch(fd, os.fsencode(lock_path), _IN_CLOSE_WRITE))
        if wd < 0:
            await _fallback_sleep(attempt)
            return

        event = asyncio.Event()
        self._waiters.setdefault(wd, set()).add(event)
        try:
            try:
                self._attach_reader(loop, fd)
            except (NotImplementedError, OSError, RuntimeError):
                await _fallback_sleep(attempt)
                return

            # Close the TOCTOU window between the caller's failed LOCK_EX and
            # inotify_add_watch(). LOCK_SH is shared so concurrent waiters never
            # block each other; it fails iff an owner still holds LOCK_EX.
            try:
                fcntl.flock(lock_file, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                with suppress(OSError):
                    fcntl.flock(lock_file, fcntl.LOCK_UN)
                return

            with suppress(TimeoutError):
                async with asyncio.timeout(_INOTIFY_SAFETY_TIMEOUT):
                    await event.wait()
        finally:
            active = self._waiters.get(wd)
            if active is not None:
                active.discard(event)
                if not active:
                    del self._waiters[wd]
                    if self._fd == fd and self._libc is not None:
                        self._libc.inotify_rm_watch(fd, wd)
            if not self._waiters:
                self._detach_reader(fd)

    def close(self) -> None:
        fd = self._fd
        if fd < 0:
            return
        self._fd = -1
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        self._detach_reader(fd)
        for events in self._waiters.values():
            for ev in events:
                ev.set()
        self._waiters.clear()
        _close_fd(fd)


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
        self._watcher: _LockWatcher | None = None

    def close(self) -> None:
        if self._watcher is not None:
            self._watcher.close()
            self._watcher = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    async def _wait_for_lock(
        self, lock_file: IO[bytes], lock_path: Path, attempt: int
    ) -> None:
        if self._watcher is None:
            self._watcher = _LockWatcher()
        await self._watcher.wait(lock_file, lock_path, attempt)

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
        return await _resolve(self, request, page, media, path, key, hit)


class _LockSession:
    def __init__(self, cache: Cache, path: Path):
        self._cache = cache
        self._lock_path = path.with_suffix(".lock")
        self._file: IO[bytes] | None = None
        self._turn: AsyncExitStack | None = None
        self._locked = False
        self._reported = False
        self._wait_attempts = 0

    async def __aenter__(self) -> Self:
        self._file = self._lock_path.open("ab")
        return self

    async def release_turn(self) -> None:
        turn = self._turn
        if turn is not None:
            self._turn = None
            await turn.aclose()

    async def acquire_or_wait(self) -> AsyncExitStack | None:
        assert self._file is not None
        turn = AsyncExitStack()
        await turn.__aenter__()
        try:
            if self._cache.transfer is not None:
                await turn.enter_async_context(self._cache.transfer)
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            await turn.aclose()
            if not self._reported:
                print(
                    "transcribe: waiting for another caller's result",
                    file=sys.stderr,
                )
                self._reported = True
            await self._cache._wait_for_lock(
                self._file, self._lock_path, self._wait_attempts
            )
            self._wait_attempts += 1
            return None
        except BaseException:
            await turn.aclose()
            raise
        self._locked = True
        self._turn = turn
        return turn

    async def __aexit__(self, *_exc: object) -> None:
        try:
            await self.release_turn()
        finally:
            if self._file is not None:
                if self._locked:
                    with suppress(OSError):
                        fcntl.flock(self._file, fcntl.LOCK_UN)
                    self._locked = False
                self._file.close()
                self._file = None


async def _resolve(
    cache: Cache,
    request: Request,
    page: int,
    media: Callable[[int], Awaitable[bytes]],
    path: Path,
    key: str,
    hit: Entry | None,
) -> Result:
    async with _LockSession(cache, path) as session:
        while True:
            turn = await session.acquire_or_wait()
            entry = read(path, key)
            if isinstance(entry, Complete):
                return validate(request, entry.result)
            if isinstance(entry, Failed):
                if entry != hit:
                    raise Failure(entry.message, entry.code)
                entry = None
            if turn is None:
                continue
            if entry is None:
                if cache.stopped:
                    raise cache.stopped
                try:
                    name, account = await cache.router.choose(request)
                    data = await media(page)
                    await session.release_turn()
                    if cache.stopped:
                        raise cache.stopped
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
                    if cache.stopped is None:
                        cache.stopped = Failure(
                            f"submission stopped by unit {page}: {exc}", exc.code
                        )
                    raise
            else:
                await session.release_turn()
                if not entry.call:
                    raise Failure(
                        f"unresolved submission for {key} on {entry.workspace}, inspect before retrying"
                    )
                _, account = await cache.router.choose(request, recover=entry.workspace)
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

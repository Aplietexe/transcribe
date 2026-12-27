import asyncio
import io
import os
import select
import signal
import stat
import sys
import threading
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, suppress
from importlib.metadata import PackageNotFoundError, version
from typing import IO, Literal, Protocol

from .billing import Account, Router
from .cache import Cache
from .config import Workspace, cache_root, config_path, settings
from .model import Failure, Request
from .wire import (
    MAX_MEDIA,
    PROTOCOL,
    V2_CREDIT_WINDOW,
    ClientAck,
    ClientFrame,
    Done,
    Error,
    Hello,
    Need,
    encode_v2_json,
    receive,
    receive_v2_client_frame,
    send,
    send_hello,
)


class Endpoint(Protocol):
    async def media(self, page: int) -> bytes: ...
    async def emit(self, done: Done) -> None: ...


def _send_v1_done(writer: IO[bytes], done: Done) -> None:
    send(writer, done.model_dump_json().encode())


def _send_v2_done(writer: IO[bytes], done: Done) -> None:
    send(writer, encode_v2_json(done.model_dump_json().encode()))


def _pipe_fd(stream: IO[bytes]) -> int | None:
    try:
        fd = stream.fileno()
        mode = os.fstat(fd).st_mode
    except (OSError, io.UnsupportedOperation, AttributeError, ValueError):
        return None
    if stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
        return fd
    return None


class Channel:
    def __init__(self, reader: IO[bytes], writer: IO[bytes]):
        self.reader = reader
        self.writer = writer
        self.lock = asyncio.Lock()
        self.reader_error: BaseException | None = None

    async def media(self, page: int) -> bytes:
        await asyncio.to_thread(
            send, self.writer, Need(page=page).model_dump_json().encode()
        )
        data = await asyncio.to_thread(receive, self.reader, MAX_MEDIA)
        if not data:
            raise Failure("missing input media", 2)
        return data

    async def emit(self, done: Done) -> None:
        async with self.lock:
            await asyncio.to_thread(_send_v1_done, self.writer, done)
            if await asyncio.to_thread(receive, self.reader, 0) != b"":
                raise Failure("invalid acknowledgement")

    def close(self) -> None:
        pass


class PipelinedChannel:
    def __init__(
        self,
        reader: IO[bytes],
        writer: IO[bytes],
        total_pages: int,
        *,
        on_error: Callable[[], None] | None = None,
    ):
        self.reader = reader
        self.writer = writer
        self.lock = asyncio.Lock()
        self._loop = asyncio.get_running_loop()
        self._total_pages = total_pages
        self._emitted = 0
        self._credits = V2_CREDIT_WINDOW
        self._credits_granted = 0
        self._credit_event = asyncio.Event()
        self._credit_event.set()
        self._pending_media: dict[int, asyncio.Future[bytes]] = {}
        self.reader_error: BaseException | None = None
        self._on_error = on_error
        self._cond = threading.Condition()
        self._expected_media = 0
        self._credits_remaining = max(0, total_pages - V2_CREDIT_WINDOW)
        self._stopped = False
        self._fd = _pipe_fd(reader)
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._thread: threading.Thread | None = None
        if self._fd is not None:
            wake_r, wake_w = os.pipe()
            os.set_blocking(wake_r, False)
            os.set_blocking(wake_w, False)
            self._wake_r = wake_r
            self._wake_w = wake_w
            self._ensure_reader()
        elif self._credits_remaining > 0:
            self._ensure_reader()

    def _wake_locked(self) -> None:
        if self._wake_w is not None:
            with suppress(OSError):
                os.write(self._wake_w, b"\x00")
        self._cond.notify_all()

    def _ensure_reader(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._reader_main,
                name="transcribe-wire-reader",
                daemon=True,
            )
            self._thread.start()

    def _reader_main(self) -> None:
        try:
            while True:
                with self._cond:
                    if self._stopped:
                        return
                    need_frame = self._expected_media > 0 or self._credits_remaining > 0
                    if not need_frame and self._fd is None:
                        while (
                            not self._stopped
                            and self._expected_media == 0
                            and self._credits_remaining == 0
                        ):
                            self._cond.wait()
                        if self._stopped:
                            return
                        need_frame = True
                    wake_r = self._wake_r
                if not need_frame and self._fd is not None and wake_r is not None:
                    readable, _, _ = select.select([self._fd, wake_r], [], [])
                    if wake_r in readable:
                        with suppress(OSError):
                            os.read(wake_r, 64)
                        with self._cond:
                            if self._stopped:
                                return
                        if self._fd not in readable:
                            continue
                frame = receive_v2_client_frame(self.reader)
                with self._cond:
                    if isinstance(frame, ClientAck):
                        self._credits_remaining = max(
                            0, self._credits_remaining - frame.count
                        )
                    elif self._expected_media > 0:
                        self._expected_media -= 1
                with suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(self._on_client_frame, frame)
        except (Failure, OSError, ValueError) as exc:
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._on_reader_error, exc)
        finally:
            with self._cond:
                wake_r, wake_w = self._wake_r, self._wake_w
                self._wake_r = None
                self._wake_w = None
            for fd in (wake_r, wake_w):
                if fd is not None:
                    with suppress(OSError):
                        os.close(fd)

    def _on_client_frame(self, frame: ClientFrame) -> None:
        if self._stopped or self.reader_error is not None:
            return
        if isinstance(frame, ClientAck):
            if self._credits_granted + frame.count > self._total_pages:
                self._on_reader_error(Failure("invalid acknowledgement"))
                return
            self._credits_granted += frame.count
            self._credits += frame.count
            self._credit_event.set()
            return
        fut = self._pending_media.pop(frame.page, None)
        if fut is None:
            self._on_reader_error(Failure("unexpected media frame"))
            return
        if not frame.data:
            if not fut.done():
                fut.set_exception(Failure("missing input media", 2))
            return
        if not fut.done():
            fut.set_result(frame.data)

    def _on_reader_error(self, exc: BaseException) -> None:
        if self._stopped:
            return
        if self.reader_error is None:
            self.reader_error = exc
        with self._cond:
            self._stopped = True
            self._wake_locked()
        self._credit_event.set()
        for fut in list(self._pending_media.values()):
            if not fut.done():
                fut.set_exception(exc)
        self._pending_media.clear()
        if self._on_error is not None:
            self._on_error()

    async def _send_need(self, page: int) -> None:
        raw = Need(page=page).model_dump_json().encode()
        try:
            async with self.lock:
                await asyncio.to_thread(send, self.writer, raw)
        except (BrokenPipeError, OSError) as exc:
            raise Failure("helper connection closed", 75) from exc

    async def _send_done(self, done: Done) -> None:
        try:
            async with self.lock:
                await asyncio.to_thread(_send_v2_done, self.writer, done)
        except (BrokenPipeError, OSError) as exc:
            raise Failure("helper connection closed", 75) from exc

    async def media(self, page: int) -> bytes:
        if self.reader_error is not None:
            raise self.reader_error
        fut: asyncio.Future[bytes] = self._loop.create_future()
        self._pending_media[page] = fut
        with self._cond:
            self._expected_media += 1
            self._ensure_reader()
            self._wake_locked()
        try:
            await self._send_need(page)
            return await fut
        except BaseException:
            self._pending_media.pop(page, None)
            if fut.done() and not fut.cancelled():
                fut.exception()
            raise

    async def emit(self, done: Done) -> None:
        while self._credits <= 0:
            if self.reader_error is not None:
                raise self.reader_error
            self._credit_event.clear()
            await self._credit_event.wait()
        if self.reader_error is not None:
            raise self.reader_error
        self._credits -= 1
        if self._credits == 0:
            self._credit_event.clear()
        self._emitted += 1
        if self._emitted >= self._total_pages:
            with self._cond:
                self._stopped = True
                self._wake_locked()
        await self._send_done(done)

    def close(self) -> None:
        with self._cond:
            self._stopped = True
            self._wake_locked()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=0.05)


def _package_version() -> str:
    try:
        return version("transcribe-filter")
    except PackageNotFoundError:
        return "0.0.0"


def _error_code(code: int) -> Literal[1, 2, 75, 77]:
    if code in (1, 2, 75, 77):
        return code
    return 1


async def run(request: Request, cache: Cache, channel: Endpoint) -> None:
    pages = iter(request.pages)
    tasks = {}

    def start():
        page = next(pages, None)
        if page is not None:
            tasks[page] = asyncio.create_task(
                cache.recognize(request, page, channel.media)
            )

    for _ in range(4):
        start()
    try:
        for page in request.pages:
            try:
                result = await tasks.pop(page)
            except Failure as e:
                raise Failure(f"unit {page}: {e}", e.code) from e
            await channel.emit(Done(page=page, result=result))
            if not any(
                t.done() and not t.cancelled() and t.exception() for t in tasks.values()
            ):
                start()
    finally:
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


async def serve(
    reader: IO[bytes],
    writer: IO[bytes],
    *,
    connect_factory: Callable[[Workspace, AsyncExitStack], Awaitable[Account]]
    | None = None,
) -> None:
    root = cache_root()
    hello = Hello(
        protocol=PROTOCOL,
        version=_package_version(),
        cache_root=str(root),
        config_path=str(config_path()),
    )
    await asyncio.to_thread(send_hello, writer, hello)
    channel: Channel | PipelinedChannel = Channel(reader, writer)

    async def handle() -> None:
        nonlocal channel
        completed = False
        cancelled = False
        request = Request.model_validate_json(
            await asyncio.to_thread(receive, reader, 1024**2)
        )
        if request.scope == ():
            raise Failure("project forbids automatic transcription", 77)
        run_task: asyncio.Task[None] | None = None

        def on_reader_error() -> None:
            if run_task is not None and not run_task.done():
                run_task.cancel()

        if request.protocol == 2:
            channel = PipelinedChannel(
                reader, writer, len(request.pages), on_error=on_reader_error
            )
            transfer: asyncio.Lock | None = None
        else:
            transfer = channel.lock
        lifetime = AsyncExitStack()
        await lifetime.__aenter__()
        try:

            async def connect(route: Workspace) -> Account:
                if connect_factory is not None:
                    return await connect_factory(route, lifetime)
                from .provider import ModalAccount

                return await ModalAccount.connect(route, lifetime)

            router = Router(settings().workspace, connect)
            if channel.reader_error is not None:
                raise channel.reader_error
            run_task = asyncio.create_task(
                run(request, Cache(root, router, transfer), channel)
            )
            current = asyncio.current_task()
            try:
                await run_task
            except asyncio.CancelledError:
                if channel.reader_error is not None and (
                    current is None or not current.cancelling()
                ):
                    await asyncio.gather(run_task, return_exceptions=True)
                    raise channel.reader_error
                run_task.cancel()
                await asyncio.gather(run_task, return_exceptions=True)
                cancelled = True
                raise
            completed = True
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            channel.close()
            try:
                await lifetime.aclose()
            except Exception as exc:
                if completed or cancelled:
                    print(
                        f"transcribe: helper teardown warning ({type(exc).__name__})",
                        file=sys.stderr,
                    )
                else:
                    raise

    inner = asyncio.create_task(handle())
    try:
        await asyncio.wait((inner,))
    except asyncio.CancelledError:
        inner.cancel()
        await asyncio.wait((inner,))
        raise
    outcome = inner.exception()
    if outcome is None:
        return
    if isinstance(outcome, Failure):
        error = Error(message=str(outcome), code=_error_code(outcome.code))
    elif isinstance(outcome, Exception):
        error = Error(message=f"helper failure ({type(outcome).__name__})", code=1)
    else:
        raise outcome
    with suppress(BrokenPipeError, OSError):
        async with channel.lock:
            await asyncio.to_thread(send, writer, error.model_dump_json().encode())


async def session() -> None:
    task = asyncio.current_task()
    assert task is not None
    for signum in (signal.SIGTERM, signal.SIGHUP):
        asyncio.get_running_loop().add_signal_handler(signum, task.cancel)
    await serve(sys.stdin.buffer, sys.stdout.buffer)


def _silence_broken_stdout() -> None:
    with suppress(OSError, ValueError), open(os.devnull, "wb") as devnull:
        os.dup2(devnull.fileno(), sys.stdout.fileno())


def main() -> int:
    os.umask(0o077)
    for variable in tuple(os.environ):
        if variable.startswith("MODAL_"):
            del os.environ[variable]
    os.environ["MODAL_MAX_THROTTLE_WAIT"] = "10"
    try:
        asyncio.run(session())
        sys.stdout.buffer.flush()
    except BrokenPipeError:
        _silence_broken_stdout()
        return 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

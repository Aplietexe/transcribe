import asyncio
import io
import os
import signal
import sys
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, suppress
from importlib.metadata import PackageNotFoundError, version
from typing import IO, Literal, Protocol

from .billing import Account, Router
from .cache import Cache
from .config import Workspace, cache_root, config_path, settings
from .model import Failure, Request
from .wire import MAX_MEDIA, Done, Error, Hello, Need, receive, send, send_hello


class Endpoint(Protocol):
    async def media(self, page: int) -> bytes: ...
    async def emit(self, done: Done) -> None: ...


class Channel:
    def __init__(self, reader: IO[bytes], writer: IO[bytes]):
        self.reader = reader
        self.writer = writer
        self.lock = asyncio.Lock()

    async def media(self, page: int) -> bytes:
        send(self.writer, Need(page=page).model_dump_json().encode())
        data = await asyncio.to_thread(receive, self.reader, MAX_MEDIA)
        if not data:
            raise Failure("missing input media", 2)
        return data

    async def emit(self, done: Done) -> None:
        async with self.lock:
            send(self.writer, done.model_dump_json().encode())
            if await asyncio.to_thread(receive, self.reader, 0) != b"":
                raise Failure("invalid acknowledgement")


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
        version=_package_version(),
        cache_root=str(root),
        config_path=str(config_path()),
    )
    send_hello(writer, hello)
    channel = Channel(reader, writer)

    async def handle() -> None:
        completed = False
        cancelled = False
        request = Request.model_validate_json(receive(reader, 1024**2))
        if request.scope == ():
            raise Failure("project forbids automatic transcription", 77)
        lifetime = AsyncExitStack()
        await lifetime.__aenter__()
        try:

            async def connect(route: Workspace) -> Account:
                if connect_factory is not None:
                    return await connect_factory(route, lifetime)
                from .provider import ModalAccount

                return await ModalAccount.connect(route, lifetime)

            router = Router(settings().workspace, connect)
            await run(request, Cache(root, router, channel.lock), channel)
            completed = True
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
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
            send(writer, error.model_dump_json().encode())


async def session() -> None:
    task = asyncio.current_task()
    assert task is not None
    for signum in (signal.SIGTERM, signal.SIGHUP):
        asyncio.get_running_loop().add_signal_handler(signum, task.cancel)
    reader = sys.stdin.buffer
    buffered = io.BufferedReader(reader) if isinstance(reader, io.RawIOBase) else None
    try:
        await serve(
            buffered if buffered is not None else reader,
            sys.stdout.buffer,
        )
    finally:
        if buffered is not None:
            buffered.detach()


def main() -> int:
    os.umask(0o077)
    for variable in tuple(os.environ):
        if variable.startswith("MODAL_"):
            del os.environ[variable]
    os.environ["MODAL_MAX_THROTTLE_WAIT"] = "10"
    try:
        asyncio.run(session())
    except (BrokenPipeError, KeyboardInterrupt, asyncio.CancelledError):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

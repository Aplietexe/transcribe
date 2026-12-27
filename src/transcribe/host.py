import asyncio
import os
import signal
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager, redirect_stdout, suppress
from typing import IO, Protocol

from . import package_version
from .billing import Account, Router
from .cache import Cache
from .config import Workspace, cache_root, config_path, settings
from .model import APP, Failure, Request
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
            await asyncio.to_thread(receive, self.reader, 0)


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


async def connect_modal(
    route: Workspace, lifetime: AsyncExitStack, *, app_name: str = APP
) -> Account:
    from grpclib.exceptions import GRPCError

    # Modal 1.7.1 reads profiles and configures logging at import. Its InvalidError
    # inherits from GRPCError, and JSON logging loads an optional dependency.
    with redirect_stdout(sys.stderr):
        try:
            from .provider import ModalAccount
        except (GRPCError, TypeError, ValueError, ModuleNotFoundError) as exc:
            if isinstance(exc, ModuleNotFoundError) and exc.name != "pythonjsonlogger":
                raise
            raise Failure(
                f"could not initialize Modal ({type(exc).__name__})", 77
            ) from exc
    return await ModalAccount.connect(route, lifetime, app_name=app_name)


@asynccontextmanager
async def account_lifetime(
    *, require_clean_close: bool
) -> AsyncGenerator[AsyncExitStack]:
    lifetime = AsyncExitStack()
    try:
        yield lifetime
    except BaseException:
        require_clean_close = False
        raise
    finally:
        try:
            await lifetime.aclose()
        except Exception as exc:
            if require_clean_close:
                raise
            print(
                f"transcribe: account teardown warning ({type(exc).__name__})",
                file=sys.stderr,
            )


async def serve(
    reader: IO[bytes],
    writer: IO[bytes],
    *,
    connect_factory: Callable[[Workspace, AsyncExitStack], Awaitable[Account]]
    | None = None,
    signals: tuple[signal.Signals, ...] = (),
) -> None:
    session = asyncio.current_task()
    assert session is not None
    # The initial request read blocks the event loop. There is no work to drain yet.
    for signum in signals:
        signal.signal(signum, signal.default_int_handler)
    root = cache_root()
    hello = Hello(
        version=package_version(),
        cache_root=str(root),
        config_path=str(config_path()),
    )
    send_hello(writer, hello)
    channel = Channel(reader, writer)

    async def handle() -> None:
        request = Request.model_validate_json(receive(reader, 1024**2))
        for signum in signals:
            asyncio.get_running_loop().add_signal_handler(signum, session.cancel)
        if request.scope == ():
            raise Failure("project forbids automatic transcription", 77)
        async with account_lifetime(require_clean_close=False) as lifetime:

            async def connect(route: Workspace) -> Account:
                return await (connect_factory or connect_modal)(route, lifetime)

            router = Router(settings().workspace, connect)
            await run(request, Cache(root, router, channel.lock), channel)

    inner = asyncio.create_task(handle())
    drain = asyncio.gather(inner, return_exceptions=True)
    try:
        (outcome,) = await asyncio.shield(drain)
    except asyncio.CancelledError:
        inner.cancel()
        # asyncio.run cancels even shielded receipt writes when the session exits.
        while not drain.done():
            with suppress(asyncio.CancelledError):
                await asyncio.shield(drain)
        raise
    if outcome is None:
        return
    if isinstance(outcome, Failure):
        error = Error(message=str(outcome), code=outcome.code)
    elif isinstance(outcome, BrokenPipeError):
        raise outcome
    elif isinstance(outcome, Exception):
        error = Error(message=f"helper failure ({type(outcome).__name__})", code=1)
    else:
        raise outcome
    send(writer, error.model_dump_json().encode())


def main() -> int:
    os.umask(0o077)
    for variable in tuple(os.environ):
        if variable.startswith("MODAL_"):
            del os.environ[variable]
    os.environ["MODAL_MAX_THROTTLE_WAIT"] = "10"
    try:
        asyncio.run(
            serve(
                sys.stdin.buffer,
                sys.stdout.buffer,
                signals=(signal.SIGTERM, signal.SIGHUP, signal.SIGINT),
            )
        )
    except (BrokenPipeError, KeyboardInterrupt, asyncio.CancelledError):
        # A signal can interrupt cleanup after a failed write but before it surfaces.
        with open(os.devnull, "wb") as devnull:
            os.dup2(devnull.fileno(), sys.stdout.fileno())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

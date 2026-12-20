import asyncio
import os
import signal
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import IO, Protocol

from .billing import Account, Router
from .cache import Cache
from .config import Workspace, settings
from .model import Failure, Request
from .wire import MAX_MEDIA, Done, Error, Need, receive, send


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


async def serve(reader: IO[bytes], writer: IO[bytes]) -> None:
    try:
        request = Request.model_validate_json(receive(reader, 1024**2))
        if request.scope == ():
            raise Failure("project forbids automatic transcription", 77)
        root = (
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            / "transcribe"
        )
        async with AsyncExitStack() as lifetime:

            async def connect(route: Workspace) -> Account:
                from .provider import ModalAccount

                return await ModalAccount.connect(route, lifetime)

            router = Router(settings().workspace, connect)
            channel = Channel(reader, writer)
            await run(request, Cache(root, router, channel.lock), channel)
        return
    except Failure as e:
        error = Error.model_validate({"message": str(e), "code": e.code})
    except (ValueError, OSError, ImportError) as e:
        error = Error(message=f"helper failure ({type(e).__name__})", code=1)
    send(writer, error.model_dump_json().encode())


async def session() -> None:
    task = asyncio.current_task()
    assert task is not None
    for signum in (signal.SIGTERM, signal.SIGHUP):
        asyncio.get_running_loop().add_signal_handler(signum, task.cancel)
    await serve(sys.stdin.buffer, sys.stdout.buffer)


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

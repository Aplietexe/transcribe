"""The helper on WSL. It keeps the saved text and gets the rest recognized."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from typing import IO, Any, NamedTuple

from . import (
    GREETING,
    OCR_CONCURRENCY,
    OCR_CONTAINERS,
    RECOGNIZER,
    Failure,
    exit_code,
    media,
    text,
)
from .remote import Lost, Remote

PREPARE_WORKERS = 8
SUBMIT_AT_ONCE = 16
PREPARE_BUFFER = PREPARE_WORKERS + SUBMIT_AT_ONCE
# Starting and ending one more worker costs as much as reading 110 pages. For 458 pages, two
# workers took 52 seconds instead of 79 and cost a fifth more.
PAGES_PER_WORKER = 384


class Unit(NamedTuple):
    """What the model reads in one go: a page, an image or a recording."""

    name: str
    page: int | None = None
    lang: str | None = None


class Call(NamedTuple):
    number: str
    ours: bool


class Fresh(NamedTuple):
    data: bytes | None


Prepared = dict | Call | Fresh


class Document:
    """One file, known by its digest, with everything that is saved about it."""

    def __init__(self, digest: str, source: IO[bytes], temporary: Path, remote: Remote):
        self.digest = digest
        self.source = source
        self.temporary = temporary
        self.remote = remote
        self.folder = Path.home() / ".cache/transcribe" / RECOGNIZER / digest
        self.folder.mkdir(parents=True, exist_ok=True)
        self._pool: ThreadPoolExecutor | None = None
        self._sheets: media.Sheets | None = None
        self._prepared = asyncio.Semaphore(PREPARE_BUFFER)
        self._submitting = asyncio.Semaphore(SUBMIT_AT_ONCE)

    @cached_property
    def file(self) -> Path:
        """The file itself. It is only sent here when something is not saved yet."""
        path = self.temporary / "input"
        with path.open("w+b") as copy:
            shutil.copyfileobj(self.source, copy)
            copy.seek(0)
            if hashlib.file_digest(copy, "sha256").hexdigest() != self.digest:
                raise Failure("the file did not arrive whole, or changed on the way")
        return path

    def save(self, name: str, value: dict) -> dict:
        new = self.folder / f"{name}.{uuid.uuid4()}"
        new.write_text(json.dumps(value))
        os.replace(new, self.folder / f"{name}.json")
        return value

    def saved(self, name: str) -> dict | None:
        try:
            return json.loads((self.folder / f"{name}.json").read_text())
        except FileNotFoundError:
            return None

    @cached_property
    def about(self) -> dict:
        return self.saved("about") or self.save("about", media.identify(self.file))

    async def lock(self, record: IO[str]) -> None:
        while True:
            try:
                fcntl.flock(record, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                await asyncio.sleep(0.01)

    async def render(self, unit: Unit) -> bytes | None:
        path = self.file
        kind = self.about["kind"]
        self.remote.worker(kind)  # To find it takes longer than to draw a page.
        if kind == "pdf" and self._sheets is None:
            with media.readable():
                self._sheets = media.Sheets(path)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._pool, media.prepare, path, kind, unit.page, self._sheets
        )

    async def prepare(self, unit: Unit, failed: str = "") -> Prepared:
        if reply := self.saved(unit.name):
            return reply
        with (self.folder / f"{unit.name}.call").open("a+") as record:
            await self.lock(record)
            record.seek(0)
            known = record.read()
            if known and known != failed:
                return Call(known, ours=False)
        return Fresh(await self.render(unit))

    async def submit(
        self,
        unit: Unit,
        fresh: Fresh,
        failed: str,
        stopped: Callable[[], bool],
    ) -> Call | dict:
        if fresh.data is None:
            return self.save(unit.name, {"html": ""})
        async with self._submitting:
            if stopped():
                raise asyncio.CancelledError
            with (self.folder / f"{unit.name}.call").open("a+") as record:
                await self.lock(record)
                if stopped():
                    raise asyncio.CancelledError
                if reply := self.saved(unit.name):
                    return reply
                record.seek(0)
                known = record.read()
                if known and known != failed:
                    return Call(known, ours=False)
                number = await self.remote.submit(
                    self.about["kind"], fresh.data, unit.lang
                )
                record.truncate(0)
                record.write(number)
                return Call(number, ours=True)

    async def send(
        self,
        unit: Unit,
        stopped: Callable[[], bool],
        started: asyncio.Event | None = None,
        gate: asyncio.Event | None = None,
        ready: asyncio.Event | None = None,
        failed: str = "",
    ) -> Call | dict:
        async with self._prepared:
            if started is not None:
                started.set()
            if stopped():
                raise asyncio.CancelledError
            prepared = await self.prepare(unit, failed=failed)
            if gate is not None:
                await gate.wait()
            if stopped():
                raise asyncio.CancelledError
            if ready is not None:
                ready.set()
            if isinstance(prepared, Fresh):
                return await self.submit(unit, prepared, failed, stopped)
            return prepared

    async def complete(
        self,
        unit: Unit,
        index: int,
        started: asyncio.Event,
        gate: asyncio.Event | None,
        ready: asyncio.Event,
        fail: Callable[[int], None],
        stopped: Callable[[int], bool],
    ) -> dict:
        failed = ""

        def is_stopped() -> bool:
            return stopped(index)

        try:
            try:
                call = await self.send(unit, is_stopped, started, gate, ready)
            except BaseException:
                fail(index)
                raise
            finally:
                started.set()
                ready.set()
            while True:
                if isinstance(call, dict):
                    return call
                try:
                    reply = await self.remote.fetch(call.number)
                except Lost as lost:
                    if call.ours:
                        raise Failure(f"{unit.name}: {lost}") from lost
                    failed = call.number
                    call = await self.send(unit, is_stopped, failed=failed)
                    continue
                return self.save(unit.name, reply)
        except BaseException:
            fail(index)
            raise

    async def read(self, units: list[Unit], emit: Callable[[Unit, dict], None]) -> None:
        saved = {path.stem for path in self.folder.glob("*.json")}
        unread = sum(unit.name not in saved for unit in units)
        workers = min(1 + unread // PAGES_PER_WORKER, OCR_CONTAINERS)
        places = asyncio.Semaphore(OCR_CONCURRENCY * workers)
        in_flight: asyncio.Queue[tuple[Unit, asyncio.Task[dict]] | None] = (
            asyncio.Queue()
        )
        unconsumed: set[asyncio.Task[Any]] = set()
        failed_at: int | None = None

        def fail(index: int) -> None:
            nonlocal failed_at
            if failed_at is None or index < failed_at:
                failed_at = index

        def stopped(index: int) -> bool:
            return failed_at is not None and index > failed_at

        def track[T](task: asyncio.Task[T]) -> asyncio.Task[T]:
            unconsumed.add(task)
            task.add_done_callback(
                lambda done: None if done.cancelled() else done.exception()
            )
            return task

        async def consume[T](task: asyncio.Task[T]) -> T:
            result = await task
            unconsumed.discard(task)
            return result

        async def feed() -> None:
            gate: asyncio.Event | None = None
            try:
                for index, unit in enumerate(units):
                    if failed_at is not None:
                        break
                    await places.acquire()
                    started = asyncio.Event()
                    ready = asyncio.Event()
                    args = (unit, index, started, gate, ready, fail, stopped)
                    task = track(asyncio.create_task(self.complete(*args)))
                    task.add_done_callback(lambda _: places.release())
                    in_flight.put_nowait((unit, task))
                    gate = ready
                    await started.wait()
            finally:
                in_flight.put_nowait(None)

        try:
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=PREPARE_WORKERS) as self._pool:
                feed_runner = track(asyncio.create_task(feed()))
                try:
                    while item := await in_flight.get():
                        unit, done_task = item
                        reply = await consume(done_task)
                        await loop.run_in_executor(self._pool, emit, unit, reply)
                    await consume(feed_runner)
                finally:
                    for task in list(unconsumed):
                        task.cancel()
                    if unconsumed:
                        await asyncio.gather(*list(unconsumed), return_exceptions=True)
        finally:
            self._pool = None
            if self._sheets is not None:
                self._sheets.close()
                self._sheets = None


def select(pages: str | None, count: int) -> list[Unit]:
    chosen: set[int] = set()
    for part in (pages or f"1-{count}").split(","):
        first, _, last = part.partition("-")
        span = range(int(first), int(last or first) + 1)
        if not 1 <= span.start < span.stop <= count + 1:
            raise Failure(f"no pages {part}: the PDF has pages 1 to {count}", 2)
        chosen.update(span)
    return [Unit(f"page {page}", page) for page in sorted(chosen)]


def serve(
    arguments: list[str], source: IO[bytes], output: IO[bytes], remote: Remote
) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("digest")
    parser.add_argument("--pages")
    parser.add_argument("--lang")
    parser.add_argument("--jsonl", action="store_true")
    args = parser.parse_args(arguments)
    with tempfile.TemporaryDirectory() as temporary:
        document = Document(args.digest, source, Path(temporary), remote)
        kind = document.about["kind"]
        if args.pages and kind != "pdf":
            raise Failure("--pages is only for PDFs", 2)
        if args.lang and kind != "recording":
            raise Failure("--lang is only for recordings", 2)
        if kind == "pdf":
            units = select(args.pages, document.about["pages"])
        elif kind == "image":
            units = [Unit("image")]
        else:
            units = [Unit(f"speech {args.lang or 'auto'}", lang=args.lang)]

        def emit(unit: Unit, reply: dict) -> None:
            if kind == "recording":
                written = text.speech(reply, args.jsonl)
            else:
                written = text.document(reply, unit.page, args.jsonl)
            output.write(written.encode())
            output.flush()

        asyncio.run(document.read(units, emit))
    return 0


def main() -> int:
    sys.stdout.buffer.write(GREETING)
    sys.stdout.buffer.flush()
    source, output = sys.stdin.buffer, sys.stdout.buffer
    return exit_code(lambda: serve(sys.argv[1:], source, output, Remote()))


if __name__ == "__main__":
    sys.exit(main())

"""The helper on WSL. It keeps the saved text and gets the rest recognized."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from collections import deque
from collections.abc import Iterator
from functools import cached_property
from itertools import islice
from pathlib import Path
from typing import IO, NamedTuple

from . import RECOGNIZER, Failure, config, exit_code, media, text
from .cli import GREETING
from .remote import Lost, Remote

# One batch at work and the next one waiting, so that the model never waits for pages.
AT_ONCE = 8


class Unit(NamedTuple):
    """What the model reads in one go: a page, an image or a recording."""

    name: str
    page: int | None = None
    lang: str | None = None


class Call(NamedTuple):
    number: str
    ours: bool


class Document:
    """One file, known by its digest, with everything that is saved about it."""

    def __init__(self, digest: str, source: IO[bytes], temporary: Path, remote: Remote):
        self.digest = digest
        self.source = source
        self.temporary = temporary
        self.remote = remote
        self.folder = Path.home() / ".cache/transcribe" / RECOGNIZER / digest
        self.folder.mkdir(parents=True, exist_ok=True)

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

    def start(self, unit: Unit, failed: str = "") -> Call | None:
        """Get a unit on its way, unless it is saved or already at Modal."""
        if (self.folder / f"{unit.name}.json").exists():
            return None
        with (self.folder / f"{unit.name}.call").open("a+") as record:
            # Whoever asks at the same time waits here, and then finds the call.
            fcntl.flock(record, fcntl.LOCK_EX)
            record.seek(0)
            known = record.read()
            if known and known != failed:
                return Call(known, ours=False)
            data = media.prepare(self.file, self.about["kind"], unit.page)
            if data is None:
                self.save(unit.name, {"html": ""})
                return None
            number = self.remote.submit(self.about["kind"], data, unit.lang)
            record.truncate(0)
            record.write(number)
            return Call(number, ours=True)

    def finish(self, unit: Unit, call: Call | None) -> dict:
        if call is None:
            reply = self.saved(unit.name)
            assert reply is not None
            return reply
        try:
            reply = self.remote.fetch(call.number)
        except Lost as lost:
            if call.ours:
                raise Failure(f"{unit.name}: {lost}") from lost
            # Another command sent it, perhaps long ago.
            return self.finish(unit, self.start(unit, failed=call.number))
        return self.save(unit.name, reply)

    def read(self, units: list[Unit]) -> Iterator[tuple[Unit, dict]]:
        left = iter(units)
        ahead: deque[tuple[Unit, Call | None]] = deque()
        for unit in units:
            for following in islice(left, AT_ONCE - len(ahead)):
                ahead.append((following, self.start(following)))
            _, call = ahead.popleft()
            yield unit, self.finish(unit, call)


def select(pages: str | None, count: int) -> list[Unit]:
    chosen: set[int] = set()
    for part in (pages or f"1-{count}").split(","):
        first, _, last = part.partition("-")
        span = range(int(first), int(last or first) + 1)
        if not 1 <= span.start < span.stop <= count + 1:
            raise Failure(f"no pages {part}: the PDF has pages 1 to {count}", 2)
        chosen.update(span)
    return [Unit(f"page {page}", page) for page in sorted(chosen)]


def serve(arguments: list[str], source: IO[bytes], output: IO[bytes]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("digest")
    parser.add_argument("--allow", type=lambda names: names.split(","))
    parser.add_argument("--pages")
    parser.add_argument("--lang")
    parser.add_argument("--jsonl", action="store_true")
    args = parser.parse_args(arguments)
    _, workspaces = config.read()
    if args.allow is not None:
        workspaces = [w for w in workspaces if w.name in args.allow]
    with tempfile.TemporaryDirectory() as temporary:
        remote = Remote(workspaces)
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
        for unit, reply in document.read(units):
            if kind == "recording":
                written = text.speech(reply, args.jsonl)
            else:
                written = text.document(reply, unit.page, args.jsonl)
            output.write(written.encode())
            output.flush()
    return 0


def main() -> int:
    sys.stdout.buffer.write(GREETING)
    sys.stdout.buffer.flush()
    return exit_code(lambda: serve(sys.argv[1:], sys.stdin.buffer, sys.stdout.buffer))


if __name__ == "__main__":
    sys.exit(main())

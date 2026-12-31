"""Saved and shared work, in thousands of random orders.

Several commands run in one process, one at a time. Before any line of the helper, and
while it writes a file, chance may let another one go on, lose the connection, or kill the
command.
"""

import contextlib
import hashlib
import io
import os
import random
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import IO

import pytest

from tests import marks
from transcribe import Failure, host
from transcribe.remote import Lost, Remote

HISTORIES = int(os.environ.get("HISTORIES", "50"))  # in each of the eight parts
WRITES = [Path.write_text.__code__, Path.write_bytes.__code__]


class Killed(SystemExit):
    pass


class Turns:
    """Runs threads one at a time, and changes between them where chance says so."""

    def __init__(self, chance: random.Random, kills: bool):
        self.chance = chance
        self.kills = kills
        self.killed = 0
        self.main = threading.Semaphore(0)
        self.waiting: dict[int, threading.Semaphore] = {}
        self.locked: dict[int, IO[str]] = {}

    def pause(self) -> None:
        mine = self.waiting[threading.get_ident()] = threading.Semaphore(0)
        self.main.release()
        mine.acquire()

    def trace(self, frame, event, argument):
        if frame.f_code not in WRITES and frame.f_code.co_filename != host.__file__:
            return None
        if event == "line":
            if self.kills and self.chance.random() < 0.002:
                self.killed += 1
                sys.settrace(None)
                frame.f_trace = None
                raise Killed
            if self.chance.random() < 0.1:
                self.pause()
        return self.trace

    def run(self, jobs) -> None:
        def start(job) -> None:
            self.pause()
            sys.settrace(self.trace)
            try:
                with contextlib.suppress(Killed):
                    job()
            finally:
                sys.settrace(None)
                if file := self.locked.pop(threading.get_ident(), None):
                    file.close()  # As the system does for a killed command.
                self.main.release()

        for job in jobs:
            threading.Thread(target=start, args=(job,), daemon=True).start()
            self.main.acquire()
        while self.waiting:
            thread = self.chance.choice(list(self.waiting))
            self.waiting.pop(thread).release()
            self.main.acquire()


class Modal(Remote):
    """What Modal does, and how it fails."""

    def __init__(self, chance: random.Random, turns: Turns, trouble: float):
        self.chance = chance
        self.turns = turns
        self.trouble = trouble
        self.troubles = 0
        self.units: list[bytes] = []
        self.dead: set[str] = set()

    def fails(self) -> bool:
        failed = self.chance.random() < self.trouble
        self.troubles += failed
        return failed

    async def submit(self, kind: str, data: bytes, lang: str | None) -> str:
        if self.fails():
            raise Failure("no connection", 75)
        self.units.append(data)
        number = f"one fc-{len(self.units)}"
        if self.fails():
            self.dead.add(number)
        self.turns.pause()
        if self.fails():
            raise Failure("the answer was lost", 75)
        return number

    async def fetch(self, number: str) -> dict:
        while self.chance.random() < 0.5:
            self.turns.pause()
        if self.fails():
            raise Failure("no connection", 75)
        if number in self.dead:
            raise Lost("the work failed")
        data = self.units[int(number.removeprefix("one fc-")) - 1]
        return marks.read_page(data)


class Command:
    def __init__(
        self, modal: Modal, book: bytes, numbers: list[int], pages: list[int] | None
    ):
        self.modal = modal
        self.arguments = [hashlib.sha256(book).hexdigest()]
        if pages is not None:
            self.arguments += ["--pages", ",".join(map(str, pages))]
        self.expected = []
        self.end = 0
        for page in sorted(set(pages or range(1, len(numbers) + 1))):
            number = numbers[page - 1]
            if number == marks.DAMAGED:
                self.end = 2
                break
            text = "" if number == marks.WHITE else f"mark {number}\n\n"
            self.expected.append(f"## Page {page}\n\n{text}")
        self.book = book
        self.output = io.BytesIO()
        self.code: int | None = None

    def __call__(self) -> None:
        try:
            source = io.BytesIO(self.book)
            self.code = host.serve(self.arguments, source, self.output, self.modal)
        except Failure as failure:
            self.code = failure.code

    def judge(self) -> None:
        text = self.output.getvalue().decode()
        if self.code == self.end:
            assert text == "".join(self.expected)
        else:
            assert any(text == "".join(self.expected[:n]) for n in range(99))


def yielding_lock(turns: Turns):
    """The real lock, but whoever has to wait lets the others go on."""
    real = host.fcntl.flock

    def lock(file, operation: int) -> None:
        while True:
            try:
                real(file, operation | host.fcntl.LOCK_NB)
            except BlockingIOError:
                turns.pause()
            else:
                turns.locked[threading.get_ident()] = file
                return

    return lock


@pytest.mark.parametrize("part", range(4))
@pytest.mark.parametrize("calm", [True, False], ids=["calm", "trouble"])
def test_random_orders(part, calm, tmp_path, monkeypatch):
    for seed in range(part * HISTORIES, (part + 1) * HISTORIES):
        print("seed", seed)
        chance = random.Random(seed)
        home = tmp_path / str(seed)
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        turns = Turns(chance, kills=not calm)
        modal = Modal(chance, turns, 0 if calm else 0.05)

        books = []
        for start in (0, 100):
            numbers = [marks.mark(start + n) for n in range(chance.randint(1, 12))]
            numbers[chance.randrange(len(numbers))] = marks.WHITE
            if chance.random() < 0.5:
                numbers[chance.randrange(len(numbers))] = marks.DAMAGED
            books.append((marks.pdf(home / "book.pdf", numbers).read_bytes(), numbers))

        def commands(
            count: int, modal=modal, books=books, chance=chance
        ) -> list[Command]:
            chosen = []
            for _ in range(count):
                book, numbers = chance.choice(books)
                pages = chance.choices(
                    range(1, len(numbers) + 1), k=chance.randint(1, 9)
                )
                chosen.append(
                    Command(modal, book, numbers, chance.choice([None, pages]))
                )
            return chosen

        with monkeypatch.context() as patched:
            patched.setattr(host.fcntl, "flock", yielding_lock(turns))
            for _ in range(chance.randint(1, 3)):
                together = commands(chance.randint(1, 4))
                turns.run(together)
                for command in together:
                    command.judge()
                    if calm:
                        assert command.code == command.end
            sent = Counter(modal.units)
            # A page runs again only after something went wrong.
            assert sum(sent.values()) - len(sent) <= modal.troubles + turns.killed

            # Without further trouble, everything can be had, and then it is saved.
            turns.kills, modal.trouble = False, 0
            modal.dead.clear()
            for again in (False, True):
                before = len(modal.units)
                last = [Command(modal, *book, None) for book in books]
                turns.run(last)
                for command in last:
                    command.judge()
                    assert command.code == command.end
                assert not again or len(modal.units) == before

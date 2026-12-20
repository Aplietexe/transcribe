import asyncio
import fcntl
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from multiprocessing import get_context
from unittest.mock import patch

import pytest

from transcribe.billing import Router
from transcribe.cache import Cache
from transcribe.config import Workspace
from transcribe.host import run
from transcribe.model import Failure, Request

pytestmark = pytest.mark.timeout(120)


def actor(root, pages, stop, pipe):
    async def pause(phase, page):
        if page == 2 and phase == stop:
            pipe.send(("paused", phase))
            await asyncio.to_thread(pipe.recv)

    flock = fcntl.flock

    def observed(fd, flags):
        try:
            flock(fd, flags)
        except BlockingIOError:
            pipe.send(("blocked", 2))
            fcntl.flock = flock
            raise

    patch.object(fcntl, "flock", observed).start()

    class Provider:
        async def remaining(self):
            return Decimal(5)

        async def submit(self, request, data):
            n = int(data)
            pipe.send(("accepted", n))
            await pause("accepted", n)
            return f"fc-{n}"

        async def fetch(self, call_id):
            n = int(call_id.split("-")[1])
            pipe.send(("fetch", n))
            await pause("fetch", n)
            return {"width": 16, "height": 16, "html": str(n)}

    async def connect(workspace):
        return Provider()

    class Client:
        async def media(self, page):
            return str(page).encode()

        async def emit(self, done):
            pipe.send(("output", int(done.result.html)))
            await pause("output", done.page)

    workspace = Workspace(
        profile="primary",
        name="one",
        verified_on=datetime.now(UTC).date(),
        grant=30,
        spend_limit=0,
    )
    cache = Cache(root, Router([workspace], connect))
    book = Request(kind="pdf", digest="a" * 64, protocol=1, pages=pages)
    try:
        asyncio.run(run(book, cache, Client()))
    except Failure as exc:
        pipe.send(("failure", str(exc)))
    pipe.send(("exit", 0))


@contextmanager
def client(root, pages, stop=None):
    ctx = get_context("fork")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=actor, args=(root, pages, stop, child))
    process.start()
    child.close()
    events = []

    def until(event=("exit", 0)):
        while event not in events:
            assert parent.poll(25), events
            events.append(parent.recv())
        return events

    try:
        yield until, parent
    finally:
        if ("exit", 0) not in events:
            process.kill()
        process.join(10)
        parent.close()
        assert not process.is_alive()
        if ("exit", 0) in events:
            assert process.exitcode == 0


def test_overlap(tmp_path):
    with client(tmp_path, (1, 2), "fetch") as (first, release):
        first(("paused", "fetch"))
        with client(tmp_path, (2, 3)) as (second, _):
            second(("blocked", 2))
            assert ("output", 3) not in second(("fetch", 3))
            release.send("release")
            a, b = first(), second()
    assert sorted(n for event, n in a + b if event == "accepted") == [1, 2, 3]
    assert [n for event, n in a if event == "output"] == [1, 2]
    assert [n for event, n in b if event == "output"] == [2, 3]
    with client(tmp_path, (1, 2, 3)) as (replay, _):
        assert replay() == [("output", 1), ("output", 2), ("output", 3), ("exit", 0)]


@pytest.mark.parametrize("stage", ["accepted", "fetch", "output"])
def test_abrupt_owner_death(tmp_path, stage):
    with client(tmp_path, (2,), stage) as (first, _):
        assert ("accepted", 2) in first(("paused", stage))
    with client(tmp_path, (2,)) as (restart, _):
        events = restart()
    assert ("accepted", 2) not in events
    if stage == "accepted":
        assert events[0][0] == "failure" and "unresolved" in events[0][1]
    else:
        assert ("output", 2) in events
        assert (("fetch", 2) in events) == (stage == "fetch")

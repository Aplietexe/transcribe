import asyncio
import fcntl
import hashlib
import signal
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from multiprocessing import get_context
from unittest.mock import patch

import pytest

from transcribe.billing import Router, TerminalFailure
from transcribe.cache import Cache, Pending, read
from transcribe.config import Workspace
from transcribe.host import run
from transcribe.model import APP, OCR, OCR_SETTINGS, Failure, Request

pytestmark = pytest.mark.timeout(120)


def actor(root, pages, stop, pipe, fail_mode=None):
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
            if fail_mode == "terminal" and n == 2:
                raise TerminalFailure("worker died")
            raw = str(n).encode()
            return {
                "width": 16,
                "height": 16,
                "html": str(n),
                "provenance": {
                    "app": APP,
                    "settings": OCR_SETTINGS,
                    "revision": OCR,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                },
            }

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

    async def runner():
        task = asyncio.current_task()
        assert task is not None
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
        await run(book, cache, Client())

    try:
        asyncio.run(runner())
    except Failure as exc:
        pipe.send(("failure", str(exc)))
    except asyncio.CancelledError:
        pipe.send(("cancelled", 0))
    pipe.send(("exit", 0))


@contextmanager
def client(root, pages, stop=None, fail_mode=None):
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=actor, args=(root, pages, stop, child, fail_mode))
    process.start()
    child.close()
    events = []

    def until(event=("exit", 0)):
        while event not in events:
            assert parent.poll(25), events
            events.append(parent.recv())
        return events

    try:
        yield until, parent, process
    finally:
        if ("exit", 0) not in events:
            process.kill()
        process.join(10)
        parent.close()
        assert not process.is_alive()
        if ("exit", 0) in events:
            assert process.exitcode == 0


@pytest.mark.parametrize(
    "first_pages,second_pages",
    [((1, 2), (2, 3)), ((2, 3), (1, 2))],
)
def test_overlap_both_legal_winners(tmp_path, first_pages, second_pages):
    with client(tmp_path, first_pages, "fetch") as (first, release, _):
        first(("paused", "fetch"))
        with client(tmp_path, second_pages) as (second, _, _):
            second(("blocked", 2))
            other = 3 if 3 in second_pages else 1
            second(("fetch", other))
            release.send("release")
            a, b = first(), second()
    assert sorted(n for event, n in a + b if event == "accepted") == [1, 2, 3]
    assert [n for event, n in a if event == "output"] == list(first_pages)
    assert [n for event, n in b if event == "output"] == list(second_pages)
    with client(tmp_path, (1, 2, 3)) as (replay, _, _):
        assert replay() == [("output", 1), ("output", 2), ("output", 3), ("exit", 0)]


@pytest.mark.parametrize("stage", ["accepted", "fetch", "output"])
def test_abrupt_owner_death(tmp_path, stage):
    with client(tmp_path, (2,), stage) as (first, _, _):
        assert ("accepted", 2) in first(("paused", stage))
    with client(tmp_path, (2,)) as (restart, _, _):
        events = restart()
    assert ("accepted", 2) not in events
    if stage == "accepted":
        assert events[0][0] == "failure" and "unresolved" in events[0][1]
    else:
        assert ("output", 2) in events
        assert (("fetch", 2) in events) == (stage == "fetch")


def test_waiter_inherits_lock_and_recovers_after_owner_sigkill_at_fetch(tmp_path):
    with client(tmp_path, (2,), "fetch") as (owner, _, owner_proc):
        owner(("paused", "fetch"))
        with client(tmp_path, (2,)) as (waiter, _, _):
            waiter(("blocked", 2))
            owner_proc.kill()
            owner_proc.join(10)
            events = waiter()
    assert ("accepted", 2) not in events
    assert ("fetch", 2) in events and ("output", 2) in events


def test_three_processes_share_terminal_failure_then_fresh_retries(tmp_path):
    with client(tmp_path, (2,), "fetch", fail_mode="terminal") as (owner, release, _):
        owner(("paused", "fetch"))
        with (
            client(tmp_path, (2,)) as (waiter1, _, _),
            client(tmp_path, (2,)) as (waiter2, _, _),
        ):
            waiter1(("blocked", 2))
            waiter2(("blocked", 2))
            release.send("release")
            e_owner, e1, e2 = owner(), waiter1(), waiter2()
    all_accepted = [n for ev, n in e_owner + e1 + e2 if ev == "accepted"]
    assert all_accepted == [2]
    for evs in (e_owner, e1, e2):
        assert any(ev == "failure" and "worker died" in str(val) for ev, val in evs)
    # Fresh 4th process is allowed to retry and succeed
    with client(tmp_path, (2,)) as (fresh, _, _):
        evs = fresh()
    assert ("accepted", 2) in evs and ("output", 2) in evs


def test_graceful_sigterm_during_submit_still_saves_call_id(tmp_path):
    with client(tmp_path, (2,), "accepted") as (owner, release, owner_proc):
        owner(("paused", "accepted"))
        owner_proc.terminate()
        release.send("release")
        events = owner()
    assert ("cancelled", 0) in events
    book = Request(kind="pdf", digest="a" * 64, protocol=1, pages=(2,))
    key = book.key(2)
    entry = read(tmp_path / key[:2] / f"{key}.json", key)
    assert isinstance(entry, Pending) and entry.call == "fc-2"
    # Restart recovers fc-2 without re-uploading
    with client(tmp_path, (2,)) as (restart, _, _):
        evs = restart()
    assert ("accepted", 2) not in evs and ("output", 2) in evs


def test_multiple_waiters_recover_once_after_owner_sigkill_at_fetch(tmp_path):
    with client(tmp_path, (2,), "fetch") as (owner, _, owner_proc):
        owner(("paused", "fetch"))
        with (
            client(tmp_path, (2,)) as (waiter1, _, _),
            client(tmp_path, (2,)) as (waiter2, _, _),
            client(tmp_path, (2,)) as (waiter3, _, _),
        ):
            waiter1(("blocked", 2))
            waiter2(("blocked", 2))
            waiter3(("blocked", 2))
            owner_proc.kill()
            owner_proc.join(10)
            e1, e2, e3 = waiter1(), waiter2(), waiter3()
    all_events = e1 + e2 + e3
    assert [n for ev, n in all_events if ev == "accepted"] == []
    assert [n for ev, n in all_events if ev == "fetch"] == [2]
    for evs in (e1, e2, e3):
        assert ("output", 2) in evs

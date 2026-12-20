import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from transcribe.billing import NotSubmitted, Router, TerminalFailure
from transcribe.cache import Cache
from transcribe.config import Workspace
from transcribe.model import Failure, Layout, Request

TODAY = datetime.now(UTC).date()
PRIMARY = Workspace(
    profile="primary", name="owner", verified_on=TODAY, grant=30, spend_limit=0
)
ALT = Workspace(profile="alt", name="alt", verified_on=TODAY, grant=30, spend_limit=0)
BOOK = Request(protocol=1, kind="pdf", pages=(1, 2), digest="a" * 64)


class Peer:
    def __init__(self):
        self.lookups = []
        self.uploads = []
        self.fetched = []
        self.calls = {}
        self.credits = Decimal(20)
        self.fault = ""
        self.checks = 0

    async def connect(self, workspace):
        self.lookups.append(workspace.name)
        if self.fault == "identity":
            raise Failure("wrong account", 77)
        return self

    async def remaining(self):
        self.checks += 1
        return self.credits

    async def submit(self, request, data):
        self.uploads.append(data)
        if self.fault == "reject":
            raise NotSubmitted("no capacity", 75)
        handle = "fc-" + str(len(self.uploads))
        self.calls[handle] = data.decode()
        if self.fault == "lost":
            raise ConnectionError
        return handle

    async def fetch(self, handle):
        self.fetched.append(handle)
        if self.fault == "fetch":
            raise TimeoutError
        if self.fault == "terminal":
            raise TerminalFailure("worker timeout")
        if self.fault == "malformed":
            return {"html": "cut short"}
        return {"html": self.calls[handle], "width": 4, "height": 6}


async def payload(page: int) -> bytes:
    return f"marker-{page}".encode()


def request(root: Path, peer: Peer, page=1, book=BOOK, accounts=None):
    cache = Cache(
        root, Router([PRIMARY, ALT] if accounts is None else accounts, peer.connect)
    )
    return asyncio.run(cache.recognize(book, page, payload))


@pytest.mark.parametrize(
    "fault,code",
    [("reject", 75), ("lost", 1), ("fetch", 1), ("malformed", 1), ("terminal", 1)],
)
def test_resume(tmp_path, fault, code):
    peer = Peer()
    peer.fault = fault
    with pytest.raises(Failure) as err:
        request(tmp_path, peer)
    assert err.value.code == code
    peer.fault = ""
    if fault == "lost":
        with pytest.raises(Failure, match="unresolved"):
            request(tmp_path, peer)
        assert peer.uploads == [b"marker-1"]
        assert request(tmp_path, peer, page=2).html == "marker-2"
    else:
        assert request(tmp_path, peer).html == "marker-1"
        assert len(peer.uploads) == (
            2 if fault in {"reject", "terminal", "malformed"} else 1
        )
        assert request(tmp_path, peer, accounts=[]).html == "marker-1"
        if fault == "fetch":
            assert peer.fetched == ["fc-1", "fc-1"]


@pytest.mark.parametrize(
    "reason,code", [("expired", 77), ("low", 75), ("identity", 77), ("scope", 77)]
)
def test_refusal_before_media(tmp_path, reason, code):
    peer = Peer()
    peer.fault = reason
    if reason == "low":
        peer.credits = Decimal("0.01")
    workspace = (
        PRIMARY
        if reason != "expired"
        else PRIMARY.model_copy(update={"verified_on": TODAY - timedelta(days=31)})
    )
    book = BOOK if reason != "scope" else BOOK.model_copy(update={"scope": ("alt",)})
    with pytest.raises(Failure) as err:
        request(tmp_path, peer, book=book, accounts=[workspace])
    assert err.value.code == code
    assert peer.uploads == []
    peer.fault = ""
    peer.credits = Decimal(10)
    assert request(tmp_path, peer).html == "marker-1"
    assert peer.uploads == [b"marker-1"]


def test_scope_change_separates_cache(tmp_path):
    peer = Peer()
    request(tmp_path, peer)
    narrowed = BOOK.model_copy(update={"scope": ("alt",)})
    request(tmp_path, peer, book=narrowed)
    assert peer.lookups == ["owner", "alt"]
    assert len(peer.uploads) == 2


def test_pin_and_check_on_next_window(tmp_path):
    peer = Peer()
    cache = Cache(tmp_path, Router([PRIMARY, ALT], peer.connect))
    book = BOOK.model_copy(update={"pages": (1, 2, 3, 4, 5)})

    async def run():
        for n in book.pages[:4]:
            await cache.recognize(book, n, payload)
        peer.credits = Decimal(0)
        with pytest.raises(Failure) as err:
            await cache.recognize(book, 5, payload)
        assert err.value.code == 75

    asyncio.run(run())
    assert len(peer.uploads) == 4 and peer.lookups == ["owner"] and peer.checks == 2


def test_waiter_cancel_does_not_cancel_owner(tmp_path):
    peer = Peer()

    async def run():
        held = asyncio.Event()
        resume = asyncio.Event()

        async def paused(page):
            held.set()
            await resume.wait()
            return await payload(page)

        cache = Cache(tmp_path, Router([PRIMARY], peer.connect))
        first = asyncio.create_task(cache.recognize(BOOK, 1, paused))
        await held.wait()
        second = asyncio.create_task(cache.recognize(BOOK, 1, payload))
        await asyncio.sleep(0)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        resume.set()
        assert await first == Layout(html="marker-1", width=4, height=6)

    asyncio.run(run())
    assert peer.uploads == [b"marker-1"]


def test_no_submission_after_concurrent_limit(tmp_path):
    peer = Peer()
    cache = Cache(tmp_path, Router([PRIMARY, ALT], peer.connect))

    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def prepare(n):
            started.set()
            await release.wait()
            return await payload(n)

        slow = asyncio.create_task(cache.recognize(BOOK, 2, prepare))
        await started.wait()
        peer.fault = "reject"
        with pytest.raises(Failure) as err:
            await cache.recognize(BOOK, 1, payload)
        assert err.value.code == 75
        peer.fault = ""
        release.set()
        with pytest.raises(Failure) as err:
            await slow
        assert err.value.code == 75

    asyncio.run(run())
    assert peer.uploads == [b"marker-1"] and peer.lookups == ["owner"]


def test_sibling_failure_preserves_accepted_call(tmp_path):
    from transcribe.host import run

    async def scenario():
        accepted = asyncio.Event()
        respond = asyncio.Event()
        failed = asyncio.Event()

        class PausingPeer(Peer):
            async def submit(self, request, data):
                handle = await super().submit(request, data)
                if data == b"marker-2":
                    accepted.set()
                    await respond.wait()
                return handle

            async def fetch(self, handle):
                if handle == "fc-1":
                    await accepted.wait()
                    failed.set()
                    raise ConnectionError
                return await super().fetch(handle)

        class Caller:
            async def media(self, page):
                return await payload(page)

            async def emit(self, done):
                pytest.fail("first page should fail")

        peer = PausingPeer()
        work = asyncio.create_task(
            run(BOOK, Cache(tmp_path, Router([PRIMARY], peer.connect)), Caller())
        )
        await failed.wait()
        await asyncio.sleep(0)
        respond.set()
        with pytest.raises(Failure, match="retrieve"):
            await work
        result = await Cache(tmp_path, Router([PRIMARY], peer.connect)).recognize(
            BOOK, 2, payload
        )
        assert result == Layout(html="marker-2", width=4, height=6)
        assert peer.uploads == [b"marker-1", b"marker-2"]

    asyncio.run(scenario())


def test_output_backpressure_does_not_block_another_caller(tmp_path):
    async def scenario():
        stalled = asyncio.Lock()
        first = Peer()
        second = Peer()
        a = Cache(tmp_path, Router([PRIMARY], first.connect), stalled)
        b = Cache(tmp_path, Router([PRIMARY], second.connect))
        started = asyncio.Event()

        async def pending():
            started.set()
            return await a.recognize(BOOK, 2, payload)

        async with stalled:
            waiting = asyncio.create_task(pending())
            await started.wait()
            result = await asyncio.wait_for(b.recognize(BOOK, 2, payload), 10)
        assert result == await waiting
        assert first.uploads == [] and second.uploads == [b"marker-2"]

    asyncio.run(scenario())


def test_waiting_caller_shares_terminal_failure_and_fresh_invocation_can_retry(
    tmp_path,
):
    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()

        class RefusingPeer(Peer):
            async def fetch(self, handle):
                entered.set()
                await release.wait()
                raise TerminalFailure("worker stopped")

        peer = RefusingPeer()

        async def caller():
            return await Cache(tmp_path, Router([PRIMARY], peer.connect)).recognize(
                BOOK, 1, payload
            )

        first = asyncio.create_task(caller())
        await entered.wait()
        second = asyncio.create_task(caller())
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(first, second, return_exceptions=True)
        assert all(
            isinstance(exc, Failure) and "worker stopped" in str(exc) for exc in results
        )
        assert peer.uploads == [b"marker-1"]
        fresh = Peer()
        result = await Cache(tmp_path, Router([PRIMARY], fresh.connect)).recognize(
            BOOK, 1, payload
        )
        assert result == Layout(html="marker-1", width=4, height=6)
        assert fresh.uploads == [b"marker-1"]

    asyncio.run(scenario())

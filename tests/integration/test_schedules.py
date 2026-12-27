"""Deterministic multi-caller async schedule tests for Cache + host.run."""

import asyncio
import fcntl
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from tests.reply_helpers import worker_reply
from transcribe.billing import Router, TerminalFailure
from transcribe.cache import Cache, Failed, Pending, read
from transcribe.config import Workspace
from transcribe.host import run
from transcribe.model import ExitCode, Failure, Layout, Request

TODAY = datetime.now(UTC).date()
PRIMARY = Workspace(
    profile="primary", name="owner", verified_on=TODAY, grant=30, spend_limit=0
)
BOOK = Request(protocol=1, kind="pdf", pages=(1, 2), digest="d" * 64)


@pytest.fixture
def contended(monkeypatch):
    blocked = asyncio.Event()
    flock = fcntl.flock

    def observed(fd, flags):
        try:
            return flock(fd, flags)
        except BlockingIOError:
            blocked.set()
            raise

    monkeypatch.setattr(fcntl, "flock", observed)
    return blocked


@pytest.mark.parametrize("second_code, third_code", [(1, 75), (75, 1)])
def test_second_wave_waiters_after_failed_entry_share_second_failure(
    tmp_path, contended, second_code, third_code
):

    async def scenario():
        uploads: list[bytes] = []
        preparing = asyncio.Event()
        release = asyncio.Event()
        key = BOOK.key(1)
        path = tmp_path / key[:2] / f"{key}.json"

        class Peer:
            async def remaining(self):
                return Decimal(10)

            async def submit(self, request, data):
                uploads.append(data)
                return f"fc-{len(uploads)}"

            async def fetch(self, call_id):
                codes: dict[str, ExitCode] = {
                    "fc-1": 1,
                    "fc-2": second_code,
                    "fc-3": third_code,
                }
                raise TerminalFailure("worker timeout", codes[call_id])

        async def connect(_w):
            return Peer()

        async def invoke(*, pause=False, transfer=None, code=1):
            async def media(page):
                if pause:
                    preparing.set()
                    await release.wait()
                return f"page-{page}".encode()

            cache = Cache(tmp_path, Router([PRIMARY], connect), transfer)
            with pytest.raises(Failure, match="worker timeout") as err:
                await cache.recognize(BOOK, 1, media)
            assert err.value.code == code

        await invoke()
        first = read(path, key)
        assert isinstance(first, Failed)

        transfer = asyncio.Lock()
        async with asyncio.TaskGroup() as group, transfer:
            group.create_task(invoke(transfer=transfer, code=second_code))
            owner = group.create_task(invoke(pause=True, code=second_code))
            await asyncio.wait_for(preparing.wait(), 5)
            waiter = group.create_task(invoke(code=second_code))
            await asyncio.wait_for(contended.wait(), 5)
            assert read(path, key) == first
            release.set()
            await owner
            await waiter
            second = read(path, key)
            assert isinstance(second, Failed)
            assert second.attempt != first.attempt
            assert first.message == second.message == "worker timeout"
            assert uploads == [b"page-1", b"page-1"]
            await invoke(code=third_code)

        assert uploads == [b"page-1"] * 3

    asyncio.run(scenario())


@pytest.mark.parametrize("interrupt", [False, True])
def test_sibling_cancel_during_submit_lets_waiting_caller_recover_without_resubmit(
    tmp_path, contended, interrupt
):
    async def scenario():
        book = BOOK.model_copy(update={"pages": (1, 2, 3)})
        uploads: list[tuple[str, bytes]] = []
        fetches: list[tuple[str, str]] = []
        p2_submitting = asyncio.Event()
        p2_finish_submit = asyncio.Event()
        p3_media = asyncio.Future[bytes]()
        calls: dict[str, tuple[Request, bytes]] = {}

        class Peer:
            def __init__(self, caller: str):
                self.caller = caller

            async def remaining(self):
                return Decimal(10)

            async def submit(self, req, data):
                uploads.append((self.caller, data))
                cid = f"fc-{len(uploads)}"
                calls[cid] = (req, data)
                if data == b"p-2":
                    p2_submitting.set()
                    await p2_finish_submit.wait()
                return cid

            async def fetch(self, call_id):
                fetches.append((self.caller, call_id))
                req, data = calls[call_id]
                if data == b"p-1":
                    await p2_submitting.wait()
                    if interrupt:
                        raise ConnectionError
                    raise TerminalFailure("p1 boom")
                return worker_reply(req, data)

        async def connect_a(_w):
            return Peer("A")

        async def connect_b(_w):
            return Peer("B")

        class CallerA:
            async def media(self, page):
                if page == 3:
                    return await p3_media
                return f"p-{page}".encode()

            async def emit(self, done):
                pytest.fail("A should fail on page 1")

        async def forbid_media_b(page: int) -> bytes:
            pytest.fail(f"Caller B unexpectedly requested media for page {page}")

        task_a = asyncio.create_task(
            run(book, Cache(tmp_path, Router([PRIMARY], connect_a)), CallerA())
        )
        try:
            # Page 3 loses its media request only once sibling cleanup has begun.
            await asyncio.wait((p3_media,), timeout=5)
            assert p3_media.cancelled()
            task_b = asyncio.create_task(
                Cache(tmp_path, Router([PRIMARY], connect_b)).recognize(
                    book, 2, forbid_media_b
                )
            )
            await asyncio.wait_for(contended.wait(), 5)
            key = book.key(2)
            entry = read(tmp_path / key[:2] / f"{key}.json", key)
            assert isinstance(entry, Pending) and entry.call is None
            if interrupt:
                assert task_a.cancel()
        finally:
            p2_finish_submit.set()

        if interrupt:
            with pytest.raises(asyncio.CancelledError):
                await task_a
        else:
            with pytest.raises(Failure, match="unit 1: p1 boom"):
                await task_a
        assert await task_b == Layout(html="p-2", width=4, height=6)
        assert uploads == [("A", b"p-1"), ("A", b"p-2")]
        assert fetches == [("A", "fc-1"), ("B", "fc-2")]

    asyncio.run(scenario())

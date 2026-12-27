"""Deterministic multi-caller async schedule tests for Cache + host.run."""

import asyncio
import fcntl
from contextlib import suppress
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from tests.reply_helpers import make_ocr_reply
from transcribe.billing import Router, TerminalFailure
from transcribe.cache import Cache, Failed, read
from transcribe.config import Workspace
from transcribe.host import run
from transcribe.model import Failure, Layout, Request, Result

TODAY = datetime.now(UTC).date()
PRIMARY = Workspace(
    profile="primary", name="owner", verified_on=TODAY, grant=30, spend_limit=0
)
BOOK = Request(protocol=1, kind="pdf", pages=(1, 2), digest="d" * 64)


def test_second_wave_waiters_after_failed_entry_share_second_failure(
    tmp_path, monkeypatch
):
    """Wave 1 writes Failed(attempt1). Wave 2 starts C and D simultaneously;
    C holds flock while disk still holds Failed(attempt1) so D reads hit == attempt1
    and blocks on flock, then C retries and writes Failed(attempt2) with the same
    message. D must distinguish Failed(attempt2) != Failed(attempt1) by attempt ID
    instead of triggering a 3rd upload."""

    async def scenario():
        uploads: list[bytes] = []
        c_holding_lock = asyncio.Event()
        release_c = asyncio.Event()
        d_blocked = asyncio.Event()
        key = BOOK.key(1)
        path = tmp_path / key[:2] / f"{key}.json"

        class Peer:
            async def remaining(self):
                return Decimal(10)

            async def submit(self, request, data):
                uploads.append(data)
                return f"fc-{len(uploads)}"

            async def fetch(self, call_id):
                raise TerminalFailure("worker timeout")

        async def media(p: int) -> bytes:
            return f"page-{p}".encode()

        # Wave 1: A fails and writes Failed(attempt1)
        p1 = Peer()
        with pytest.raises(Failure, match="worker timeout"):
            await Cache(
                tmp_path, Router([PRIMARY], lambda _w: asyncio.sleep(0, p1))
            ).recognize(BOOK, 1, media)
        attempt1 = read(path, key)
        assert isinstance(attempt1, Failed)

        # Wave 2: C acquires flock and pauses in media() BEFORE submit() overwrites
        # Failed(attempt1), so D reads hit == attempt1 and blocks on flock.
        p2 = Peer()

        async def connect(_w):
            return p2

        async def media_c(p: int) -> bytes:
            assert read(path, key) == attempt1
            c_holding_lock.set()
            await release_c.wait()
            return await media(p)

        c = asyncio.create_task(
            Cache(tmp_path, Router([PRIMARY], connect)).recognize(BOOK, 1, media_c)
        )
        try:
            await asyncio.wait_for(c_holding_lock.wait(), 5)

            real_flock = fcntl.flock

            def observed_flock(fd, flags):
                try:
                    return real_flock(fd, flags)
                except BlockingIOError:
                    d_blocked.set()
                    raise

            monkeypatch.setattr(fcntl, "flock", observed_flock)

            d = asyncio.create_task(
                Cache(tmp_path, Router([PRIMARY], connect)).recognize(BOOK, 1, media)
            )
            blocked_wait = asyncio.create_task(d_blocked.wait())
            try:
                await asyncio.wait(
                    {blocked_wait, d},
                    timeout=5,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                blocked_wait.cancel()
                with suppress(asyncio.CancelledError):
                    await blocked_wait

            assert d_blocked.is_set()
            assert read(path, key) == attempt1
        finally:
            release_c.set()

        res_c, res_d = await asyncio.gather(c, d, return_exceptions=True)
        attempt2 = read(path, key)
        assert isinstance(attempt2, Failed)
        assert attempt2.attempt != attempt1.attempt
        assert isinstance(res_c, Failure) and "worker timeout" in str(res_c)
        assert isinstance(res_d, Failure) and "worker timeout" in str(res_d)
        assert len(uploads) == 2

    asyncio.run(scenario())


def test_sibling_cancel_during_submit_lets_waiting_caller_recover_without_resubmit(
    tmp_path, monkeypatch
):
    """Caller A submits page 2 while Caller B waits for page 2.
    Page 1 fails in Caller A, cancelling page 2 mid-submit.
    Caller A shields the submit to persist Pending(call=fc-2), releases flock,
    and Caller B recovers fc-2 with zero duplicate upload."""

    async def scenario():
        uploads: list[tuple[str, bytes]] = []
        fetches: list[tuple[str, str]] = []
        p2_submitting = asyncio.Event()
        p2_finish_submit = asyncio.Event()
        p2_shield_cancelled = asyncio.Event()
        b_blocked = asyncio.Event()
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
                    raise TerminalFailure("p1 boom")
                return make_ocr_reply(req, data)

        peer_a = Peer("A")
        peer_b = Peer("B")

        async def connect_a(_w):
            return peer_a

        async def connect_b(_w):
            return peer_b

        class CallerA:
            async def media(self, page):
                return f"p-{page}".encode()

            async def emit(self, done):
                pytest.fail("A should fail on page 1")

        async def forbid_media_b(page: int) -> bytes:
            pytest.fail(f"Caller B unexpectedly requested media for page {page}")

        real_shield = asyncio.shield

        async def observed_shield(arg):
            try:
                return await real_shield(arg)
            except asyncio.CancelledError:
                p2_shield_cancelled.set()
                raise

        monkeypatch.setattr(asyncio, "shield", observed_shield)

        task_a = asyncio.create_task(
            run(BOOK, Cache(tmp_path, Router([PRIMARY], connect_a)), CallerA())
        )
        task_b: asyncio.Task[Result] | None = None
        try:
            shield_wait = asyncio.create_task(p2_shield_cancelled.wait())
            try:
                await asyncio.wait(
                    {shield_wait, task_a},
                    timeout=5,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                shield_wait.cancel()
                with suppress(asyncio.CancelledError):
                    await shield_wait
            assert p2_shield_cancelled.is_set()

            real_flock = fcntl.flock

            def observed_flock(fd, flags):
                try:
                    return real_flock(fd, flags)
                except BlockingIOError:
                    b_blocked.set()
                    raise

            monkeypatch.setattr(fcntl, "flock", observed_flock)

            # Start Caller B contending for page 2 while A drains shielded submit
            task_b = asyncio.create_task(
                Cache(tmp_path, Router([PRIMARY], connect_b)).recognize(
                    BOOK, 2, forbid_media_b
                )
            )
            blocked_wait = asyncio.create_task(b_blocked.wait())
            try:
                await asyncio.wait(
                    {blocked_wait, task_b},
                    timeout=5,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                blocked_wait.cancel()
                with suppress(asyncio.CancelledError):
                    await blocked_wait
            assert b_blocked.is_set()
        finally:
            p2_finish_submit.set()

        with pytest.raises(Failure, match="unit 1"):
            await task_a
        assert task_b is not None
        result_b = await task_b
        assert result_b == Layout(html="p-2", width=16, height=16)
        assert uploads == [("A", b"p-1"), ("A", b"p-2")]
        assert fetches == [("A", "fc-1"), ("B", "fc-2")]

    asyncio.run(scenario())

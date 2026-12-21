"""Deterministic multi-caller async schedule tests for Cache + host.run."""

import asyncio
import hashlib
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from transcribe.billing import Router, TerminalFailure
from transcribe.cache import Cache, Failed, read
from transcribe.config import Workspace
from transcribe.host import run
from transcribe.model import APP, Failure, Layout, Request

TODAY = datetime.now(UTC).date()
PRIMARY = Workspace(
    profile="primary", name="owner", verified_on=TODAY, grant=30, spend_limit=0
)
BOOK = Request(protocol=1, kind="pdf", pages=(1, 2), digest="d" * 64)


def _ok(request: Request, data: bytes) -> dict[str, object]:
    return {
        "html": data.decode(),
        "width": 16,
        "height": 16,
        "provenance": {
            "app": APP,
            "settings": request.settings,
            "revision": request.revision,
            "sha256": hashlib.sha256(data).hexdigest(),
        },
    }


def test_second_wave_waiters_after_failed_entry_share_second_failure(tmp_path):
    """Wave 1 writes Failed(attempt1). Wave 2 starts C and D simultaneously;
    C retries and fails with Failed(attempt2). D must share Failed(attempt2)
    instead of triggering a 3rd upload."""

    async def scenario():
        uploads: list[bytes] = []
        wave2_entered = asyncio.Event()
        wave2_release = asyncio.Event()

        class Peer:
            def __init__(self, gate: bool = False):
                self.gate = gate

            async def remaining(self):
                return Decimal(10)

            async def submit(self, request, data):
                uploads.append(data)
                return f"fc-{len(uploads)}"

            async def fetch(self, call_id):
                if self.gate:
                    wave2_entered.set()
                    await wave2_release.wait()
                raise TerminalFailure(f"fail-{call_id}")

        async def media(p: int) -> bytes:
            return f"page-{p}".encode()

        # Wave 1: A fails and writes Failed(attempt1)
        p1 = Peer(gate=False)
        with pytest.raises(Failure, match="fail-fc-1"):
            await Cache(
                tmp_path, Router([PRIMARY], lambda _w: asyncio.sleep(0, p1))
            ).recognize(BOOK, 1, media)
        key = BOOK.key(1)
        attempt1 = read(tmp_path / key[:2] / f"{key}.json", key)
        assert isinstance(attempt1, Failed)

        # Wave 2: C and D both read hit == attempt1, then C wins flock and fails again
        p2 = Peer(gate=True)

        async def connect(_w):
            return p2

        c = asyncio.create_task(
            Cache(tmp_path, Router([PRIMARY], connect)).recognize(BOOK, 1, media)
        )
        await wave2_entered.wait()
        d = asyncio.create_task(
            Cache(tmp_path, Router([PRIMARY], connect)).recognize(BOOK, 1, media)
        )
        await asyncio.sleep(0.15)
        wave2_release.set()
        res_c, res_d = await asyncio.gather(c, d, return_exceptions=True)
        assert isinstance(res_c, Failure) and "fail-fc-2" in str(res_c)
        assert isinstance(res_d, Failure) and "fail-fc-2" in str(res_d)
        assert len(uploads) == 2

    asyncio.run(scenario())


def test_sibling_cancel_during_submit_lets_waiting_caller_recover_without_resubmit(
    tmp_path,
):
    """Caller A submits page 2 while Caller B waits for page 2.
    Page 1 fails in Caller A, cancelling page 2 mid-submit.
    Caller A shields the submit to persist Pending(call=fc-2), releases flock,
    and Caller B recovers fc-2 with zero duplicate upload."""

    async def scenario():
        uploads: list[bytes] = []
        p2_submitting = asyncio.Event()
        p2_finish_submit = asyncio.Event()
        p1_failed = asyncio.Event()
        calls: dict[str, tuple[Request, bytes]] = {}

        class Peer:
            async def remaining(self):
                return Decimal(10)

            async def submit(self, req, data):
                uploads.append(data)
                cid = f"fc-{len(uploads)}"
                calls[cid] = (req, data)
                if data == b"p-2":
                    p2_submitting.set()
                    await p2_finish_submit.wait()
                return cid

            async def fetch(self, call_id):
                req, data = calls[call_id]
                if data == b"p-1":
                    await p2_submitting.wait()
                    p1_failed.set()
                    raise TerminalFailure("p1 boom")
                return _ok(req, data)

        peer = Peer()

        async def connect(_w):
            return peer

        class CallerA:
            async def media(self, page):
                return f"p-{page}".encode()

            async def emit(self, done):
                pytest.fail("A should fail on page 1")

        task_a = asyncio.create_task(
            run(BOOK, Cache(tmp_path, Router([PRIMARY], connect)), CallerA())
        )
        await p1_failed.wait()
        # Start Caller B contending for page 2 while A is shielded mid-submit
        task_b = asyncio.create_task(
            Cache(tmp_path, Router([PRIMARY], connect)).recognize(
                BOOK, 2, lambda p: asyncio.sleep(0, f"p-{p}".encode())
            )
        )
        await asyncio.sleep(0.15)
        p2_finish_submit.set()

        with pytest.raises(Failure, match="unit 1"):
            await task_a
        result_b = await task_b
        assert result_b == Layout(html="p-2", width=16, height=16)
        assert uploads == [b"p-1", b"p-2"]

    asyncio.run(scenario())

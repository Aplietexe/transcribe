import asyncio
import fcntl
import gc
import hashlib
import os
import struct
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from transcribe import cache as cache_mod
from transcribe.billing import NotSubmitted, Router, TerminalFailure
from transcribe.cache import Cache, Failed, Pending, read
from transcribe.config import Workspace
from transcribe.host import run
from transcribe.model import (
    APP,
    Failure,
    Layout,
    Request,
    Speech,
)

TODAY = datetime.now(UTC).date()
PRIMARY = Workspace(
    profile="primary", name="owner", verified_on=TODAY, grant=30, spend_limit=0
)
ALT = Workspace(profile="alt", name="alt", verified_on=TODAY, grant=30, spend_limit=0)
BOOK = Request(protocol=1, kind="pdf", pages=(1, 2), digest="a" * 64)


def _prov(request: Request, data: bytes, *, app: str = APP) -> dict[str, str]:
    return {
        "app": app,
        "settings": request.settings,
        "revision": request.revision,
        "sha256": hashlib.sha256(data).hexdigest(),
        "input_id": "in-1",
    }


class Peer:
    def __init__(self):
        self.lookups = []
        self.uploads = []
        self.fetched = []
        self.calls: dict[str, tuple[Request, bytes]] = {}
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
        self.calls[handle] = (request, data)
        if self.fault == "lost":
            raise ConnectionError
        return handle

    async def fetch(self, handle):
        self.fetched.append(handle)
        req, data = self.calls[handle]
        if self.fault == "fetch":
            raise TimeoutError
        if self.fault == "terminal":
            raise TerminalFailure("worker timeout")
        if self.fault == "malformed":
            return {"html": "cut short", "provenance": _prov(req, data)}
        if self.fault == "worker_error":
            return {"error": "X" * 400}
        if self.fault == "bad_provenance":
            return {
                "html": data.decode(),
                "width": 4,
                "height": 6,
                "provenance": _prov(req, data, app="wrong-app"),
            }
        if self.fault == "missing_provenance":
            return {"html": data.decode(), "width": 4, "height": 6}
        if req.kind == "speech":
            return {
                "language": "es" if req.lang == "es" else "en",
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": data.decode(), "words": []}
                ],
                "warnings": [],
                "provenance": _prov(req, data),
            }
        return {
            "html": data.decode(),
            "width": 4,
            "height": 6,
            "provenance": _prov(req, data),
        }


async def payload(page: int) -> bytes:
    return f"marker-{page}".encode()


def request(root: Path, peer: Peer, page=1, book=BOOK, accounts=None):
    cache = Cache(
        root, Router([PRIMARY, ALT] if accounts is None else accounts, peer.connect)
    )
    return asyncio.run(cache.recognize(book, page, payload))


@pytest.mark.parametrize(
    "fault,code",
    [
        ("reject", 75),
        ("lost", 1),
        ("fetch", 1),
        ("malformed", 1),
        ("terminal", 1),
        ("worker_error", 1),
        ("bad_provenance", 75),
        ("missing_provenance", 75),
    ],
)
def test_resume(tmp_path, fault, code):
    peer = Peer()
    peer.fault = fault
    with pytest.raises(Failure) as err:
        request(tmp_path, peer)
    assert err.value.code == code
    if fault == "worker_error":
        assert len(str(err.value)) == 300
    peer.fault = ""
    if fault == "lost":
        with pytest.raises(Failure, match="unresolved"):
            request(tmp_path, peer)
        assert peer.uploads == [b"marker-1"]
        assert request(tmp_path, peer, page=2).html == "marker-2"
    else:
        assert request(tmp_path, peer).html == "marker-1"
        retryable = {
            "reject",
            "terminal",
            "malformed",
            "worker_error",
            "bad_provenance",
            "missing_provenance",
        }
        assert len(peer.uploads) == (2 if fault in retryable else 1)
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

    async def scenario():
        for n in book.pages[:4]:
            await cache.recognize(book, n, payload)
        peer.credits = Decimal(0)
        with pytest.raises(Failure) as err:
            await cache.recognize(book, 5, payload)
        assert err.value.code == 75

    asyncio.run(scenario())
    assert len(peer.uploads) == 4 and peer.lookups == ["owner"] and peer.checks == 2


def test_sliding_window_cap_out_of_order_commit_and_stop_on_sibling_failure(tmp_path):
    ten_pages = Request(
        protocol=1, kind="pdf", pages=tuple(range(1, 11)), digest="c" * 64
    )

    async def scenario():
        active = 0
        peak = 0
        four_active = asyncio.Event()
        release_2_to_4 = asyncio.Event()
        page1_release = asyncio.Event()
        pages_2_to_4_done = asyncio.Event()
        finished_2_to_4: set[int] = set()
        emitted: list[int] = []

        class GatedPeer(Peer):
            async def fetch(self, handle):
                nonlocal active, peak
                _, data = self.calls[handle]
                page = int(data.decode().split("-")[1])
                active += 1
                peak = max(peak, active)
                if active == 4:
                    four_active.set()
                try:
                    if page == 1:
                        await page1_release.wait()
                    elif page in (2, 3, 4):
                        await release_2_to_4.wait()
                    res = await super().fetch(handle)
                finally:
                    active -= 1
                if page in (2, 3, 4):
                    finished_2_to_4.add(page)
                    if finished_2_to_4 == {2, 3, 4}:
                        pages_2_to_4_done.set()
                return res

        class Collector:
            async def media(self, page):
                return await payload(page)

            async def emit(self, done):
                emitted.append(done.page)

        peer = GatedPeer()
        task = asyncio.create_task(
            run(
                ten_pages, Cache(tmp_path, Router([PRIMARY], peer.connect)), Collector()
            )
        )
        await asyncio.wait_for(four_active.wait(), 5)
        assert len(peer.uploads) == 4
        release_2_to_4.set()
        await asyncio.wait_for(pages_2_to_4_done.wait(), 5)
        # Pages 2-4 are already committed on disk before page 1 emits!
        await asyncio.sleep(0.05)
        for p in (2, 3, 4):
            key = ten_pages.key(p)
            assert read(tmp_path / key[:2] / f"{key}.json", key) is not None
        assert emitted == []
        assert len(peer.uploads) == 4
        page1_release.set()
        await task
        assert peak == 4
        assert emitted == list(range(1, 11))

    asyncio.run(scenario())

    # Sibling failure on page 3 while pages 1 and 2 are running halts launching page 5
    # after page 1 emits (even while page 2 is still completing!)
    async def stop_scenario():
        page3_failed = asyncio.Event()
        page1_emitted = asyncio.Event()
        emitted: list[int] = []
        requested_pages: list[int] = []

        class FailingPeer(Peer):
            async def fetch(self, handle):
                _, data = self.calls[handle]
                page = int(data.decode().split("-")[1])
                if page == 3:
                    page3_failed.set()
                    raise TerminalFailure("page 3 boom")
                if page == 1:
                    await page3_failed.wait()
                if page == 2:
                    await page1_emitted.wait()
                    await asyncio.sleep(0.05)
                return await super().fetch(handle)

        class Collector:
            async def media(self, page):
                requested_pages.append(page)
                return await payload(page)

            async def emit(self, done):
                emitted.append(done.page)
                if done.page == 1:
                    page1_emitted.set()

        peer = FailingPeer()
        sub = tmp_path / "stop"
        with pytest.raises(Failure, match="unit 3"):
            await run(
                ten_pages, Cache(sub, Router([PRIMARY], peer.connect)), Collector()
            )
        assert emitted == [1, 2]
        assert 5 not in requested_pages
        assert b"marker-5" not in peer.uploads

    asyncio.run(stop_scenario())


def test_speech_validation_rejects_bad_worker_results_in_cache(tmp_path):
    sp_req = Request(
        protocol=1, kind="speech", pages=(1,), digest="5" * 64, lang="es", duration=5.0
    )
    bad_payloads = [
        {"html": "wrong-kind", "width": 10, "height": 10},
        {
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hi", "words": []}],
        },
        {
            "language": "es",
            "segments": [
                {"start": 2.0, "end": 3.0, "text": "b", "words": []},
                {"start": 1.0, "end": 2.0, "text": "a", "words": []},
            ],
        },
        {
            "language": "es",
            "segments": [{"start": 0.0, "end": 90.0, "text": "too late", "words": []}],
        },
    ]
    for idx, bad in enumerate(bad_payloads):
        sub = tmp_path / f"sp-{idx}"

        class BadSpeechPeer(Peer):
            payload = bad

            async def fetch(self, handle):
                req, data = self.calls[handle]
                return dict(self.payload, provenance=_prov(req, data))

        peer = BadSpeechPeer()
        with pytest.raises(Failure, match="invalid worker result"):
            request(sub, peer, book=sp_req)
        key = sp_req.key(1)
        entry = read(sub / key[:2] / f"{key}.json", key)
        assert isinstance(entry, Failed)

    # Valid speech succeeds
    ok_peer = Peer()
    res = request(tmp_path / "sp-ok", ok_peer, book=sp_req)
    assert isinstance(res, Speech) and res.language == "es"


def test_publish_enospc_preserves_state_and_logs_call_id(tmp_path, monkeypatch, capsys):
    # Failure at second publish (after Modal accepted call) logs call ID to stderr
    peer = Peer()
    real_publish = cache_mod.publish
    calls = 0

    def fail_on_second(path, entry):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(28, "No space left on device")
        return real_publish(path, entry)

    monkeypatch.setattr(cache_mod, "publish", fail_on_second)
    with pytest.raises(Failure, match="unable to save receipt fc-1"):
        request(tmp_path, peer)
    assert "accepted call fc-1 on owner could not be saved" in capsys.readouterr().err
    key = BOOK.key(1)
    assert isinstance(read(tmp_path / key[:2] / f"{key}.json", key), Pending)


def test_waiter_cancel_does_not_cancel_owner(tmp_path):
    peer = Peer()

    async def scenario():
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

    asyncio.run(scenario())
    assert peer.uploads == [b"marker-1"]


def test_no_submission_after_concurrent_limit(tmp_path):
    peer = Peer()
    cache = Cache(tmp_path, Router([PRIMARY, ALT], peer.connect))

    async def scenario():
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

    asyncio.run(scenario())
    assert peer.uploads == [b"marker-1"] and peer.lookups == ["owner"]


def test_sibling_failure_and_double_cancel_preserve_accepted_call(tmp_path):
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
        # Trigger a second cancel (like SIGTERM arriving while shield is draining)
        work.cancel()
        await asyncio.sleep(0)
        respond.set()
        with pytest.raises((Failure, asyncio.CancelledError)):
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


def test_cache_hit_defers_mkdir_until_miss(tmp_path, monkeypatch):
    peer = Peer()
    assert request(tmp_path, peer, page=1).html == "marker-1"

    mkdir_calls = 0
    real_mkdir = Path.mkdir

    def counted_mkdir(self, *args, **kwargs):
        nonlocal mkdir_calls
        mkdir_calls += 1
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", counted_mkdir)
    # Cache hit on page 1 must not invoke mkdir at all
    assert request(tmp_path, peer, page=1).html == "marker-1"
    assert mkdir_calls == 0

    # Cache miss on page 2 creates directories normally
    assert request(tmp_path, peer, page=2).html == "marker-2"
    assert mkdir_calls > 0


def test_concurrent_followers_read_complete_lock_free_and_reuse_close_inotify_fd(
    tmp_path, monkeypatch
):
    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()

        class GatedPeer(Peer):
            async def fetch(self, handle):
                entered.set()
                await release.wait()
                return await super().fetch(handle)

        peer = GatedPeer()
        owner_cache = Cache(tmp_path, Router([PRIMARY], peer.connect))
        follower_caches = [
            Cache(tmp_path, Router([PRIMARY], peer.connect)) for _ in range(5)
        ]

        lock_ex_after_release = 0
        blocked_count = 0
        target_blocked = len(follower_caches)
        all_blocked = asyncio.Event()
        released = False
        real_flock = fcntl.flock

        def tracked_flock(fd, flags):
            nonlocal blocked_count, lock_ex_after_release
            if released and (flags & fcntl.LOCK_EX):
                lock_ex_after_release += 1
            try:
                return real_flock(fd, flags)
            except BlockingIOError:
                if flags & fcntl.LOCK_EX:
                    blocked_count += 1
                    if blocked_count >= target_blocked:
                        all_blocked.set()
                raise

        monkeypatch.setattr(fcntl, "flock", tracked_flock)

        try:
            owner_task = asyncio.create_task(owner_cache.recognize(BOOK, 1, payload))
            await entered.wait()

            followers = [
                asyncio.create_task(c.recognize(BOOK, 1, payload))
                for c in follower_caches
            ]
            await asyncio.wait_for(all_blocked.wait(), 5)
            await asyncio.sleep(0)
            released = True
            release.set()

            results = await asyncio.gather(owner_task, *followers)
            expected = Layout(html="marker-1", width=4, height=6)
            assert all(res == expected for res in results)
            assert peer.uploads == [b"marker-1"]
            assert lock_ex_after_release == 0

            # On Linux, verify single shared inotify fd is reused across pages and closed cleanly
            if sys.platform == "linux":
                reused_cache = follower_caches[0]
                assert reused_cache._watcher is not None
                fd_page1 = reused_cache._watcher._fd
                assert fd_page1 >= 0

                entered.clear()
                release.clear()
                all_blocked.clear()
                blocked_count = 0
                target_blocked = 1
                released = False
                owner2 = asyncio.create_task(owner_cache.recognize(BOOK, 2, payload))
                await entered.wait()
                f2 = asyncio.create_task(reused_cache.recognize(BOOK, 2, payload))
                await asyncio.wait_for(all_blocked.wait(), 5)
                await asyncio.sleep(0)
                released = True
                release.set()
                assert await owner2 == Layout(html="marker-2", width=4, height=6)
                assert await f2 == Layout(html="marker-2", width=4, height=6)
                assert reused_cache._watcher is not None
                assert reused_cache._watcher._fd == fd_page1

                # Explicit close releases the shared inotify fd immediately
                reused_cache.close()
                with pytest.raises(OSError):
                    os.fstat(fd_page1)

                # GC finalizer closes inotify fd even if close() was never called
                gc_cache = follower_caches.pop()
                assert gc_cache._watcher is not None
                gc_fd = gc_cache._watcher._fd
                assert gc_fd >= 0
                del gc_cache
                gc.collect()
                with pytest.raises(OSError):
                    os.fstat(gc_fd)
        finally:
            owner_cache.close()
            for c in follower_caches:
                c.close()

    asyncio.run(scenario())


def test_shared_cache_same_key_cancel_keeps_sibling_waiter_watch_active(
    tmp_path, monkeypatch
):
    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()
        blocked = 0
        both_blocked = asyncio.Event()
        real_flock = fcntl.flock

        def tracked_flock(fd, flags):
            nonlocal blocked
            try:
                return real_flock(fd, flags)
            except BlockingIOError:
                if flags & fcntl.LOCK_EX:
                    blocked += 1
                    if blocked >= 2:
                        both_blocked.set()
                raise

        monkeypatch.setattr(fcntl, "flock", tracked_flock)

        class GatedPeer(Peer):
            async def fetch(self, handle):
                entered.set()
                await release.wait()
                return await super().fetch(handle)

        peer = GatedPeer()
        with (
            Cache(tmp_path, Router([PRIMARY], peer.connect)) as owner_cache,
            Cache(tmp_path, Router([PRIMARY], peer.connect)) as shared_waiter_cache,
        ):
            owner = asyncio.create_task(owner_cache.recognize(BOOK, 1, payload))
            await entered.wait()

            w1 = asyncio.create_task(shared_waiter_cache.recognize(BOOK, 1, payload))
            w2 = asyncio.create_task(shared_waiter_cache.recognize(BOOK, 1, payload))
            await asyncio.wait_for(both_blocked.wait(), 5)
            await asyncio.sleep(0)

            w1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await w1

            # Sibling waiter must still have its watch active on the shared watcher
            if sys.platform == "linux" and shared_waiter_cache._watcher is not None:
                assert len(shared_waiter_cache._watcher._waiters) == 1

            release.set()
            expected = Layout(html="marker-1", width=4, height=6)
            assert await owner == expected
            assert await w2 == expected
            assert peer.uploads == [b"marker-1"]

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["non_linux", "init_enfile", "watch_enospc"])
def test_inotify_fallback_modes_wake_cleanly_without_leaks(tmp_path, monkeypatch, mode):
    real_libc = cache_mod._load_inotify()

    class _FakeLibc:
        def inotify_init1(self, flags: int) -> int:
            if mode == "init_enfile":
                return -1
            if real_libc is not None:
                return int(real_libc.inotify_init1(flags))
            return os.open(os.devnull, os.O_RDONLY)

        def inotify_add_watch(self, fd: int, path: bytes, mask: int) -> int:
            return -1

        def inotify_rm_watch(self, fd: int, wd: int) -> int:
            return 0

    if mode == "non_linux":
        monkeypatch.setattr(sys, "platform", "darwin")
    else:
        monkeypatch.setattr(cache_mod, "_load_inotify", lambda: _FakeLibc())

    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()

        class GatedPeer(Peer):
            async def fetch(self, handle):
                entered.set()
                await release.wait()
                return await super().fetch(handle)

        peer = GatedPeer()
        with (
            Cache(tmp_path, Router([PRIMARY], peer.connect)) as owner_cache,
            Cache(tmp_path, Router([PRIMARY], peer.connect)) as waiter_cache,
        ):
            owner = asyncio.create_task(owner_cache.recognize(BOOK, 1, payload))
            await entered.wait()
            waiter = asyncio.create_task(waiter_cache.recognize(BOOK, 1, payload))
            await asyncio.sleep(0.02)
            release.set()
            expected = Layout(html="marker-1", width=4, height=6)
            assert await owner == expected
            assert await waiter == expected
            assert peer.uploads == [b"marker-1"]

            opened_fd = (
                waiter_cache._watcher._fd if waiter_cache._watcher is not None else -1
            )

        if opened_fd >= 0:
            with pytest.raises(OSError):
                os.fstat(opened_fd)

    asyncio.run(scenario())


def test_concurrent_followers_share_failed_entry_lock_free(tmp_path, monkeypatch):
    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()

        class FailingPeer(Peer):
            async def fetch(self, handle):
                entered.set()
                await release.wait()
                raise TerminalFailure("worker exploded")

        peer = FailingPeer()
        owner_cache = Cache(tmp_path, Router([PRIMARY], peer.connect))
        follower_caches = [
            Cache(tmp_path, Router([PRIMARY], peer.connect)) for _ in range(4)
        ]

        lock_ex_after_release = 0
        blocked_count = 0
        all_blocked = asyncio.Event()
        released = False
        real_flock = fcntl.flock

        def tracked_flock(fd, flags):
            nonlocal blocked_count, lock_ex_after_release
            if released and (flags & fcntl.LOCK_EX):
                lock_ex_after_release += 1
            try:
                return real_flock(fd, flags)
            except BlockingIOError:
                if flags & fcntl.LOCK_EX:
                    blocked_count += 1
                    if blocked_count >= len(follower_caches):
                        all_blocked.set()
                raise

        monkeypatch.setattr(fcntl, "flock", tracked_flock)
        try:
            owner_task = asyncio.create_task(owner_cache.recognize(BOOK, 1, payload))
            await entered.wait()
            followers = [
                asyncio.create_task(c.recognize(BOOK, 1, payload))
                for c in follower_caches
            ]
            await asyncio.wait_for(all_blocked.wait(), 5)
            await asyncio.sleep(0)
            released = True
            release.set()

            results = await asyncio.gather(
                owner_task, *followers, return_exceptions=True
            )
            assert all(
                isinstance(res, Failure) and "worker exploded" in str(res)
                for res in results
            )
            assert peer.uploads == [b"marker-1"]
            assert lock_ex_after_release == 0
        finally:
            owner_cache.close()
            for c in follower_caches:
                c.close()

    asyncio.run(scenario())


def test_lock_watcher_overflow_and_read_error_wake_waiters():
    watcher = cache_mod._LockWatcher()
    r_fd, w_fd = os.pipe()
    os.set_blocking(r_fd, False)
    watcher._fd = r_fd
    ev1 = asyncio.Event()
    ev2 = asyncio.Event()
    watcher._waiters = {1: {ev1}, 2: {ev2}}
    try:
        # IN_Q_OVERFLOW (wd=-1) must wake every registered waiter
        os.write(w_fd, struct.pack("=iIII", -1, cache_mod._IN_Q_OVERFLOW, 0, 0))
        watcher._on_readable()
        assert ev1.is_set() and ev2.is_set()

        # OSError during os.read must close the broken watcher and wake waiters
        ev1.clear()
        os.close(r_fd)
        watcher._on_readable()
        assert ev1.is_set()
        assert watcher._fd == -1
        assert watcher._waiters == {}
    finally:
        watcher.close()
        os.close(w_fd)

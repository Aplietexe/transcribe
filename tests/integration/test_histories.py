"""Persistent multi-workspace, multi-fault RuleBasedStateMachine for Cache + Router."""

from __future__ import annotations

import asyncio
import hashlib
import os
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import event, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
)

from transcribe.billing import NotSubmitted, Router, TerminalFailure
from transcribe.cache import Cache, Complete, Failed, Pending, read
from transcribe.config import Workspace
from transcribe.model import APP, Failure, Layout, Request, Speech

pytestmark = pytest.mark.timeout(360)

BASE_DAY = date(2026, 12, 20)


class MultiWorkspaceLedger:
    """Independent provider ledger tracking attempts, accepted calls, and workspaces."""

    def __init__(self) -> None:
        self.credits: dict[str, Decimal] = {
            "owner": Decimal("25.00"),
            "alt": Decimal("25.00"),
        }
        self.fault: str = "ok"
        self.accepted_per_key: dict[str, list[tuple[str, str]]] = {}
        self.terminal_per_key: dict[str, int] = {}
        self.calls: dict[str, tuple[str, Request, bytes, str]] = {}
        self._seq = 0

    def account_for(self, workspace: Workspace) -> _WorkspaceAccount:
        return _WorkspaceAccount(self, workspace.name)


class _WorkspaceAccount:
    def __init__(self, ledger: MultiWorkspaceLedger, name: str) -> None:
        self.ledger = ledger
        self.name = name

    async def remaining(self) -> Decimal:
        return self.ledger.credits[self.name]

    async def submit(self, request: Request, data: bytes) -> str:
        key = request.key(request.pages[0])
        if self.ledger.fault == "not_submitted_75":
            raise NotSubmitted("capacity exhausted", 75)
        if self.ledger.fault == "not_submitted_77":
            raise NotSubmitted("auth refused", 77)
        self.ledger._seq += 1
        call_id = f"fc-{self.ledger._seq}"
        self.ledger.calls[call_id] = (self.name, request, data, key)
        self.ledger.accepted_per_key.setdefault(key, []).append((self.name, call_id))
        if self.ledger.fault == "lost_submit":
            raise ConnectionError("lost reply after acceptance")
        return call_id

    async def fetch(self, call_id: str) -> object:
        ws, req, data, key = self.ledger.calls[call_id]
        assert ws == self.name, (
            f"cross-workspace fetch: {self.name} fetched {ws}'s call"
        )
        if self.ledger.fault == "fetch_disconnect":
            raise ConnectionError("transient disconnect")
        if self.ledger.fault == "fetch_terminal":
            self.ledger.terminal_per_key[key] = (
                self.ledger.terminal_per_key.get(key, 0) + 1
            )
            raise TerminalFailure("worker timed out")
        if self.ledger.fault == "worker_error":
            self.ledger.terminal_per_key[key] = (
                self.ledger.terminal_per_key.get(key, 0) + 1
            )
            return {"error": "output still repeats after retry"}
        prov = {
            "app": APP,
            "settings": req.settings,
            "revision": req.revision,
            "sha256": hashlib.sha256(data).hexdigest(),
            "input_id": f"in-{call_id}",
        }
        if req.kind == "speech":
            return {
                "language": "es" if req.lang == "es" else "en",
                "segments": [
                    {"start": 0.0, "end": 1.0, "text": data.decode(), "words": []}
                ],
                "warnings": [],
                "provenance": prov,
            }
        return {"width": 64, "height": 64, "html": data.decode(), "provenance": prov}


SESSION_SCOPES: dict[int, tuple[str, ...] | None] = {
    0: None,
    1: ("owner",),
    2: ("alt",),
}


def _temp_dir() -> TemporaryDirectory[str]:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK):
        return TemporaryDirectory(prefix="transcribe-histories-", dir=shm)
    return TemporaryDirectory(prefix="transcribe-histories-")


class Histories(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.root = _temp_dir()
        self.runner = asyncio.Runner()
        self.ledger = MultiWorkspaceLedger()
        self.day_offset = 0
        self.mono = 0.0
        self.owner_verified_day = 0
        # Abstract model state per cache key:
        # "absent" | "unresolved" | ("pending", ws, call_id) | "failed" | ("complete", marker)
        self.model_state: dict[str, str | tuple[str, ...]] = {}
        self.requests: dict[str, tuple[Request, bytes]] = {}
        self.sessions: dict[int, tuple[Cache, Router]] = {}
        for sid in SESSION_SCOPES:
            self._reset_session(sid)

    def _workspaces(self) -> list[Workspace]:
        return [
            Workspace(
                profile="primary",
                name="owner",
                verified_on=BASE_DAY + timedelta(days=self.owner_verified_day),
                grant=30,
                spend_limit=0,
            ),
            Workspace(
                profile="alt",
                name="alt",
                verified_on=BASE_DAY,
                grant=30,
                spend_limit=0,
            ),
        ]

    def _fresh_cache(self) -> Cache:
        async def connect(w: Workspace):
            return self.ledger.account_for(w)

        router = Router(
            self._workspaces(),
            connect,
            today=lambda: BASE_DAY + timedelta(days=self.day_offset),
            clock=lambda: self.mono,
        )
        return Cache(Path(self.root.name), router)

    def _reset_session(self, sid: int) -> None:
        cache = self._fresh_cache()
        self.sessions[sid] = (cache, cache.router)

    def teardown(self) -> None:
        # Liveness check: clear all faults, restore credits/date ->
        # every previously touched non-unresolved key MUST complete cleanly
        # in a fresh invocation!
        try:
            self.ledger.fault = "ok"
            self.ledger.credits["owner"] = Decimal("25.00")
            self.ledger.credits["alt"] = Decimal("25.00")
            self.day_offset = 0
            self.owner_verified_day = 0
            for key, (req, data) in self.requests.items():
                if self.model_state.get(key) == "unresolved":
                    continue

                async def media(_p: int, raw: bytes = data) -> bytes:
                    return raw

                res = self.runner.run(
                    self._fresh_cache().recognize(req, req.pages[0], media)
                )
                if isinstance(res, Layout):
                    assert res.html == data.decode()
                else:
                    assert (
                        isinstance(res, Speech)
                        and res.segments[0].text == data.decode()
                    )
        finally:
            self.runner.close()
            self.root.cleanup()

    @precondition(lambda self: bool(self.requests))
    @rule(
        data=st.data(),
        fault=st.sampled_from(
            [
                "ok",
                "ok",
                "ok",
                "fetch_disconnect",
                "fetch_terminal",
                "worker_error",
            ]
        ),
    )
    def reinvoke_existing(self, data, fault):
        """Re-issue a previously seen key to exercise pending recovery, failed retry, and cache hits."""
        key = data.draw(st.sampled_from(sorted(self.requests)))
        req, raw = self.requests[key]
        sid = next(s for s, sc in SESSION_SCOPES.items() if sc == req.scope)
        self.ledger.fault = fault
        unit_page = req.pages[0]
        prev = self.model_state.get(key, "absent")
        before_accepted = len(self.ledger.accepted_per_key.get(key, []))
        cache, _ = self.sessions[sid]

        async def media(_p: int) -> bytes:
            return raw

        try:
            res = self.runner.run(cache.recognize(req, unit_page, media))
        except Failure as exc:
            event(f"reinvoke:failure:{fault}:code={exc.code}")
            after_accepted = len(self.ledger.accepted_per_key.get(key, []))
            if prev == "unresolved":
                assert after_accepted == before_accepted
                assert "unresolved" in str(exc)
            elif isinstance(prev, tuple) and prev[0] == "pending":
                assert after_accepted == before_accepted
                if fault in ("fetch_terminal", "worker_error"):
                    self.model_state[key] = "failed"
                else:
                    assert "retrieve" in str(exc) or "stopped" in str(exc)
            elif after_accepted > before_accepted:
                ws, cid = self.ledger.accepted_per_key[key][-1]
                if fault in ("fetch_terminal", "worker_error"):
                    self.model_state[key] = "failed"
                elif fault == "fetch_disconnect":
                    self.model_state[key] = ("pending", ws, cid)
        else:
            event(f"reinvoke:success:{prev if isinstance(prev, str) else prev[0]}")
            if isinstance(res, Layout):
                assert res.html == raw.decode()
            else:
                assert isinstance(res, Speech) and res.segments[0].text == raw.decode()
            if isinstance(prev, tuple) and prev[0] in ("complete", "pending"):
                assert len(self.ledger.accepted_per_key.get(key, [])) == before_accepted
            self.model_state[key] = ("complete", raw.decode())

    @rule(
        sid=st.sampled_from([0, 1, 2]),
        kind=st.sampled_from(["pdf", "speech"]),
        page=st.integers(1, 3),
        version=st.sampled_from(["a", "b"]),
        lang=st.sampled_from(["auto", "es", "en"]),
        fault=st.sampled_from(
            [
                "ok",
                "ok",
                "ok",
                "not_submitted_75",
                "not_submitted_77",
                "lost_submit",
                "fetch_disconnect",
                "fetch_terminal",
                "worker_error",
            ]
        ),
    )
    def invoke(self, sid, kind, page, version, lang, fault):
        self.ledger.fault = fault
        scope = SESSION_SCOPES[sid]
        if kind == "speech":
            req = Request(
                protocol=1,
                kind="speech",
                digest=version * 64,
                pages=(1,),
                lang=lang,
                scope=scope,
                duration=10.0,
            )
            unit_page = 1
            marker = f"sp-{version}-{lang}-{scope}"
        else:
            req = Request(
                protocol=1,
                kind="pdf",
                digest=version * 64,
                pages=(page,),
                scope=scope,
            )
            unit_page = page
            marker = f"pdf-{version}-{page}-{scope}"

        key = req.key(unit_page)
        data = marker.encode()
        self.requests[key] = (req, data)
        prev = self.model_state.get(key, "absent")
        before_accepted = len(self.ledger.accepted_per_key.get(key, []))
        cache, _ = self.sessions[sid]

        async def media(_p: int) -> bytes:
            return data

        try:
            res = self.runner.run(cache.recognize(req, unit_page, media))
        except Failure as exc:
            event(f"failure:{fault}:code={exc.code}")
            after_accepted = len(self.ledger.accepted_per_key.get(key, []))
            if prev == "unresolved":
                assert after_accepted == before_accepted
                assert "unresolved" in str(exc)
            elif isinstance(prev, tuple) and prev[0] == "pending":
                assert after_accepted == before_accepted
                if exc.code == 77:
                    # Scope excluded the pending workspace
                    pass
                elif fault in ("fetch_terminal", "worker_error"):
                    self.model_state[key] = "failed"
                else:
                    assert "retrieve" in str(exc) or "stopped" in str(exc)
            else:
                if after_accepted > before_accepted:
                    ws, cid = self.ledger.accepted_per_key[key][-1]
                    if fault == "lost_submit":
                        self.model_state[key] = "unresolved"
                    elif fault in ("fetch_terminal", "worker_error"):
                        self.model_state[key] = "failed"
                    elif fault == "fetch_disconnect":
                        self.model_state[key] = ("pending", ws, cid)
                elif fault in ("not_submitted_75", "not_submitted_77"):
                    self.model_state[key] = "failed"
        else:
            event(f"success:{prev if isinstance(prev, str) else prev[0]}")
            if isinstance(res, Layout):
                assert res.html == marker
            else:
                assert isinstance(res, Speech) and res.segments[0].text == marker
            if isinstance(prev, tuple) and prev[0] in ("complete", "pending"):
                assert len(self.ledger.accepted_per_key.get(key, [])) == before_accepted
            self.model_state[key] = ("complete", marker)

    @rule(
        owner_credit=st.sampled_from([Decimal("0.00"), Decimal("25.00")]),
        alt_credit=st.sampled_from([Decimal("0.00"), Decimal("25.00")]),
        owner_verified=st.sampled_from([0, -35]),
        advance_sec=st.sampled_from([0.0, 30.0, 65.0]),
        sid=st.sampled_from([0, 1, 2]),
    )
    def adjust_environment(
        self, owner_credit, alt_credit, owner_verified, advance_sec, sid
    ):
        self.ledger.credits["owner"] = owner_credit
        self.ledger.credits["alt"] = alt_credit
        self.owner_verified_day = owner_verified
        self.mono += advance_sec
        self._reset_session(sid)

    @invariant()
    def never_submits_twice_without_definitive_failure(self):
        for key, accepted in self.ledger.accepted_per_key.items():
            terminal = self.ledger.terminal_per_key.get(key, 0)
            assert len(accepted) <= 1 + terminal, (
                f"duplicate submission for {key}: accepted={accepted}, terminal={terminal}"
            )
            disk = read(Path(self.root.name) / key[:2] / f"{key}.json", key)
            st_val = self.model_state.get(key)
            if st_val == "unresolved":
                assert isinstance(disk, Pending) and disk.call is None
            elif isinstance(st_val, tuple) and st_val[0] == "complete":
                assert isinstance(disk, Complete)
            elif st_val == "failed":
                assert isinstance(disk, Failed)


TestHistories = Histories.TestCase
TestHistories.settings = settings(
    max_examples=50, stateful_step_count=18, deadline=None, derandomize=True
)

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, rule

from transcribe.billing import Router
from transcribe.cache import Cache
from transcribe.config import Workspace
from transcribe.model import Failure, Layout, Request

pytestmark = pytest.mark.timeout(360)


class Histories(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.root = TemporaryDirectory()
        self.published = set()
        self.pending = set()
        self.calls = []
        self.responses = {}
        self.workspace = Workspace(
            profile="test",
            name="owner",
            verified_on=datetime.now(UTC).date(),
            grant=30,
            spend_limit=0,
        )

    def teardown(self):
        self.root.cleanup()

    async def connect(self, workspace):
        return self

    async def remaining(self):
        return Decimal(12)

    async def submit(self, request, data):
        self.calls.append(data)
        handle = f"fc-{len(self.calls)}"
        self.responses[handle] = data.decode()
        return handle

    async def fetch(self, handle):
        if self.disconnect:
            raise ConnectionError
        return {"width": 64, "height": 64, "html": self.responses[handle]}

    @rule(
        page=st.integers(1, 3),
        version=st.sampled_from(["a", "b"]),
        disconnect=st.booleans(),
        owner=st.booleans(),
    )
    def invoke(self, page, version, disconnect, owner):
        self.disconnect = disconnect
        unit = (page, version, owner)
        before = len(self.calls)
        req = Request(
            protocol=1,
            kind="pdf",
            digest=version * 64,
            pages=(page,),
            scope=("owner",) if owner else None,
        )

        async def payload(n):
            return f"{version}-{n}-{owner}".encode()

        cache = Cache(Path(self.root.name), Router([self.workspace], self.connect))
        expected = before + int(unit not in self.pending | self.published)
        try:
            result = asyncio.run(cache.recognize(req, page, payload))
        except Failure as e:
            assert disconnect and unit not in self.published and "retrieve" in str(e)
            self.pending.add(unit)
        else:
            assert not disconnect or unit in self.published
            assert (
                isinstance(result, Layout)
                and result.html == f"{version}-{page}-{owner}"
            )
            self.published.add(unit)
            self.pending.discard(unit)
        assert len(self.calls) == expected


TestHistories = Histories.TestCase
TestHistories.settings = settings(
    max_examples=24, stateful_step_count=12, deadline=None
)

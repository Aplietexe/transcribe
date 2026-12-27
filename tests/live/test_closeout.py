"""Opt-in live closeout verification: scale-to-zero and $0 billed."""

from __future__ import annotations

import asyncio
import time
from contextlib import AsyncExitStack

import modal
import pytest

from transcribe.config import settings
from transcribe.model import APP
from transcribe.provider import ModalAccount


@pytest.mark.timeout(600)
def test_live_workspaces_idle_and_zero_billed():
    cfg = settings()
    assert cfg.workspace, "no enrolled workspaces found"

    async def verify() -> None:
        async with AsyncExitStack() as stack:
            for ws in cfg.workspace:
                acct = await ModalAccount.connect(ws, stack)
                # remaining() fails with exit 77 if billed_cost != 0 or Plan Cost != 0
                credit = await acct.remaining()
                assert credit >= 0

                # Wait for deployed OCR and Speech workers to scale back to zero
                deadline = time.monotonic() + 360
                for worker_name in ("OCR", "Speech"):
                    cls = modal.Cls.from_name(
                        APP, worker_name, client=acct.client, environment_name="main"
                    )
                    await cls.hydrate.aio()
                    method = cls().recognize
                    while True:
                        stats = await method.get_current_stats.aio()
                        if (
                            stats.num_total_runners == 0
                            and stats.backlog == 0
                            and stats.num_running_inputs == 0
                        ):
                            break
                        if time.monotonic() >= deadline:
                            raise AssertionError(
                                f"{ws.name}/{worker_name} not idle: "
                                f"runners={stats.num_total_runners}, "
                                f"backlog={stats.backlog}, "
                                f"running={stats.num_running_inputs}"
                            )
                        await asyncio.sleep(10)

    asyncio.run(verify())

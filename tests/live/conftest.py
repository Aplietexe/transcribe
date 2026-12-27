import asyncio
import os
import time
from collections.abc import Iterator
from contextlib import AsyncExitStack

import modal
import pytest

from transcribe.config import Settings, settings
from transcribe.model import APP
from transcribe.provider import ModalAccount


@pytest.fixture(scope="session", autouse=True)
def require_live() -> None:
    if os.environ.get("TRANSCRIBE_LIVE") != "synthetic-l4":
        pytest.fail("live suite requires TRANSCRIBE_LIVE=synthetic-l4")


@pytest.fixture(scope="session")
def live_settings() -> Iterator[Settings]:
    enrolled = settings()
    assert enrolled.workspace, "no enrolled workspaces found"
    yield enrolled
    asyncio.run(_closeout(enrolled))


async def _closeout(live_settings: Settings) -> None:
    async with asyncio.timeout(600), AsyncExitStack() as stack:
        for ws in live_settings.workspace:
            account = await ModalAccount.connect(ws, stack)
            deadline = time.monotonic() + 360
            for name in ("OCR", "Speech"):
                cls = modal.Cls.from_name(
                    APP, name, client=account.client, environment_name="main"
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
                        pytest.fail(f"{ws.name}/{name} not idle: {stats}")
                    await asyncio.sleep(10)

            credit = await account.remaining()
            assert credit >= 0
            print(ws.name, "idle, reported remaining credit", credit, flush=True)

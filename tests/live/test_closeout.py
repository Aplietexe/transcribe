"""Opt-in live closeout verification: scale-to-zero, $0 billed, and worker provenance."""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
from contextlib import AsyncExitStack
from io import BytesIO

import modal
import pytest
from PIL import Image

from tests.fakes.audio import speech_flac
from transcribe.billing import Router
from transcribe.model import (
    APP,
    ASR,
    OCR,
    OCR_SETTINGS,
    SPEECH_SETTINGS,
    Provenance,
    Request,
)
from transcribe.provider import ModalAccount


@pytest.mark.timeout(600)
def test_live_workspaces_idle_and_zero_billed(live_settings):
    cfg = live_settings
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


@pytest.mark.timeout(900)
def test_live_worker_provenance_contract(live_settings, tmp_path):
    if os.environ.get("TRANSCRIBE_CHECK_PROVENANCE") != "1":
        pytest.skip("set TRANSCRIBE_CHECK_PROVENANCE=1 after deploying updated workers")

    (workspace,) = live_settings.workspace
    buf = BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, format="PNG")
    png = buf.getvalue()
    silence = speech_flac(tmp_path, bytes(16000 * 2))

    async def verify() -> None:
        async with AsyncExitStack() as stack:

            async def connect(route):
                return await ModalAccount.connect(route, stack)

            router = Router([workspace], connect)
            for data, kind, revision, expected_settings in (
                (png, "image", OCR, OCR_SETTINGS),
                (silence, "speech", ASR, SPEECH_SETTINGS),
            ):
                digest = hashlib.sha256(data).hexdigest()
                req = Request(
                    protocol=1,
                    digest=digest,
                    kind=kind,
                    audio_format="flac" if kind == "speech" else None,
                    pages=(1,),
                    lang="en" if kind == "speech" else "auto",
                    duration=1.0 if kind == "speech" else 0.0,
                )
                _, account = await router.choose(req)
                raw = await account.fetch(await account.submit(req, data))
                assert isinstance(raw, dict)
                provenance = Provenance.model_validate(raw["provenance"])
                assert provenance.app == APP
                assert provenance.revision == revision
                assert provenance.settings == expected_settings
                assert provenance.sha256 == digest

    asyncio.run(verify())

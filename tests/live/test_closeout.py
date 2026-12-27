"""Opt-in live closeout verification: scale-to-zero, $0 billed, and worker provenance."""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import AsyncExitStack
from io import BytesIO

import modal
import pytest
from PIL import Image

from tests.fakes.audio import speech_flac
from transcribe.config import settings
from transcribe.model import APP, ASR, OCR, OCR_SETTINGS, SPEECH_SETTINGS, Request
from transcribe.provider import ModalAccount


@pytest.mark.timeout(600)
def test_live_workspaces_idle_and_zero_billed():
    if os.environ.get("TRANSCRIBE_LIVE") != "synthetic-l4":
        pytest.fail("closeout requires TRANSCRIBE_LIVE=synthetic-l4")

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


@pytest.mark.timeout(900)
def test_live_worker_provenance_contract(tmp_path):
    """Optionally verify live deployed OCR & Speech workers echo expected provenance."""
    if os.environ.get("TRANSCRIBE_LIVE") != "synthetic-l4":
        pytest.fail("provenance check requires TRANSCRIBE_LIVE=synthetic-l4")
    if os.environ.get("TRANSCRIBE_CHECK_PROVENANCE") != "1":
        pytest.skip("set TRANSCRIBE_CHECK_PROVENANCE=1 after deploying updated workers")

    cfg = settings()
    ws = cfg.workspace[0]

    buf = BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, format="PNG")
    png = buf.getvalue()
    ocr_req = Request(protocol=1, digest="a" * 64, kind="image", pages=(1,))
    speech_req = Request(
        protocol=1,
        digest="b" * 64,
        kind="speech",
        audio_format="flac",
        pages=(1,),
        lang="en",
        duration=1.0,
    )
    silence = speech_flac(tmp_path, bytes(16000 * 2))

    async def verify() -> None:
        async with AsyncExitStack() as stack:
            acct = await ModalAccount.connect(ws, stack)

            ocr_cid = await acct.submit(ocr_req, png)
            ocr_raw = await acct.fetch(ocr_cid)
            assert isinstance(ocr_raw, dict)
            ocr_prov = ocr_raw.get("provenance")
            assert isinstance(ocr_prov, dict)
            assert ocr_prov["app"] == APP
            assert ocr_prov["revision"] == OCR
            assert ocr_prov["settings"] == OCR_SETTINGS

            sp_cid = await acct.submit(speech_req, silence)
            sp_raw = await acct.fetch(sp_cid)
            assert isinstance(sp_raw, dict)
            sp_prov = sp_raw.get("provenance")
            assert isinstance(sp_prov, dict)
            assert sp_prov["app"] == APP
            assert sp_prov["revision"] == ASR
            assert sp_prov["settings"] == SPEECH_SETTINGS

    asyncio.run(verify())

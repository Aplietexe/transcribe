"""Verify provenance on the deployed OCR and speech workers."""

from __future__ import annotations

import asyncio
import hashlib
import os
from contextlib import AsyncExitStack
from io import BytesIO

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


@pytest.fixture(scope="session", autouse=True)
def require_provenance(require_live: None) -> None:
    if os.environ.get("TRANSCRIBE_CHECK_PROVENANCE") != "1":
        pytest.skip("set TRANSCRIBE_CHECK_PROVENANCE=1 after deploying updated workers")


@pytest.mark.timeout(900, func_only=True)
def test_live_worker_provenance_contract(live_settings, tmp_path):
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

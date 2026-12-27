"""Exercise automatic language selection after a long silent intro on the deployed L4."""

import asyncio
import hashlib
import os
import wave
from contextlib import AsyncExitStack
from pathlib import Path

import pytest

from tests.fakes.audio import speech_flac
from transcribe.billing import Router
from transcribe.cache import Cache
from transcribe.config import settings
from transcribe.model import Request, Speech


@pytest.mark.timeout(1000)
def test_switch_languages_with_silence(tmp_path):
    if os.environ.get("TRANSCRIBE_LIVE") != "synthetic-l4":
        pytest.fail("explicit live opt-in required")
    from transcribe.provider import ModalAccount

    (workspace,) = settings().workspace
    inputs = []
    for lang, marker in [("es", "libro"), ("en", "page")]:
        file = Path(os.environ["TRANSCRIBE_FIXTURES"]) / (lang + ".wav")
        with wave.open(str(file)) as source:
            assert (
                source.getframerate(),
                source.getsampwidth(),
                source.getnchannels(),
            ) == (16000, 2, 1)
            assert 3 <= source.getnframes() / 16000 <= 20
            pcm = source.readframes(source.getnframes())
        lead = 32 if lang == "es" else 0
        inputs.append((lang, marker, lead, bytes(lead * 32000) + pcm))

    async def run():
        async with AsyncExitStack() as lifetime:

            async def connect(route):
                return await ModalAccount.connect(route, lifetime)

            for lang, marker, lead, pcm in inputs:
                recording = speech_flac(tmp_path, pcm)

                async def media(page, data=recording):
                    return data

                duration = len(pcm) / 32000
                request = Request(
                    protocol=1,
                    digest=hashlib.sha256(pcm).hexdigest(),
                    kind="speech",
                    audio_format="flac",
                    pages=(1,),
                    duration=duration,
                )
                result = await Cache(tmp_path, Router([workspace], connect)).recognize(
                    request, 1, media
                )
                assert isinstance(result, Speech)
                assert result.language == lang
                assert marker in " ".join(s.text for s in result.segments).lower()
                words = [word for s in result.segments for word in s.words]
                assert len(words) > 10
                assert lead - 0.5 <= words[0].start <= lead + 2
                assert duration - 2 <= words[-1].end <= duration + 0.25
                print(
                    workspace.name,
                    lang,
                    len(words),
                    words[0].start,
                    words[-1].end,
                    flush=True,
                )

    asyncio.run(run())

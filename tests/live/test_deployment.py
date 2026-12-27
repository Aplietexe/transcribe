"""Opt-in live Modal deployment test (gated behind TRANSCRIBE_LIVE=synthetic-l4)."""

import asyncio
import json
import os
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from decimal import Decimal
from pathlib import Path

import pytest

from tests.eval.test_quality_replay import detect_internal_speech_omissions
from transcribe.config import Settings
from transcribe.provider import ModalAccount


async def _snapshot_credits(cfg: Settings) -> dict[str, Decimal]:
    credits: dict[str, Decimal] = {}
    async with AsyncExitStack() as stack:
        for ws in cfg.workspace:
            acct = await ModalAccount.connect(ws, stack)
            credits[ws.name] = await acct.remaining()
    return credits


@pytest.mark.timeout(2000, func_only=True)
def test_deployed_workers(tmp_path, live_settings):
    fixtures = Path(os.environ["TRANSCRIBE_FIXTURES"]).resolve()
    binary = Path(os.environ["TRANSCRIBE_BIN"]).resolve(strict=True)
    budget = Decimal(os.environ.get("TRANSCRIBE_LIVE_BUDGET", "2.00"))
    assert all((fixtures / name).is_file() for name in ["book.pdf", "en.wav", "es.wav"])

    before = asyncio.run(_snapshot_credits(live_settings))

    env = dict(os.environ, XDG_CACHE_HOME=str(tmp_path / "cache"))

    def invoke(*args):
        proc = subprocess.run(
            [binary, "--jsonl", *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            check=False,
            timeout=1450,
        )
        assert proc.returncode == 0, proc.stderr
        return [json.loads(line) for line in proc.stdout.splitlines()]

    def check(pages, expected):
        records = invoke("--pages", pages, fixtures / "book.pdf")
        assert [r["page"] for r in records] == expected
        for r, i in zip(records, expected, strict=True):
            assert ["ALPHA", "BRAVO", "CHARLIE", "DELTA"][i - 1] in r["text"].upper()
        return records

    with ThreadPoolExecutor(max_workers=3) as executor:
        left = executor.submit(check, "1-2", [1, 2])
        right = executor.submit(check, "2-4", [2, 3, 4])
        speech = executor.submit(invoke, "--lang", "es", fixtures / "es.wav")
        es = speech.result()
        en = invoke(fixtures / "en.wav")
        a, b = left.result(), right.result()
    for transcript, lang, words, expected_words in [
        (en, "en", ("book", "page", "friday"), 30),
        (es, "es", ("libro", "página", "ciudad"), 32),
    ]:
        assert transcript and all(
            s["language"] == lang and s["start"] <= s["end"] for s in transcript
        )
        text = " ".join(s["text"] for s in transcript).lower()
        assert all(word in text for word in words)
        assert sum(len(s["words"]) for s in transcript) > 10
        with wave.open(str(fixtures / f"{lang}.wav")) as source:
            duration_s = source.getnframes() / source.getframerate()
        assert (
            detect_internal_speech_omissions(
                duration_s,
                transcript,
                max_gap_s=3.0,
                expected_words=expected_words,
            )
            == []
        )

    empty_home = tmp_path / "empty-home"
    empty_home.mkdir()
    env = {
        "HOME": str(empty_home),
        "PATH": os.environ["PATH"],
        "XDG_CACHE_HOME": env["XDG_CACHE_HOME"],
    }
    assert check("1-4", [1, 2, 3, 4]) == a + b[1:]
    assert a[1] == b[0]

    after = asyncio.run(_snapshot_credits(live_settings))
    for name, start_credit in before.items():
        spent = start_credit - after[name]
        assert spent <= budget, f"workspace {name} spent ${spent} > budget ${budget}"

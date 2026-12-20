"""Requires a dedicated invocation with synthetic English and Spanish fixtures."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


@pytest.mark.timeout(2000)
def test_deployed_workers(tmp_path):
    if os.environ.get("TRANSCRIBE_LIVE") != "synthetic-l4":
        pytest.fail(
            "live suite requires TRANSCRIBE_LIVE=synthetic-l4 and synthetic fixtures"
        )
    fixtures = Path(os.environ["TRANSCRIBE_FIXTURES"]).resolve()
    binary = Path(os.environ["TRANSCRIBE_BIN"]).resolve(strict=True)
    assert all((fixtures / name).is_file() for name in ["book.pdf", "en.wav", "es.wav"])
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
    for transcript, lang, words in [
        (en, "en", ("book", "page", "friday")),
        (es, "es", ("libro", "página", "ciudad")),
    ]:
        assert transcript and all(
            s["language"] == lang and s["start"] <= s["end"] for s in transcript
        )
        text = " ".join(s["text"] for s in transcript).lower()
        assert all(word in text for word in words)
        assert sum(len(s["words"]) for s in transcript) > 10
    env["XDG_CONFIG_HOME"] = str(tmp_path / "no-credentials")
    assert check("1-4", [1, 2, 3, 4]) == a + b[1:]
    assert a[1] == b[0]

"""Offline ($0) speech omission scorer and saved Chandra OCR replay."""

from __future__ import annotations

import itertools
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from transcribe.model import Segment, Word
from transcribe.render import markdown

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def normalize_words(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text).lower()
    return re.findall(r"[^\W_]+", norm, flags=re.UNICODE)


def detect_internal_speech_omissions(
    duration_s: float,
    segments: list[Segment] | list[dict[str, Any]],
    *,
    max_gap_s: float = 20.0,
    expected_words: int | None = None,
    min_word_recall: float = 0.85,
) -> list[str]:
    """Detect silent middle drops (like WhisperX returning 210/300 words while hitting last_s)."""
    findings: list[str] = []
    spans: list[tuple[float, float]] = []
    word_count = 0
    for seg in segments:
        if isinstance(seg, Segment):
            start, end = seg.start, seg.end
            words = seg.words
            text = seg.text
        else:
            start, end = float(seg["start"]), float(seg["end"])
            words = seg.get("words") or []
            text = str(seg.get("text", ""))
        spans.append((start, end))
        word_count += len(words) if words else len(normalize_words(text))

    spans.sort()
    for (prev_start, prev_end), (next_start, _next_end) in itertools.pairwise(spans):
        gap = next_start - prev_end
        if gap > max_gap_s and prev_end >= prev_start:
            findings.append(
                f"internal speech gap of {gap:.2f}s between {prev_end:.2f}s and {next_start:.2f}s"
            )
    if spans and duration_s > 0:
        if spans[0][0] > max_gap_s:
            findings.append(f"leading silence/omission of {spans[0][0]:.2f}s")
        tail_gap = duration_s - spans[-1][1]
        if tail_gap > max_gap_s:
            findings.append(f"trailing omission of {tail_gap:.2f}s")
    if expected_words and expected_words > 0:
        recall = word_count / expected_words
        if recall < min_word_recall:
            findings.append(
                f"word recall {word_count}/{expected_words} ({recall:.1%}) below {min_word_recall:.0%}"
            )
    return findings


def test_scorer_catches_internal_speech_omission_with_intact_final_timestamp():
    healthy = [
        Segment(
            start=i * 10.0,
            end=i * 10.0 + 9.5,
            text=" ".join(f"word{i}_{j}" for j in range(30)),
            words=[
                Word(
                    word=f"word{i}_{j}",
                    start=i * 10.0 + j * 0.3,
                    end=i * 10.0 + j * 0.3 + 0.2,
                )
                for j in range(30)
            ],
        )
        for i in range(10)
    ]
    assert detect_internal_speech_omissions(101.9, healthy, expected_words=300) == []

    dropped_middle = healthy[:3] + healthy[6:]  # 210/300 words, 30s hole, end=99.5s!
    findings = detect_internal_speech_omissions(
        101.9, dropped_middle, expected_words=300
    )
    assert any("internal speech gap" in f for f in findings)
    assert any("word recall 210/300" in f for f in findings)

    # Without word timestamps (words=[]), word recall falls back to normalize_words(text)
    assert (
        detect_internal_speech_omissions(
            101.9,
            [Segment(start=0.0, end=99.5, text=" ".join(["w"] * 300), words=[])],
            expected_words=300,
        )
        == []
    )
    text_fallback_findings = detect_internal_speech_omissions(
        101.9,
        [Segment(start=0.0, end=99.5, text=" ".join(["w"] * 210), words=[])],
        expected_words=300,
    )
    assert any("word recall 210/300" in f for f in text_fallback_findings)


def test_replay_saved_probe_chandra_html():
    ocr_probe = FIXTURES / "l4-ocr-baked.jsonl"
    assert ocr_probe.is_file()
    rows = [
        json.loads(line)
        for line in ocr_probe.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    expected = (
        "# Motion on a line\n\n"
        "A blue notebook is open on page 17. The velocity of a moving object is given by\n\n"
        "$$v(t) = 3t^2 + 2t, \\quad 0 \\leq t \\leq 4.$$\n\n"
        "The distance traveled is"
    )
    rendered = markdown(rows[0]["result"]["text"])
    # Python <3.12.12 html.parser emits the truncated EOF "<mat" tag as literal text.
    assert rendered in {expected, f"{expected}\n\n<mat"}

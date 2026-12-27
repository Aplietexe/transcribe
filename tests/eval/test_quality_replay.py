"""Offline ($0) quality metrics, scorer self-tests, and saved Chandra/WhisperX replay."""

from __future__ import annotations

import itertools
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pytest
from bs4 import BeautifulSoup

from transcribe.render import markdown

PROBES_RESULTS = Path(__file__).resolve().parent / "fixtures"


def normalize_words(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text).lower()
    return re.findall(r"[^\W_]+", norm, flags=re.UNICODE)


def edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    ref = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", reference)).strip()
    hyp = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", hypothesis)).strip()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def detect_internal_speech_omissions(
    duration_s: float,
    segments: list[dict[str, Any]],
    *,
    max_gap_s: float = 20.0,
    expected_words: int | None = None,
    min_word_recall: float = 0.85,
) -> list[str]:
    """Check segment gaps and transcript length independently of word alignment."""
    findings: list[str] = []
    spans = sorted((seg["start"], seg["end"]) for seg in segments)
    for (_, prev_end), (next_start, _) in itertools.pairwise(spans):
        gap = next_start - prev_end
        if gap > max_gap_s:
            findings.append(
                f"internal speech gap of {gap:.2f}s between {prev_end:.2f}s and {next_start:.2f}s"
            )
    if spans and duration_s > 0:
        if spans[0][0] > max_gap_s:
            findings.append(f"leading silence/omission of {spans[0][0]:.2f}s")
        tail_gap = duration_s - spans[-1][1]
        if tail_gap > max_gap_s:
            findings.append(f"trailing omission of {tail_gap:.2f}s")
    if expected_words is not None and expected_words > 0:
        word_count = sum(len(normalize_words(seg["text"])) for seg in segments)
        recall = word_count / expected_words
        if recall < min_word_recall:
            findings.append(
                f"word recall {word_count}/{expected_words} ({recall:.1%}) below {min_word_recall:.0%}"
            )
    return findings


def table_rows(rendered: str) -> list[list[str]]:
    (table,) = BeautifulSoup(rendered, "html.parser").find_all("table")
    return [
        [cell.get_text() for cell in row.find_all(["th", "td"])]
        for row in table.find_all("tr")
    ]


def results(name: str):
    rows = (PROBES_RESULTS / name).read_text(encoding="utf-8").splitlines()
    return {
        row["stage"]: row["result"] for row in map(json.loads, rows) if "result" in row
    }


def test_error_rates_on_spoken_reference_and_deleted_paragraph():
    first_sentence = "Please open the blue notebook on page seventeen."
    reference = (
        f"{first_sentence} "
        "Today we will study the motion of a falling object. "
        "The temperature is twenty degrees. The next lecture starts on Friday morning."
    )
    captured = results("l4-speech-baked.jsonl")["cold"]["text"]
    # WhisperX wrote "17" and "20" for "seventeen" and "twenty".
    assert wer(reference, captured) == 2 / 30
    assert cer(reference, captured) == (9 + 6) / len(reference)

    deleted_chars = len(reference) - len(first_sentence)
    assert wer(reference, first_sentence) == 22 / 30
    assert cer(reference, first_sentence) == deleted_chars / len(reference)


def test_math_sign_corruption_changes_only_the_character_score():
    html = r'<div data-label="Text"><p>Let <math>x < y \leq z</math>.</p></div>'
    expected = "Let x < y ≤ z."
    rendered = markdown(html)
    assert rendered == expected
    assert cer(expected, rendered) == wer(expected, rendered) == 0
    assert cer(expected, "Let x < y ≥ z.") == 1 / len(expected)
    assert wer(expected, "Let x < y ≥ z.") == 0
    assert cer(expected, "Let $x$.") > 0


def test_scorer_catches_internal_speech_omission_with_intact_final_timestamp():
    text = results("l4-speech-baked.jsonl")["cold"]["text"]
    healthy = [
        {"start": i * 10, "end": i * 10 + 9.5, "text": text, "words": []}
        for i in range(10)
    ]
    assert detect_internal_speech_omissions(101.9, healthy, expected_words=300) == []

    dropped_middle = healthy[:3] + healthy[6:]
    assert detect_internal_speech_omissions(
        101.9, dropped_middle, expected_words=300
    ) == [
        "internal speech gap of 30.50s between 29.50s and 60.00s",
        "word recall 210/300 (70.0%) below 85%",
    ]


def test_trailing_speech_omission_without_word_timings():
    clip = [{"start": 0.0, "end": 8.0, "words": [], "text": "the blue notebook"}]
    assert (
        detect_internal_speech_omissions(10, clip, max_gap_s=3, expected_words=3) == []
    )
    assert detect_internal_speech_omissions(
        12, clip, max_gap_s=3, expected_words=3
    ) == ["trailing omission of 4.00s"]


def test_table_scorer_keeps_cell_contents_and_row_order():
    flux = "<tr><td>Flux</td><td>42</td></tr>"
    size = "<tr><td>Size</td><td>12</td></tr>"
    expected = [["Flux", "42"], ["Size", "12"]]
    html = f'<div data-label="Table"><table>{flux}{size}</table></div>'
    assert table_rows(markdown(html)) == expected
    for damaged in [
        "<tr><td></td><td>42</td></tr>" + size,
        "<tr><td>Flux</td><td>-42</td></tr>" + size,
        "<tr><td>42</td><td>Flux</td></tr>" + size,
        "<tr><td>Flux 42</td></tr>" + size,
        size + flux,
    ]:
        assert table_rows(f"<table>{damaged}</table>") != expected


@pytest.mark.parametrize(
    ("text", "timed", "expected"),
    [
        ("the blue notebook", 2, []),
        ("the notebook", 3, ["word recall 2/3 (66.7%) below 85%"]),
    ],
)
def test_speech_omissions_follow_text_even_when_alignment_differs(
    text, timed, expected
):
    words = [
        {"word": word, "start": i, "end": i + 1}
        for i, word in enumerate(["the", "blue", "notebook"][:timed])
    ]
    clip = [{"start": 0, "end": 3, "text": text, "words": words}]
    assert detect_internal_speech_omissions(3, clip, expected_words=3) == expected


def test_replay_saved_chandra_html():
    ocr = results("l4-ocr-baked.jsonl")
    assert {"cold", "warm", "batch"} <= ocr.keys()
    expected = (
        "# Motion on a line\n\n"
        "A blue notebook is open on page 17. The velocity of a moving object is given by\n\n"
        "$$v(t) = 3t^2 + 2t, \\quad 0 \\leq t \\leq 4.$$\n\n"
        "The distance traveled is"
    )
    # Older Python 3.12 html.parser versions emit the truncated final tag as text.
    for html in {row["text"] for row in ocr.values()}:
        assert markdown(html) in {expected, f"{expected}\n\n<mat"}


def test_replay_saved_whisperx_runs():
    batch = results("l4-speech-baked.jsonl")["batch"]
    assert batch["words"] == 210 and batch["audio_s"] > 100.0
    # Only an excerpt was saved, so use the recorded count for the full batch.
    counted_batch = {
        "start": 0.0,
        "end": batch["last_s"],
        "text": " ".join(["w"] * batch["words"]),
        "words": [],
    }
    assert detect_internal_speech_omissions(
        batch["audio_s"], [counted_batch], expected_words=300
    ) == ["word recall 210/300 (70.0%) below 85%"]

    long_batch = results("long-l4-baked.jsonl")["batch"]
    assert long_batch["words"] == long_batch["reference_words"] == 1414
    assert len(normalize_words(long_batch["text"])) == 1414
    assert long_batch["timed_words"] == 1414
    transcript = {
        "start": 0.0,
        "end": long_batch["last_s"],
        "text": long_batch["text"],
        "words": [],
    }
    assert (
        detect_internal_speech_omissions(
            long_batch["audio_s"],
            [transcript],
            expected_words=long_batch["reference_words"],
        )
        == []
    )


def test_chandra_preserves_inline_and_display_math_and_bare_siblings():
    html = (
        '<div data-label="Section-Header"><h1>1. Order &amp; Continuity</h1></div>'
        "<p>Bare lead paragraph with &lt;angle&gt; brackets.</p>"
        '<div data-label="Text"><p>Suppose <math>a < b</math> and '
        r"<math>0 < x & y \leq \infty</math>.</p></div>"
        '<div data-label="Equation-Block"><math display="block">'
        r"\int_0^1 f(x)\,dx \geq \sum_{k=1}^n \frac{1}{k} < 2"
        "</math></div>"
    )
    assert markdown(html) == (
        "# 1. Order & Continuity\n\n"
        "Bare lead paragraph with <angle> brackets.\n\n"
        "Suppose a < b and $0 < x & y \\leq \\infty$.\n\n"
        r"$$\int_0^1 f(x)\,dx \geq \sum_{k=1}^n \frac{1}{k} < 2$$"
    )


def test_chandra_preserves_table_math_and_surrounding_blocks():
    html = (
        '<div data-label="Page-Header">Chapter 2</div>'
        '<div data-label="Table"><table>'
        "<tr><th>Case</th><th>Bound</th></tr>"
        r"<tr><td>Small</td><td><math>\alpha < \beta</math></td></tr>"
        r"<tr><td>Medium</td><td><math>0 \leq n \leq 10</math></td></tr>"
        "<tr><td>Large</td><td>&lt;100% &amp; safe</td></tr>"
        "</table></div>"
        '<div data-label="Code-Block"><pre><code>vec&lt;int&gt; xs;</code></pre></div>'
        '<div data-label="List-Group"><ul><li>Primer ítem (español)</li><li>Second item αβγ</li></ul></div>'
        '<div data-label="Footnote"><p>See Appendix A.</p></div>'
        '<div data-label="Page-Footer">42</div>'
    )
    rendered = markdown(html)
    assert table_rows(rendered) == [
        ["Case", "Bound"],
        ["Small", r"$\alpha < \beta$"],
        ["Medium", "0 ≤ n ≤ 10"],
        ["Large", "<100% & safe"],
    ]
    assert r"$\alpha &lt; \beta$" in rendered
    assert rendered.startswith("Chapter 2\n\n<table>")
    assert rendered.endswith(
        "</table>\n\n```\nvec<int> xs;\n```\n\n"
        "- Primer ítem (español)\n- Second item αβγ\n\nSee Appendix A.\n\n42"
    )


def test_chandra_blank_page():
    html = '<div data-label="Blank-Page">ignored</div><div data-label="Text">   </div>'
    assert markdown(html) == ""

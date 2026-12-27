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

from transcribe.model import Layout, Segment, Word
from transcribe.render import COMMANDS, SYMBOLS, markdown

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


def check_table_preservation(raw_html: str, rendered_md: str) -> list[str]:
    """Verify every table cell's visible text survives render.markdown() inside <table>."""
    src_soup = BeautifulSoup(raw_html, "html.parser")
    out_soup = BeautifulSoup(rendered_md, "html.parser")
    src_tables = src_soup.find_all("table")
    out_tables = out_soup.find_all("table")
    issues: list[str] = []
    if len(out_tables) != len(src_tables):
        issues.append(f"table count mismatch: {len(out_tables)} != {len(src_tables)}")
        return issues
    for idx, (st, ot) in enumerate(zip(src_tables, out_tables, strict=True)):
        out_text = re.sub(r"\s+", " ", ot.get_text(" ", strip=True))
        out_words = normalize_words(out_text)
        for cell in st.find_all(["td", "th"]):
            raw_cell = COMMANDS.sub(
                lambda m: SYMBOLS[m[0]], cell.get_text(" ", strip=True)
            )
            for tok in normalize_words(raw_cell):
                if tok not in out_words:
                    issues.append(f"table {idx}: missing cell token {tok!r}")
    return issues


def check_math_tokens(expected_tokens: list[str], rendered_md: str) -> list[str]:
    return [tok for tok in expected_tokens if tok not in rendered_md]


# --- Scorer self-tests: prove damaged outputs fail the scorer ---


def test_scorer_catches_deleted_paragraph_and_math_sign_corruption():
    ref = "Theorem 1. Let x < y and y <= z. Then x < z by transitivity."
    ok = "Theorem 1. Let x < y and y <= z. Then x < z by transitivity."
    damaged_para = "Theorem 1. Let x < y."
    assert cer(ref, ok) == 0.0
    assert cer(ref, damaged_para) > 0.40
    assert wer(ref, ok) == 0.0
    assert wer(ref, damaged_para) > 0.40

    # Broken HTML math where `<` gets swallowed as a tag loses `< y`
    layout = Layout(
        html='<div data-label="Text"><p>Let <math>x < y \\leq z</math>.</p></div>',
        width=100,
        height=100,
    )
    rendered_good = markdown(layout.html)
    assert check_math_tokens(["x < y", "≤", "z"], rendered_good) == []
    assert check_math_tokens(["x < y", "≤", "z"], "Let $x$.") != []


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

    clip = [{"start": 0.0, "end": 8.0, "words": [], "text": "the blue notebook"}]
    assert (
        detect_internal_speech_omissions(10, clip, max_gap_s=3, expected_words=3) == []
    )
    assert detect_internal_speech_omissions(
        12, clip, max_gap_s=3, expected_words=3
    ) == ["trailing omission of 4.00s"]


def test_scorer_catches_dropped_table_cell():
    src = "<table><tr><th>Metric</th><th>Value</th></tr><tr><td>Flux</td><td>42</td></tr></table>"
    good = markdown(
        Layout(html=f'<div data-label="Table">{src}</div>', width=200, height=200).html
    )
    assert check_table_preservation(src, good) == []
    corrupted = "<table><tr><th>Metric</th><th>Value</th></tr><tr><td></td><td>42</td></tr></table>"
    assert check_table_preservation(src, corrupted) == [
        "table 0: missing cell token 'flux'"
    ]


@pytest.mark.parametrize(
    "rows",
    [
        "<tr><td>Flux</td><td>-42</td></tr><tr><td>Size</td><td>12</td></tr>",
        "<tr><td>42</td><td>Flux</td></tr><tr><td>Size</td><td>12</td></tr>",
        "<tr><td>Flux 42</td></tr><tr><td>Size</td><td>12</td></tr>",
        "<tr><td>Size</td><td>12</td></tr><tr><td>Flux</td><td>42</td></tr>",
    ],
    ids=["sign", "swapped-cells", "merged-cells", "reordered-rows"],
)
def test_table_scorer_rejects_damage_with_all_tokens_present(rows):
    src = "<table><tr><td>Flux</td><td>42</td></tr><tr><td>Size</td><td>12</td></tr></table>"
    assert check_table_preservation(src, f"<table>{rows}</table>")


@pytest.mark.parametrize(
    ("text", "timed", "expected"),
    [
        ("the blue notebook", 2, []),
        ("the notebook", 3, ["word recall 2/3 (66.7%) below 85%"]),
    ],
)
def test_speech_omissions_follow_text_even_when_alignment_differs(text, timed, expected):
    words = [
        {"word": word, "start": i, "end": i + 1}
        for i, word in enumerate(["the", "blue", "notebook"][:timed])
    ]
    clip = [{"start": 0, "end": 3, "text": text, "words": words}]
    assert detect_internal_speech_omissions(3, clip, expected_words=3) == expected


# --- $0 replay of saved real Chandra & WhisperX probe artifacts ---


def test_replay_saved_probe_chandra_html_and_whisperx_runs():
    def results(name: str):
        rows = (PROBES_RESULTS / name).read_text(encoding="utf-8").splitlines()
        return {
            row["stage"]: row["result"]
            for row in map(json.loads, rows)
            if "result" in row
        }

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

    batch = results("l4-speech-baked.jsonl")["batch"]
    assert batch["words"] == 210 and batch["audio_s"] > 100.0
    # The probe only saved a text excerpt, but it recorded the full word count.
    findings = detect_internal_speech_omissions(
        batch["audio_s"],
        [
            Segment(
                start=0.0,
                end=batch["last_s"],
                text=" ".join(["w"] * batch["words"]),
                words=[],
            )
        ],
        expected_words=300,
    )
    assert any("word recall 210/300" in f for f in findings)

    long_batch = results("long-l4-baked.jsonl")["batch"]
    assert long_batch["words"] == long_batch["reference_words"] == 1414
    assert (
        detect_internal_speech_omissions(
            long_batch["audio_s"],
            [
                Segment(
                    start=0.0,
                    end=long_batch["last_s"],
                    text=long_batch["text"],
                    words=[],
                )
            ],
            expected_words=long_batch["reference_words"],
        )
        == []
    )


# --- Comprehensive $0 Chandra layout & Markdown torture replay ---


def test_chandra_layout_torture_corpus_preserves_content_math_and_tables():
    pages = [
        # Page 1: equations with raw <, >, &, nested wrappers, and bare sibling <p> (D1 + D2)
        (
            (
                '<div data-label="Section-Header"><h1>1. Order &amp; Continuity</h1></div>'
                "<p>Bare lead paragraph with &lt;angle&gt; brackets.</p>"
                '<div data-label="Text"><p>Suppose <math>a < b</math> and '
                "<math>0 < x & y \\leq \\infty</math>.</p></div>"
                '<div data-label="Equation-Block"><math display="block">'
                "\\int_0^1 f(x)\\,dx \\geq \\sum_{k=1}^n \\frac{1}{k} < 2"
                "</math></div>"
            ),
            [
                "Order & Continuity",
                "Bare lead paragraph",
                "<angle>",
                "a < b",
                r"$0 < x & y \leq \infty$",
                r"\int_0^1 f(x)\,dx \geq \sum_{k=1}^n \frac{1}{k} < 2",
            ],
        ),
        # Page 2: table with math cells, code block with generics, list, footnote, headers/footers
        (
            (
                '<div data-label="Page-Header">Chapter 2</div>'
                '<div data-label="Table"><table>'
                "<tr><th>Case</th><th>Bound</th></tr>"
                "<tr><td>Small</td><td><math>\\alpha < \\beta</math></td></tr>"
                "<tr><td>Medium</td><td><math>0 \\leq n \\leq 10</math></td></tr>"
                "<tr><td>Large</td><td>&lt;100% &amp; safe</td></tr>"
                "</table></div>"
                '<div data-label="Code-Block"><pre><code>vec&lt;int&gt; xs;</code></pre></div>'
                '<div data-label="List-Group"><ul><li>Primer ítem (español)</li><li>Second item αβγ</li></ul></div>'
                '<div data-label="Footnote"><p>See Appendix A.</p></div>'
                '<div data-label="Page-Footer">42</div>'
            ),
            [
                "Chapter 2",
                "Small",
                "Medium",
                "Large",
                r"$\alpha &lt; \beta$",
                "0 ≤ n ≤ 10",
                "100%",
                "safe",
                "vec<int>",
                "Primer ítem",
                "αβγ",
                "See Appendix A.",
                "42",
            ],
        ),
        # Page 3: Blank-Page label produces empty Markdown
        (
            '<div data-label="Blank-Page">ignored</div><div data-label="Text">   </div>',
            [],
        ),
    ]

    for raw_html, required_tokens in pages:
        md = markdown(Layout(html=raw_html, width=1200, height=1600).html)
        if not required_tokens:
            assert md == ""
        assert check_table_preservation(raw_html, md) == []
        missing = check_math_tokens(required_tokens, md)
        assert missing == [], f"missing {missing!r} in:\n{md}"

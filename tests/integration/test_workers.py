"""The deployable worker app and its recognition logic, driven by stub engines.

Nothing here imports a GPU library or contacts Modal.
"""

import hashlib
import importlib.util
import itertools
import json
import math
import subprocess
import sys
import types
from io import BytesIO
from pathlib import Path

import pytest
from modal._utils.async_utils import synchronizer
from PIL import Image

from transcribe.model import (
    APP,
    ASR,
    OCR,
    OCR_SETTINGS,
    SPEECH_SETTINGS,
    Layout,
    Provenance,
    Request,
    Speech,
    validate_result,
)

APP_FILE = Path(__file__).resolve().parents[2] / "workers" / "app.py"
GPU_MODULES = {
    "torch",
    "torchaudio",
    "vllm",
    "whisperx",
    "numpy",
    "pandas",
    "nltk",
    "chandra",
    "transformers",
}


def load_workers():
    spec = importlib.util.spec_from_file_location("transcribe_workers", APP_FILE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


workers = load_workers()


class Scalar(float):
    """Stands in for the numpy scalars WhisperX returns."""


def png(width: int, height: int) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, "PNG")
    return buffer.getvalue()


def builtin_only(value) -> bool:
    if type(value) is dict:
        return all(type(k) is str and builtin_only(v) for k, v in value.items())
    if type(value) is list:
        return all(builtin_only(v) for v in value)
    return type(value) in (str, int, float)


def logged(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def test_app_deploys_two_l4_classes_with_one_recognize_method():
    assert workers.app.name == APP
    assert workers.WORKER["min_containers"] == 0
    assert workers.WORKER["max_containers"] == 1
    assert workers.WORKER["retries"] == 0
    assert workers.WORKER["scaledown_window"] == 60
    assert not workers.WORKER.get("block_network", False)
    assert workers.OFFLINE["HF_HUB_OFFLINE"] == "1"
    assert workers.OFFLINE["TRANSFORMERS_OFFLINE"] == "1"
    for cls in (workers.OCR, workers.Speech):
        assert list(cls._get_method_names()) == ["recognize"]
        assert cls._get_class_service_function()._spec_.gpus == "L4"
    method = workers.OCR._get_partial_functions()["recognize"]
    params = synchronizer._translate_in(method).params
    assert (params.batch_max_size, params.batch_wait_ms) == (4, 100)


def test_app_imports_without_gpu_libraries():
    probe = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('w', {str(APP_FILE)!r})\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        f"print(sorted(set(sys.modules) & {GPU_MODULES!r}))\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert run.stdout.strip() == "[]"


def test_ocr_revision_matches_client_cache_key():
    assert workers.OCR_ID == OCR


def test_asr_revision_matches_client_cache_key():
    assert workers.ASR_ID == ASR


class Pages:
    """A stub vLLM engine that writes each page's own size into its text."""

    def __init__(self, loops: dict[tuple[int, int], int] | None = None, finish="stop"):
        self.loops = loops or {}
        self.finish = finish
        self.calls: list[tuple[int, int]] = []

    def generate(self, images, attempt):
        self.calls.append((len(images), attempt))
        completions = []
        for image in images:
            text = f"<p>{image.width}x{image.height}</p>"
            if attempt < self.loops.get(image.size, 0):
                text += " loop"
            completions.append(workers.Completion(text, 7, self.finish))
        return completions

    @staticmethod
    def looping(text):
        return text.endswith("loop")

    def read(self, units):
        context = {"worker": "w1", "batch": 3}
        return workers.read_pages(
            units, lambda image: image, self.generate, self.looping, context
        )


def test_ocr_batch_replies_per_unit_in_order_with_one_engine_call(capsys):
    first, second = png(30, 40), png(50, 60)
    units = [
        {"data": first, "lang": "auto"},
        {"data": b"%PDF-1.7", "lang": "auto"},
        {"data": second, "lang": "es"},
        {"data": second, "lang": "auto"},
    ]
    engine = Pages()
    replies = engine.read(units)
    prov0 = Provenance.model_validate(replies[0].pop("provenance"))
    assert prov0 == Provenance(
        app=APP,
        settings=OCR_SETTINGS,
        revision=OCR,
        sha256=hashlib.sha256(first).hexdigest(),
    )
    assert Layout.model_validate(replies[0]) == Layout(
        html="<p>30x40</p>", width=30, height=40
    )
    assert set(replies[1]) == {"error"} and "PNG" in replies[1]["error"]
    assert replies[2] == {"error": "lang must be one of: auto"}
    prov3 = Provenance.model_validate(replies[3].pop("provenance"))
    assert prov3.sha256 == hashlib.sha256(second).hexdigest()
    assert Layout.model_validate(replies[3]).html == "<p>50x60</p>"
    assert engine.calls == [(2, 0)]
    assert all(builtin_only(reply) for reply in replies)
    [event] = logged(capsys)
    assert event["event"] == "ocr_batch" and event["size"] == 4
    assert [unit["sha256"] for unit in event["units"]] == [
        sha(data) for data in (first, b"%PDF-1.7", second, second)
    ]
    assert "<p>" not in json.dumps(event)


def test_ocr_rejects_units_that_are_not_data_and_lang():
    engine = Pages()
    replies = engine.read(
        [
            {"data": png(8, 8)},
            {"data": png(8, 8), "lang": "auto", "page": 2},
            {"data": "text", "lang": "auto"},
            [png(8, 8), "auto"],
        ]
    )
    assert all(set(reply) == {"error"} for reply in replies)
    assert engine.calls == []


def test_ocr_regenerates_only_repeating_pages():
    engine = Pages(loops={(30, 40): 1})
    replies = engine.read(
        [{"data": png(30, 40), "lang": "auto"}, {"data": png(50, 60), "lang": "auto"}]
    )
    assert [r["html"] for r in replies] == ["<p>30x40</p>", "<p>50x60</p>"]
    assert all(r["warnings"] == [] for r in replies)
    assert engine.calls == [(2, 0), (1, 1)]


def test_incomplete_output_is_never_published():
    engine = Pages(loops={(30, 40): 99}, finish="length")
    [reply] = engine.read([{"data": png(30, 40), "lang": "auto"}])
    assert "repeats" in reply["error"] and "token limit" in reply["error"]
    assert len(engine.calls) == 2


class Listener:
    """A stub WhisperX pipeline."""

    def __init__(self, language: str | None = "es", segments: list | None = None):
        self.language = language
        self.segments = segments or []
        self.detected: list[bytes] = []
        self.transcribed: list[tuple[bytes, str]] = []

    def detect(self, pcm):
        self.detected.append(pcm)
        return self.language

    def transcribe(self, pcm, language):
        self.transcribed.append((pcm, language))
        return self.segments

    def hear(self, unit):
        context = {"worker": "w2", "input": "in-1"}
        return workers.hear(unit, self.detect, self.transcribe, context)


SPANISH = [
    {
        "start": Scalar(0.5),
        "end": Scalar(1.8),
        "text": " Hola mundo.",
        "words": [
            {"word": "Hola", "start": Scalar(0.5), "end": Scalar(0.9), "score": 0.9},
            {"word": "mundo.", "start": Scalar(1.0), "end": Scalar(1.8)},
        ],
    },
    {
        "start": 2.0,
        "end": 3.25,
        "text": "Son las 10.",
        "words": [
            {"word": "Son", "start": 2.0, "end": 2.2},
            {"word": "las", "start": 2.31234, "end": 2.2},
            {"word": "10."},
        ],
    },
]


def test_speech_detects_language_and_returns_aligned_relative_times(capsys):
    listener = Listener("es", SPANISH)
    pcm = b"\x01\x00" * 16000
    reply = listener.hear({"data": pcm, "lang": "auto"})
    assert builtin_only(reply)
    prov = Provenance.model_validate(reply.pop("provenance"))
    assert prov == Provenance(
        app=APP,
        settings=SPEECH_SETTINGS,
        revision=ASR,
        sha256=hashlib.sha256(pcm).hexdigest(),
        input_id="in-1",
    )
    speech = Speech.model_validate(reply)
    assert speech.language == "es"
    assert [s.text for s in speech.segments] == ["Hola mundo.", "Son las 10."]
    assert [(w.word, w.start, w.end) for w in speech.segments[1].words] == [
        ("Son", 2.0, 2.2),
        ("las", 2.312, 2.312),
    ]
    assert speech.warnings == [
        "words without aligned times left out of the word list: 1"
    ]
    assert listener.transcribed == [(pcm, "es")]
    [event] = logged(capsys)
    assert event["sha256"] == sha(pcm) and event["audio_seconds"] == 1.0
    assert (event["segments"], event["words"], event["language"]) == (2, 4, "es")
    assert "Hola" not in json.dumps(event)


def test_speech_with_explicit_language_skips_detection():
    listener = Listener("fr", SPANISH[:1])
    reply = listener.hear({"data": b"\x00\x00" * 8, "lang": "en"})
    reply.pop("provenance")
    assert Speech.model_validate(reply).language == "en"
    assert listener.detected == []


def test_speech_refuses_an_unsupported_detected_language():
    listener = Listener("fr", SPANISH)
    assert listener.hear({"data": b"\x00\x00", "lang": "auto"}) == {
        "error": "unsupported language: fr"
    }
    assert listener.transcribed == []


@pytest.mark.parametrize(
    ("unit", "language"),
    [
        ({"data": b"\x00\x00" * 4, "lang": "auto"}, None),
        ({"data": b"", "lang": "auto"}, None),
        ({"data": b"", "lang": "es"}, "es"),
    ],
)
def test_speech_without_speech_is_an_empty_result(unit, language):
    listener = Listener(None, SPANISH)
    reply = listener.hear(unit)
    assert "provenance" in reply
    reply.pop("provenance")
    assert Speech.model_validate(reply) == Speech(
        language=language, segments=[], warnings=["no speech detected"]
    )
    assert listener.transcribed == []


def test_ocr_prepare_error_is_isolated_to_single_unit():
    good = png(30, 40)
    bad = png(10, 10)
    engine = Pages()

    def selective_prepare(image):
        if image.size == (10, 10):
            raise ValueError("extreme aspect ratio")
        return image

    replies = workers.read_pages(
        [
            {"data": good, "lang": "auto"},
            {"data": bad, "lang": "auto"},
            {"data": good, "lang": "auto"},
        ],
        selective_prepare,
        engine.generate,
        engine.looping,
        {"worker": "w1", "batch": 1},
    )
    assert replies[0]["html"] == "<p>30x40</p>"
    assert replies[1] == {"error": "extreme aspect ratio"}
    assert replies[2]["html"] == "<p>30x40</p>"
    assert engine.calls == [(2, 0)]


def test_speech_reply_clamps_negative_sorts_and_drops_nonfinite_segments():
    messy = [
        {
            "start": 2.0,
            "end": 3.0,
            "text": "second",
            "words": [
                {"word": "b", "start": 2.5, "end": 2.9},
                {"word": "a", "start": 2.0, "end": 2.4},
            ],
        },
        {
            "start": -0.004,
            "end": 1.0,
            "text": "first",
            "words": [{"word": "first", "start": -0.004, "end": 0.9}],
        },
        {"start": float("nan"), "end": 4.0, "text": "broken", "words": []},
    ]
    shaped = workers.speech_reply("es", messy)
    speech = Speech.model_validate(shaped)
    req = Request(
        protocol=1, digest="a" * 64, kind="speech", pages=(1,), lang="es", duration=5.0
    )
    validate_result(req, speech)
    assert [s.text for s in speech.segments] == ["first", "second"]
    assert speech.segments[0].start == 0.0
    assert [w.word for w in speech.segments[1].words] == ["a", "b"]
    assert any("omitted: 1" in w for w in speech.warnings)


def test_fetch_verifies_sha256(tmp_path):
    source = tmp_path / "asset.bin"
    source.write_bytes(b"pinned-weights")
    good_sha = hashlib.sha256(b"pinned-weights").hexdigest()
    dest = tmp_path / "out/asset.bin"
    workers.fetch(source.as_uri(), dest, good_sha)
    assert dest.read_bytes() == b"pinned-weights"
    with pytest.raises(RuntimeError, match="has sha256"):
        workers.fetch(source.as_uri(), tmp_path / "bad.bin", "0" * 64)


@pytest.mark.parametrize(
    "unit",
    [
        {"data": b"\x00\x00\x00", "lang": "auto"},
        {"data": b"\x00\x00", "lang": "de"},
        {"data": bytearray(2), "lang": "en"},
        {"data": b"\x00\x00"},
        None,
    ],
)
def test_speech_rejects_malformed_units(unit):
    listener = Listener("es", SPANISH)
    assert set(listener.hear(unit)) == {"error"}
    assert listener.detected == listener.transcribed == []


def _make_en_dict() -> dict[str, int]:
    labels = ("-", "|", *"etaoinsrhdlucmfywgpbvk'xqjz")
    return {ch: i for i, ch in enumerate(labels)}


def _make_es_dict() -> dict[str, int]:
    labels = ("-", "|", *"eaosnril dctumpbqygvhófíájzñéxúkwü".replace(" ", ""))
    return {ch: i for i, ch in enumerate(labels)}


def _make_peaked_emission(
    frame_tokens: list[int], vocab_size: int
) -> list[list[float]]:
    """Build valid log-probability rows peaked sharply at each frame's target token."""
    rows: list[list[float]] = []
    hi = -0.05
    lo = math.log((1.0 - math.exp(hi)) / (vocab_size - 1))
    for tok in frame_tokens:
        row = [lo] * vocab_size
        row[tok] = hi
        rows.append(row)
    return rows


class _SentenceSplitter:
    """Deterministic punctuation-based splitter mimicking NLTK PunktTokenizer."""

    def span_tokenize(self, text: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        n = len(text)
        i = 0
        while i < n:
            while i < n and text[i].isspace():
                i += 1
            if i >= n:
                break
            start = i
            while i < n:
                if text[i] in ".!?" and (i + 1 == n or text[i + 1].isspace()):
                    i += 1
                    break
                i += 1
            spans.append((start, i))
        return spans


def test_fast_align_english_and_spanish_words_wildcards_hyphens_and_repeats():
    en_dict = _make_en_dict()
    es_dict = _make_es_dict()

    # English: repeated chars ("hello", "bookkeeper"), hyphen ('-' == blank_id == 0!), digits, punctuation
    en_text = " Hello twenty-one bookkeeper 17."
    en_cdx, en_toks, en_wild = workers._prepare_align_text(en_text, en_dict, "en", 0)
    assert en_wild is True
    assert 0 not in en_toks
    assert len(en_cdx) == len(en_toks)
    # Build frame timeline: 1 blank + 2 frames per token + 1 blank between every token
    en_vocab = len(en_dict)
    en_plan: list[int] = [0]
    for tok in en_toks:
        chosen = en_dict["z"] if tok < 0 else tok
        en_plan.extend([chosen, chosen, 0])
    en_em = _make_peaked_emission(en_plan, en_vocab)

    en_aligned = workers.align_segments(
        [{"start": 1.0, "end": 4.0, "text": en_text, "avg_logprob": -0.2}],
        sample_count=10 * workers.SAMPLE_RATE,
        emit_batches=lambda ranges: [(en_em, len(en_em)) for _ in ranges],
        metadata={"language": "en", "dictionary": en_dict, "type": "torchaudio"},
        sentence_splitter=_SentenceSplitter(),
    )
    assert len(en_aligned) == 1
    assert en_aligned[0]["avg_logprob"] == -0.2
    assert [w["word"] for w in en_aligned[0]["words"]] == [
        "Hello",
        "twenty-one",
        "bookkeeper",
        "17.",
    ]
    speech_en = Speech.model_validate(workers.speech_reply("en", en_aligned))
    validate_result(
        Request(
            protocol=1,
            digest="a" * 64,
            kind="speech",
            pages=(1,),
            lang="en",
            duration=10.0,
        ),
        speech_en,
    )
    assert all(1.0 <= w.start <= w.end <= 4.0 for w in speech_en.segments[0].words)

    # Spanish: accented characters ('ñ', 'é', 'ü'), repeated 'll'/'rr', inverted punctuation
    es_text = " ¿Qué lluvia, niño pingüino? Perro."
    es_cdx, es_toks, es_wild = workers._prepare_align_text(es_text, es_dict, "es", 0)
    assert es_wild is True
    assert 0 not in es_toks
    assert len(es_cdx) == len(es_toks)
    es_plan: list[int] = [0]
    for tok in es_toks:
        chosen = es_dict["w"] if tok < 0 else tok
        es_plan.extend([chosen, 0])
    es_em = _make_peaked_emission(es_plan, len(es_dict))

    es_aligned = workers.align_segments(
        [{"start": 0.5, "end": 5.5, "text": es_text}],
        sample_count=10 * workers.SAMPLE_RATE,
        emit_batches=lambda ranges: [(es_em, len(es_em)) for _ in ranges],
        metadata={"language": "es", "dictionary": es_dict, "type": "torchaudio"},
        sentence_splitter=_SentenceSplitter(),
    )
    assert len(es_aligned) == 2
    assert [s["text"] for s in es_aligned] == ["¿Qué lluvia, niño pingüino?", "Perro."]
    speech_es = Speech.model_validate(workers.speech_reply("es", es_aligned))
    validate_result(
        Request(
            protocol=1,
            digest="b" * 64,
            kind="speech",
            pages=(1,),
            lang="es",
            duration=10.0,
        ),
        speech_es,
    )
    assert [w.word for w in speech_es.segments[0].words] == [
        "¿Qué",
        "lluvia,",
        "niño",
        "pingüino?",
    ]
    assert [w.word for w in speech_es.segments[1].words] == ["Perro."]


def test_fast_align_oov_word_nearest_interpolation_and_same_timestamp_merge():
    # Dictionary without '|' so standalone '|' words have no aligned chars and trigger OOV interpolation
    no_bar = {ch: i for i, ch in enumerate(("-", *"ab"))}
    assert workers._interpolate_nearest([None, 1.0, None, 3.0, None]) == [
        1.0,
        1.0,
        1.0,
        3.0,
        3.0,
    ]
    assert workers._interpolate_nearest([None, 2.0, None, None, 5.0, None]) == [
        2.0,
        2.0,
        2.0,
        5.0,
        5.0,
        5.0,
    ]
    assert workers._interpolate_nearest([None, 4.0, None]) == [4.0, 4.0, 4.0]
    assert workers._interpolate_nearest([None, None]) == [None, None]

    # Text with OOV words around and between aligned words, plus an all-OOV sentence merged into neighbor
    text = "| a | | | b | |"
    em = _make_peaked_emission([0, no_bar["a"], 0, no_bar["b"], 0], len(no_bar))

    # Custom sentence spans: sentence 0 = "| a | | | b |" (0..13), sentence 1 = "|" (14..15, all unaligned)
    class _TwoSpans:
        def span_tokenize(self, _t: str) -> list[tuple[int, int]]:
            return [(0, 13), (14, 15)]

    aligned = workers.align_segments(
        [{"start": 0.0, "end": 5.0, "text": text}],
        sample_count=5 * workers.SAMPLE_RATE,
        emit_batches=lambda ranges: [(em, len(em)) for _ in ranges],
        metadata={"language": "en", "dictionary": no_bar, "type": "torchaudio"},
        sentence_splitter=_TwoSpans(),
    )
    # Sentence 1 had None bounds -> interpolated to sentence 0's (start, end) -> merged!
    assert len(aligned) == 1
    words = aligned[0]["words"]
    assert [w["word"] for w in words] == ["|", "a", "|", "|", "|", "b", "|", "|"]
    # Words 0..6 come from sentence 0: leading bfill, midpoint tie -> left (a), right -> b, trailing ffill
    a_start, a_end = words[1]["start"], words[1]["end"]
    b_start, b_end = words[5]["start"], words[5]["end"]
    assert (words[0]["start"], words[0]["end"]) == (a_start, a_end)
    assert (words[2]["start"], words[2]["end"]) == (a_start, a_end)
    assert (words[3]["start"], words[3]["end"]) == (a_start, a_end)
    assert (words[4]["start"], words[4]["end"]) == (b_start, b_end)
    assert (words[6]["start"], words[6]["end"]) == (b_start, b_end)
    # Word 7 from all-OOV sentence 1 has no aligned chars -> omitted by speech_reply with warning
    assert "start" not in words[7]
    shaped = workers.speech_reply("en", aligned)
    assert shaped["warnings"] == [
        "words without aligned times left out of the word list: 1"
    ]


def test_fast_align_tight_repeats_fallback_and_edge_segments():
    en_dict = _make_en_dict()
    vocab = len(en_dict)
    # "hello" has L=5, repeats=1 -> CTC needs >=6 frames; with T=5 frames, falls back to _trellis_spans
    toks = [en_dict[c] for c in "hello"]
    tight_em = _make_peaked_emission(toks, vocab)
    assert workers._ctc_forced_align_spans(tight_em, toks, 0) is None
    fallback_spans = workers._align_emission_python(tight_em, toks, 0, False)
    assert fallback_spans == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]

    # Too short (T=4 < L=5) -> cannot align, falls back to unaligned segment
    too_short_em = tight_em[:4]
    assert workers._align_emission_python(too_short_em, toks, 0, False) is None

    # Edge segments: empty text, whitespace-only, zero-length, reversed times, past max_duration, all-OOV
    no_bar = {ch: i for i, ch in enumerate(("-", *"ab"))}
    seen_batches: list[list[tuple[int, int]]] = []

    def emit(ranges: list[tuple[int, int]]):
        seen_batches.append(ranges)
        return [(_make_peaked_emission([0, no_bar["a"], 0], len(no_bar)), 3)] * len(
            ranges
        )

    segments = [
        {"start": 0.0, "end": 1.0, "text": ""},
        {"start": 1.0, "end": 2.0, "text": "   "},
        {"start": 2.0, "end": 2.0, "text": "a"},
        {"start": 3.0, "end": 2.5, "text": "a"},
        {"start": 12.0, "end": 13.0, "text": "a"},
        {"start": 3.0, "end": 4.0, "text": "|||"},
        {"start": 4.0, "end": 5.0, "text": "a"},
        {"start": float("nan"), "end": 6.0, "text": "a"},
    ]
    aligned = workers.align_segments(
        segments,
        sample_count=10 * workers.SAMPLE_RATE,
        emit_batches=emit,
        metadata={"language": "en", "dictionary": no_bar, "type": "torchaudio"},
    )
    # Only segment index 6 ("a" at 4.0..5.0) was alignable!
    assert seen_batches == [[(4 * workers.SAMPLE_RATE, 5 * workers.SAMPLE_RATE)]]
    assert len(aligned) == len(segments)
    assert [w["word"] for w in aligned[6]["words"]] == ["a"]
    assert all(aligned[i]["words"] == [] for i in (0, 1, 2, 3, 4, 5))
    shaped = workers.speech_reply("en", aligned)
    speech = Speech.model_validate(shaped)
    assert any("omitted: 1" in w for w in speech.warnings)


def test_fast_align_length_sorted_batching_restores_original_order():
    en_dict = _make_en_dict()
    vocab = len(en_dict)
    sr = workers.SAMPLE_RATE
    # Lengths: 10s, 1s, 1.1s, 10.5s, 2.5s (unalignable blank inserted in middle)
    segments = [
        {"start": 0.0, "end": 10.0, "text": "ten"},
        {"start": 10.0, "end": 11.0, "text": "one"},
        {"start": 11.0, "end": 12.0, "text": "   "},
        {"start": 12.0, "end": 13.1, "text": "two"},
        {"start": 13.1, "end": 23.6, "text": "big"},
        {"start": 23.6, "end": 26.1, "text": "mid"},
    ]
    recorded_batches: list[list[tuple[int, int]]] = []

    def emit(ranges: list[tuple[int, int]]):
        recorded_batches.append(ranges)
        # Verify each batch is sorted non-decreasing by length and obeys max_pad_ratio
        lens = [f2 - f1 for f1, f2 in ranges]
        assert lens == sorted(lens)
        assert lens[-1] <= lens[0] * 1.25
        out = []
        for f1, f2 in ranges:
            frames = max(20, (f2 - f1) // 320)
            # Uniform log-probs still allow valid CTC path with monotonic spans
            em = [[math.log(1.0 / vocab)] * vocab for _ in range(frames)]
            out.append((em, frames))
        return out

    aligned = workers.align_segments(
        segments,
        sample_count=30 * sr,
        emit_batches=emit,
        metadata={"language": "en", "dictionary": en_dict, "type": "torchaudio"},
        max_batch=4,
        max_samples=128 * sr,
        max_pad_ratio=1.25,
    )
    # 5 alignable lengths: [1.0s, 1.1s] -> batch 1; [2.5s] -> batch 2; [10.0s, 10.5s] -> batch 3
    assert [len(b) for b in recorded_batches] == [2, 1, 2]
    # Original chronological order restored, including empty unaligned segment at index 2
    assert [s["text"].strip() for s in aligned] == [
        "ten",
        "one",
        "",
        "two",
        "big",
        "mid",
    ]
    speech = Speech.model_validate(workers.speech_reply("en", aligned))
    validate_result(
        Request(
            protocol=1,
            digest="c" * 64,
            kind="speech",
            pages=(1,),
            lang="en",
            duration=30.0,
        ),
        speech,
    )
    assert [s.text for s in speech.segments] == ["ten", "one", "two", "big", "mid"]


def test_align_speech_torch_adapter_unwraps_norm_and_calls_forced_align(monkeypatch):
    """Exercise _align_speech_torch with fake torch/torchaudio enforcing C++ preconditions."""
    en_dict = _make_en_dict()
    vocab = len(en_dict)
    forced_calls: list[dict] = []
    forward_calls: list[dict] = []

    class FakeTensor:
        def __init__(self, data, dtype="float32", device="cpu", contiguous=True):
            self.data = data
            self.dtype = dtype
            self.device = device
            self._contiguous = contiguous

        @property
        def ndim(self) -> int:
            d = self.data
            n = 0
            while isinstance(d, list):
                n += 1
                d = d[0] if d else None
            return n

        @property
        def shape(self) -> tuple[int, ...]:
            dims: list[int] = []
            d = self.data
            while isinstance(d, list):
                dims.append(len(d))
                d = d[0] if d else None
            return tuple(dims)

        def to(self, device=None, dtype=None):
            return FakeTensor(
                self.data,
                dtype=dtype or self.dtype,
                device=device or self.device,
                contiguous=self._contiguous,
            )

        def cpu(self):
            return self.to(device="cpu")

        def contiguous(self):
            return FakeTensor(self.data, self.dtype, self.device, contiguous=True)

        def unsqueeze(self, dim: int):
            assert dim == 0
            return FakeTensor([self.data], self.dtype, self.device, self._contiguous)

        def tolist(self):
            return self.data

        def max(self, dim: int, keepdim: bool = False):
            assert dim == 1
            vals = [[max(row)] if keepdim else max(row) for row in self.data]
            return types.SimpleNamespace(
                values=FakeTensor(vals, self.dtype, self.device)
            )

        def __getitem__(self, key):
            if isinstance(key, tuple):
                r, c = key
                if isinstance(r, int) and isinstance(c, slice):
                    return FakeTensor(
                        self.data[r][c], self.dtype, self.device, contiguous=False
                    )
                if isinstance(r, slice) and isinstance(c, FakeTensor):
                    mask = c.data
                    sub = [
                        [v for v, keep in zip(row, mask, strict=True) if keep]
                        for row in self.data[r]
                    ]
                    return FakeTensor(sub, self.dtype, self.device)
            if isinstance(key, slice):
                return FakeTensor(self.data[key], self.dtype, self.device)
            return FakeTensor(self.data[key], self.dtype, self.device)

        def __setitem__(self, key, val):
            if isinstance(key, tuple):
                r, c = key
                if isinstance(r, int) and isinstance(c, slice):
                    self.data[r][c] = val.data
                    return
            self.data[key] = val

    class FakeInferenceMode:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    def fake_log_softmax(t: FakeTensor, dim: int, dtype="float32") -> FakeTensor:
        assert dim == -1
        out = []
        for batch_item in t.data:
            rows = []
            for row in batch_item:
                m = max(row)
                lse = m + math.log(sum(math.exp(x - m) for x in row))
                rows.append([x - lse for x in row])
            out.append(rows)
        return FakeTensor(out, dtype=dtype, device=t.device)

    def fake_cat(tensors: tuple[FakeTensor, ...], dim: int) -> FakeTensor:
        assert dim == 1
        a, b = tensors
        return FakeTensor(
            [ra + rb for ra, rb in zip(a.data, b.data, strict=True)],
            dtype=a.dtype,
            device=a.device,
        )

    def fake_pad(t: FakeTensor, pad: tuple[int, int]) -> FakeTensor:
        return FakeTensor(
            [0.0] * pad[0] + list(t.data) + [0.0] * pad[1], t.dtype, t.device
        )

    def fake_layer_norm(t: FakeTensor, shape: tuple[int, ...]) -> FakeTensor:
        assert shape == t.shape and len(shape) == 1
        vals = t.data
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / len(vals)
        inv = 1.0 / math.sqrt(var + 1e-5)
        return FakeTensor([(x - mean) * inv for x in vals], t.dtype, t.device)

    def fake_forced_align(log_probs: FakeTensor, targets: FakeTensor, blank: int = 0):
        # Enforce every libtorchaudio.so precondition!
        assert log_probs.ndim == 3 and log_probs.shape[0] == 1
        assert log_probs.dtype == "float32" and log_probs._contiguous
        assert targets.ndim == 2 and targets.shape[0] == 1
        assert targets.dtype == "int32"
        assert log_probs.device == targets.device == "cpu"
        toks = targets.data[0]
        assert blank not in toks
        assert max(toks) < log_probs.shape[2]
        repeats = sum(1 for a, b in itertools.pairwise(toks) if a == b)
        assert log_probs.shape[1] >= len(toks) + repeats
        forced_calls.append(
            {"T": log_probs.shape[1], "L": len(toks), "C": log_probs.shape[2]}
        )
        spans = workers._ctc_forced_align_spans(log_probs.data[0], toks, blank)
        assert spans is not None
        path = [blank] * log_probs.shape[1]
        for tok, (s, e) in zip(toks, spans, strict=True):
            for f in range(s, e):
                path[f] = tok
        return FakeTensor([path], "int64"), FakeTensor([[0.0] * len(path)], "float32")

    def _fake_mod(name: str, **attrs: object) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        return mod

    fake_F = _fake_mod("torch.nn.functional", pad=fake_pad, layer_norm=fake_layer_norm)
    fake_nn = _fake_mod("torch.nn", functional=fake_F)
    fake_torch = _fake_mod(
        "torch",
        float32="float32",
        int32="int32",
        int64="int64",
        bool="bool",
        is_tensor=lambda x: isinstance(x, FakeTensor),
        zeros=lambda shape, dtype="float32": FakeTensor(
            [[0.0] * shape[1] for _ in range(shape[0])], dtype=dtype
        ),
        ones=lambda n, dtype="bool": FakeTensor([True] * n, dtype=dtype),
        tensor=lambda data, dtype="float32", device="cpu": FakeTensor(
            data, dtype=dtype, device=device
        ),
        inference_mode=FakeInferenceMode,
        log_softmax=fake_log_softmax,
        cat=fake_cat,
        nn=fake_nn,
    )
    fake_ta_F = _fake_mod("torchaudio.functional", forced_align=fake_forced_align)
    fake_ta = _fake_mod("torchaudio", functional=fake_ta_F)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_F)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
    monkeypatch.setitem(sys.modules, "torchaudio.functional", fake_ta_F)

    class FakeInnerWav2Vec2:
        def __call__(self, batch: FakeTensor, lengths: FakeTensor):
            assert batch.device == "cuda" and lengths.device == "cuda"
            # lengths must reflect padded >= ALIGN_MIN_SAMPLES so wav2vec2 never sees < 1 frame
            assert all(length >= workers.ALIGN_MIN_SAMPLES for length in lengths.data)
            # Verify each row was normalized individually (mean ~ 0 over active length, exact 0 in padding!)
            for row, length in zip(batch.data, lengths.data, strict=True):
                active = row[:length]
                assert abs(sum(active) / len(active)) < 1e-5
                assert all(v == 0.0 for v in row[length:])
            # Exact wav2vec2 7-conv output length formula: 400 samples -> 1 frame
            out_lens = [
                max(1, (length - workers.ALIGN_MIN_SAMPLES) // 320 + 1)
                for length in lengths.data
            ]
            max_t = max(out_lens)
            forward_calls.append({"batch": len(lengths.data), "out_lens": out_lens})
            logits = [
                [[0.0] * vocab for _ in range(max_t)] for _ in range(len(lengths.data))
            ]
            return (
                FakeTensor(logits, "float32", "cuda"),
                FakeTensor(out_lens, "int64", "cuda"),
            )

    class FakeWrappedWav2Vec2:
        normalize_waveform = True
        append_star = False

        def __init__(self):
            self.model = FakeInnerWav2Vec2()

        def __call__(self, *_args, **_kwargs):
            raise AssertionError(
                "must unwrap _Wav2Vec2Model instead of batch-normalizing"
            )

    # 3 seconds of non-constant audio so layer_norm is non-trivial
    sr = workers.SAMPLE_RATE
    audio = FakeTensor([math.sin(i * 0.01) + 0.5 for i in range(3 * sr)])
    segs = [
        {"start": 0.0, "end": 1.0, "text": "hello 1."},
        {"start": 1.0, "end": 2.1, "text": "co-op"},
    ]
    aligned = workers._align_speech_torch(
        segs,
        audio,
        FakeWrappedWav2Vec2(),
        {"language": "en", "dictionary": en_dict, "type": "torchaudio"},
        "cuda",
        _SentenceSplitter(),
    )
    # Both segments (~1.0s and ~1.1s, ratio 1.1 <= 1.25) ran in ONE single batched forward pass!
    assert len(forward_calls) == 1 and forward_calls[0]["batch"] == 2
    # Both had wildcards ('1', '.', '-') -> vocab expanded from 29 to 30 and forced_align succeeded!
    assert len(forced_calls) == 2 and all(c["C"] == vocab + 1 for c in forced_calls)
    assert [w["word"] for w in aligned[0]["words"]] == ["hello", "1."]
    assert [w["word"] for w in aligned[1]["words"]] == ["co-op"]

    # Also verify < ALIGN_MIN_SAMPLES (< 25ms, e.g. 1ms = 16 samples and 10ms = 160 samples)
    # pads to ALIGN_MIN_SAMPLES and passes padded lengths >= 400 (1 output frame -> 2-char
    # falls back cleanly to unaligned, 1-char aligns to that 1 frame without NaN/crash).
    short_aligned = workers._align_speech_torch(
        [
            {"start": 0.0, "end": 0.001, "text": "hi"},
            {"start": 0.01, "end": 0.02, "text": "a"},
        ],
        audio,
        FakeWrappedWav2Vec2(),
        {"language": "en", "dictionary": en_dict, "type": "torchaudio"},
        "cuda",
        _SentenceSplitter(),
    )
    assert len(short_aligned) == 2
    assert short_aligned[0]["words"] == []
    assert short_aligned[1]["words"] == [{"word": "a", "start": 0.01, "end": 0.02}]


def test_fast_align_ctc_spans_exclude_inter_word_blanks_and_keep_full_tail():
    """Document & guard the intentional CTC span delta vs WhisperX's stay-on-blank trellis."""
    en_dict = _make_en_dict()
    vocab = len(en_dict)
    # 10 frames (0.0s .. 1.0s): "hi" -> h=[0,1), blanks=[1,3), i=[3,5), blanks=[5,6), |=[6,7), b=[7,10)
    plan = [
        en_dict["h"],
        0,
        0,
        en_dict["i"],
        en_dict["i"],
        0,
        en_dict["|"],
        en_dict["b"],
        en_dict["b"],
        en_dict["b"],
    ]
    em = _make_peaked_emission(plan, vocab)
    toks = [en_dict["h"], en_dict["i"], en_dict["|"], en_dict["b"]]

    ctc_spans = workers._ctc_forced_align_spans(em, toks, 0)
    trellis_spans = workers._trellis_spans(em, toks, 0)
    # CTC excludes inter-char blanks and preserves full multi-frame tail ('b': 7..10).
    assert ctc_spans == [(0, 1), (3, 5), (6, 7), (7, 10)]
    # WhisperX stay-on-blank trellis absorbs blanks into preceding char and clips tail to 1 frame.
    assert trellis_spans == [(0, 3), (3, 6), (6, 7), (7, 8)]

    aligned = workers.align_segments(
        [{"start": 0.0, "end": 1.0, "text": "hi b"}],
        sample_count=workers.SAMPLE_RATE,
        emit_batches=lambda ranges: [(em, len(em)) for _ in ranges],
        metadata={"language": "en", "dictionary": en_dict, "type": "torchaudio"},
        sentence_splitter=_SentenceSplitter(),
    )
    assert aligned[0]["words"] == [
        {"word": "hi", "start": 0.0, "end": 0.5},
        {"word": "b", "start": 0.7, "end": 1.0},
    ]

"""The deployable worker app and its recognition logic, driven by stub engines.

Nothing here imports a GPU library or contacts Modal.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import pytest
from modal._utils.async_utils import synchronizer
from PIL import Image

from transcribe.model import APP, ASR, OCR, Layout, Speech

APP_FILE = Path(__file__).resolve().parents[2] / "workers" / "app.py"
GPU_MODULES = {"torch", "vllm", "whisperx", "numpy", "chandra", "transformers"}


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
    assert Layout.model_validate(replies[0]) == Layout(
        html="<p>30x40</p>", width=30, height=40
    )
    assert set(replies[1]) == {"error"} and "PNG" in replies[1]["error"]
    assert replies[2] == {"error": "lang must be one of: auto"}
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
    assert builtin_only(reply)
    assert listener.transcribed == [(pcm, "es")]
    [event] = logged(capsys)
    assert event["sha256"] == sha(pcm) and event["audio_seconds"] == 1.0
    assert (event["segments"], event["words"], event["language"]) == (2, 4, "es")
    assert "Hola" not in json.dumps(event)


def test_speech_with_explicit_language_skips_detection():
    listener = Listener("fr", SPANISH[:1])
    reply = listener.hear({"data": b"\x00\x00" * 8, "lang": "en"})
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
    assert Speech.model_validate(reply) == Speech(
        language=language, segments=[], warnings=["no speech detected"]
    )
    assert listener.transcribed == []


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

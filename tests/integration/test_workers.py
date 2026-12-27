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
        {"data": b"\x00\x00", "lang": "auto"},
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


def test_speech_decodes_lossless_flac_bit_identically_and_hashes_wire_bytes(
    tmp_path, capsys
):
    import math
    import wave
    from array import array

    from transcribe.media import payload, prepare

    rate, seconds = 16000, 3
    samples = array(
        "h",
        [
            int(
                9000 * math.sin(2 * math.pi * 440 * i / rate)
                + 2500 * math.sin(2 * math.pi * 1100 * i / rate)
            )
            if (i // 4000) % 2 == 0
            else 0
            for i in range(rate * seconds)
        ],
    )
    raw_pcm = samples.tobytes()
    wav = tmp_path / "clip.wav"
    with wave.open(str(wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(raw_pcm)

    req = prepare(wav, "a" * 64, None, None, None)
    flac_data = payload(wav, req, 1)
    assert flac_data.startswith(b"fLaC")
    assert len(flac_data) * 2 < len(raw_pcm)

    listener = Listener("es", SPANISH)
    reply = listener.hear({"data": flac_data, "lang": "auto"})
    assert builtin_only(reply)
    prov = Provenance.model_validate(reply.pop("provenance"))
    assert prov == Provenance(
        app=APP,
        settings=SPEECH_SETTINGS,
        revision=ASR,
        sha256=hashlib.sha256(flac_data).hexdigest(),
        input_id="in-1",
    )
    assert Speech.model_validate(reply).language == "es"
    assert listener.detected == [raw_pcm]
    assert listener.transcribed == [(raw_pcm, "es")]
    [event] = logged(capsys)
    assert event["sha256"] == sha(flac_data)
    assert event["bytes"] == len(flac_data)
    assert event["audio_seconds"] == float(seconds)


def test_speech_rejects_corrupt_and_truncated_flac(tmp_path):
    import math
    import wave
    from array import array

    from transcribe.media import payload, prepare

    samples = array(
        "h",
        [
            int(10000 * math.sin(2 * math.pi * 440 * i / 16000))
            for i in range(16000 * 2)
        ],
    )
    wav = tmp_path / "tone.wav"
    with wave.open(str(wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(samples.tobytes())

    req = prepare(wav, "b" * 64, None, None, None)
    good_flac = payload(wav, req, 1)

    pos = 4
    while pos + 4 <= len(good_flac):
        header = good_flac[pos : pos + 4]
        pos += 4 + int.from_bytes(header[1:4], "big")
        if header[0] & 0x80:
            break
    assert pos < len(good_flac)

    flipped = (
        good_flac[: pos + 40]
        + bytes([good_flac[pos + 40] ^ 0xFF])
        + good_flac[pos + 41 :]
    )
    truncated = good_flac[: pos + 40]

    for bad in (b"fLaC", b"fLaC" + b"\x00" * 64, truncated, flipped):
        listener = Listener("es", SPANISH)
        reply = listener.hear({"data": bad, "lang": "auto"})
        assert set(reply) == {"error"} and "FLAC" in reply["error"]
        assert listener.detected == listener.transcribed == []


def test_speech_accepts_empty_flac_stream_as_no_speech(tmp_path):
    import wave

    empty_wav = tmp_path / "empty.wav"
    with wave.open(str(empty_wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"")
    empty_flac = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            f"file:{empty_wav}",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            "-c:a",
            "flac",
            "-f",
            "flac",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    assert empty_flac.startswith(b"fLaC")
    listener = Listener("es", SPANISH)
    reply = listener.hear({"data": empty_flac, "lang": "auto"})
    prov = Provenance.model_validate(reply.pop("provenance"))
    assert prov.sha256 == hashlib.sha256(empty_flac).hexdigest()
    assert Speech.model_validate(reply) == Speech(
        language=None, segments=[], warnings=["no speech detected"]
    )
    assert listener.detected == listener.transcribed == []

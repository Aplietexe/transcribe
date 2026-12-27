"""The deployable worker app and its recognition logic, driven by stub engines.

Nothing here imports a GPU library or contacts Modal.
"""

import gc
import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
import types
import weakref
from dataclasses import dataclass, field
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


def _modal_load_closure(cls) -> dict[str, object]:
    svc = synchronizer._translate_in(cls._get_class_service_function())
    closure = svc._load.__closure__
    assert closure is not None
    return dict(
        zip(
            svc._load.__code__.co_freevars,
            (cell.cell_contents for cell in closure),
            strict=True,
        )
    )


def test_app_deploys_two_l4_classes_with_one_recognize_method():
    assert workers.app.name == APP
    assert workers.WORKER["min_containers"] == 0
    assert workers.WORKER["max_containers"] == 1
    assert workers.WORKER["retries"] == 0
    assert workers.OCR_SCALEDOWN_WINDOW == 180
    assert workers.SPEECH_SCALEDOWN_WINDOW == 60
    assert workers.OCR_WAIT_MS == 1500
    assert not workers.WORKER.get("block_network", False)
    assert workers.OFFLINE["HF_HUB_OFFLINE"] == "1"
    assert workers.OFFLINE["TRANSFORMERS_OFFLINE"] == "1"
    for cls, expected_scaledown in (
        (workers.OCR, 180),
        (workers.Speech, 60),
    ):
        assert list(cls._get_method_names()) == ["recognize"]
        assert cls._get_class_service_function()._spec_.gpus == "L4"
        cfg = _modal_load_closure(cls)
        assert cfg["min_containers"] == 0
        assert cfg["max_containers"] == 1
        assert cfg["scaledown_window"] == expected_scaledown
        assert cfg["block_network"] is False
    method = workers.OCR._get_partial_functions()["recognize"]
    params = synchronizer._translate_in(method).params
    assert (params.batch_max_size, params.batch_wait_ms) == (4, 1500)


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


def test_decode_png_skips_convert_for_rgb_and_converts_other_modes(monkeypatch):
    convert_calls = 0
    original_convert = Image.Image.convert

    def tracked_convert(self, *args, **kwargs):
        nonlocal convert_calls
        convert_calls += 1
        return original_convert(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "convert", tracked_convert)

    rgb_buf = BytesIO()
    Image.new("RGB", (8, 6), (12, 34, 56)).save(rgb_buf, "PNG")
    rgb_bytes = rgb_buf.getvalue()
    decoded_rgb = workers.decode_png(rgb_bytes)
    assert decoded_rgb.mode == "RGB"
    assert decoded_rgb.size == (8, 6)
    assert decoded_rgb.getpixel((0, 0)) == (12, 34, 56)
    assert convert_calls == 0

    with pytest.raises(workers.Rejected, match="PNG"):
        workers.decode_png(rgb_bytes[: len(rgb_bytes) // 2])

    for mode, color, expected in (
        ("L", 120, (120, 120, 120)),
        ("RGBA", (10, 20, 30, 128), (10, 20, 30)),
        ("P", 0, (0, 0, 0)),
    ):
        before = convert_calls
        buf = BytesIO()
        Image.new(mode, (4, 4), color).save(buf, "PNG")
        converted = workers.decode_png(buf.getvalue())
        assert converted.mode == "RGB"
        assert converted.getpixel((0, 0)) == expected
        assert convert_calls == before + 1


def test_read_pages_hashes_once_and_checks_looping_once_per_completion(monkeypatch):
    sha_calls = 0
    original_sha256 = hashlib.sha256

    def counted_sha256(data=b""):
        nonlocal sha_calls
        sha_calls += 1
        return original_sha256(data)

    monkeypatch.setattr(workers.hashlib, "sha256", counted_sha256)

    loop_checks: list[str] = []
    engine = Pages(loops={(50, 60): 1})

    def tracked_looping(text: str) -> bool:
        loop_checks.append(text)
        return engine.looping(text)

    first, second = png(30, 40), png(50, 60)
    replies = workers.read_pages(
        [{"data": first, "lang": "auto"}, {"data": second, "lang": "auto"}],
        lambda image: image,
        engine.generate,
        tracked_looping,
        {"worker": "w1", "batch": 1, "first_input": "in-ocr"},
    )
    assert sha_calls == 2
    assert loop_checks == ["<p>30x40</p>", "<p>50x60</p> loop", "<p>50x60</p>"]
    assert [r["html"] for r in replies] == ["<p>30x40</p>", "<p>50x60</p>"]
    assert Provenance.model_validate(replies[0]["provenance"]) == Provenance(
        app=APP,
        settings=OCR_SETTINGS,
        revision=OCR,
        sha256=original_sha256(first).hexdigest(),
        input_id="in-ocr",
    )
    assert Provenance.model_validate(replies[1]["provenance"]) == Provenance(
        app=APP,
        settings=OCR_SETTINGS,
        revision=OCR,
        sha256=original_sha256(second).hexdigest(),
        input_id="in-ocr",
    )


def test_hear_hashes_once_and_runs_cleanup_in_finally(monkeypatch):
    sha_calls = 0
    original_sha256 = hashlib.sha256

    def counted_sha256(data=b""):
        nonlocal sha_calls
        sha_calls += 1
        return original_sha256(data)

    monkeypatch.setattr(workers.hashlib, "sha256", counted_sha256)

    cleanups = 0

    def cleanup() -> None:
        nonlocal cleanups
        cleanups += 1

    pcm = b"\x01\x00" * 1600
    listener = Listener("es", SPANISH)
    reply = workers.hear(
        {"data": pcm, "lang": "auto"},
        listener.detect,
        listener.transcribe,
        {"worker": "w2", "input": "in-2"},
        cleanup=cleanup,
    )
    assert sha_calls == 1
    assert cleanups == 1
    assert Provenance.model_validate(reply["provenance"]) == Provenance(
        app=APP,
        settings=SPEECH_SETTINGS,
        revision=ASR,
        sha256=original_sha256(pcm).hexdigest(),
        input_id="in-2",
    )

    def failing_transcribe(_pcm: bytes, _language: str):
        raise RuntimeError("cuda oom")

    with pytest.raises(RuntimeError, match="cuda oom"):
        workers.hear(
            {"data": pcm, "lang": "es"},
            listener.detect,
            failing_transcribe,
            {"worker": "w2", "input": "in-3"},
            cleanup=cleanup,
        )
    assert sha_calls == 2
    assert cleanups == 2

    bad = workers.hear(
        {"data": b"\x00\x00\x00", "lang": "auto"},
        listener.detect,
        listener.transcribe,
        {"worker": "w2", "input": "in-4"},
        cleanup=cleanup,
    )
    assert set(bad) == {"error"}
    assert sha_calls == 3
    assert cleanups == 3


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


ES_MARKER = 0x2001
EN_MARKER = 0x4001


def _pcm_with_speech(
    total_seconds: int, spans: list[tuple[float, float, int]]
) -> bytes:
    buf = bytearray(total_seconds * workers.SAMPLE_RATE * 2)
    for start_s, end_s, sample_value in spans:
        start_i = int(start_s * workers.SAMPLE_RATE)
        end_i = int(end_s * workers.SAMPLE_RATE)
        buf[start_i * 2 : end_i * 2] = struct.pack("<h", sample_value) * (
            end_i - start_i
        )
    return bytes(buf)


class _FakeArray:
    def __init__(
        self, raw: bytes, np_mod, *, scale: float = 1.0, is_float: bool = False
    ):
        self._raw = raw
        self._np = np_mod
        self._scale = _f32(scale)
        self._is_float = is_float

    def __len__(self) -> int:
        return len(self._raw) // 2

    def astype(self, dtype):
        assert dtype is self._np.float32
        self._np.astype_calls += 1
        arr = _FakeArray(self._raw, self._np, scale=1.0, is_float=True)
        self._np.allocated_lengths.append(len(arr))
        return arr

    def __imul__(self, factor):
        assert self._is_float
        self._np.imul_calls += 1
        self._scale = _f32(self._scale * float(factor))
        return self

    def __truediv__(self, _other):
        raise AssertionError("samples() must scale in place with *=, not /")

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            assert step == 1
            return _FakeArray(
                self._raw[start * 2 : stop * 2],
                self._np,
                scale=self._scale,
                is_float=self._is_float,
            )
        sample = struct.unpack_from("<h", self._raw, key * 2)[0]
        return _f32(_f32(float(sample)) * self._scale) if self._is_float else sample

    def tolist(self) -> list[float]:
        samples = struct.unpack(f"<{len(self)}h", self._raw)
        if not self._is_float:
            return [float(v) for v in samples]
        return [_f32(_f32(float(v)) * self._scale) for v in samples]

    def first_nonzero_sample(self) -> int | None:
        trimmed = self._raw.lstrip(b"\x00")
        if not trimmed:
            return None
        sample_idx = (len(self._raw) - len(trimmed)) // 2
        return struct.unpack_from("<h", self._raw, sample_idx * 2)[0]


@dataclass
class _SpeechRuntimeState:
    window_lengths: list[int] = field(default_factory=list)
    detect_snippets: list[tuple[int, int | None]] = field(default_factory=list)
    transcribed_values: list[list[float]] = field(default_factory=list)
    audio_refs: list[weakref.ReferenceType[_FakeArray]] = field(default_factory=list)
    loaded_aligners: list[str] = field(default_factory=list)
    align_calls: list[tuple[str, str]] = field(default_factory=list)
    empty_cache_calls: int = 0
    live_audio_during_empty_cache: list[int] = field(default_factory=list)


class _FakeNumpyModule(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("numpy")
        self.astype_calls = 0
        self.imul_calls = 0
        self.allocated_lengths: list[int] = []
        self.float32 = _f32

    def frombuffer(self, buf: bytes | memoryview, dtype: str = "<i2") -> _FakeArray:
        assert dtype == "<i2"
        return _FakeArray(bytes(buf), self)


class _FakeWhisperXModule(types.ModuleType):
    def __init__(self, asr, state: _SpeechRuntimeState) -> None:
        super().__init__("whisperx")
        self._asr = asr
        self._state = state

    def load_model(self, *_args, **_kwargs):
        return self._asr

    def load_align_model(
        self, language: str, device: str, model_name: str, model_dir: str
    ) -> tuple[str, str]:
        assert device == "cuda"
        assert model_name == workers.ALIGNERS[language].bundle
        assert model_dir == str(workers.ALIGN_DIR)
        self._state.loaded_aligners.append(language)
        return (f"model:{language}", f"meta:{language}")

    def align(
        self,
        segs: list[dict],
        model: str,
        metadata: str,
        _audio: _FakeArray,
        device: str,
        return_char_alignments: bool = False,
    ) -> dict[str, list[dict]]:
        assert device == "cuda"
        assert return_char_alignments is False
        self._state.align_calls.append((model, metadata))
        return {"segments": segs}


class _FakeTorchModule(types.ModuleType):
    def __init__(self, cuda) -> None:
        super().__init__("torch")
        self.cuda = cuda


def _load_speech_runtime(
    monkeypatch,
    *,
    cuda_available: bool = True,
    segments: list[dict] | None = None,
    transcribe_error: str | None = None,
):
    state = _SpeechRuntimeState()
    fake_np = _FakeNumpyModule()

    class FakeVad:
        def preprocess_audio(self, audio: _FakeArray) -> _FakeArray:
            state.window_lengths.append(len(audio))
            return audio

        def __call__(self, payload: dict) -> list[tuple[float, float]]:
            audio: _FakeArray = payload["waveform"]
            assert payload["sample_rate"] == workers.SAMPLE_RATE
            raw = audio._raw
            spans: list[tuple[float, float]] = []
            offset = 0
            while offset < len(raw):
                tail = raw[offset:].lstrip(b"\x00")
                if not tail:
                    break
                start_byte = len(raw) - len(tail)
                rel_end = tail.find(b"\x00\x00")
                end_byte = len(raw) if rel_end == -1 else start_byte + rel_end
                start_i = start_byte // 2
                end_i = (end_byte + 1) // 2
                spans.append(
                    (start_i / workers.SAMPLE_RATE, end_i / workers.SAMPLE_RATE)
                )
                offset = end_byte
            return spans

        def merge_chunks(
            self, scores: list[tuple[float, float]], max_chunk: float, **_kwargs
        ) -> list[dict[str, float]]:
            return [
                {"start": start, "end": min(end, start + max_chunk)}
                for start, end in scores
            ]

    class FakeAsr:
        def __init__(self) -> None:
            self.vad_model = FakeVad()
            self._vad_params = {"vad_onset": 0.5, "vad_offset": 0.363}

        def detect_language(self, snippet: _FakeArray) -> str:
            marker = snippet.first_nonzero_sample()
            state.detect_snippets.append((len(snippet), marker))
            if marker == ES_MARKER:
                return "es"
            if marker == EN_MARKER:
                return "en"
            return "unknown"

        def transcribe(self, audio: _FakeArray, batch_size: int, language: str) -> dict:
            assert batch_size == workers.SPEECH_BATCH
            state.audio_refs.append(weakref.ref(audio))
            if len(audio) <= 64:
                state.transcribed_values.append(audio.tolist())
            if transcribe_error is not None:
                raise RuntimeError(transcribe_error)
            return {"segments": list(segments) if segments is not None else []}

    fake_whisperx = _FakeWhisperXModule(FakeAsr(), state)

    def _on_empty_cache() -> None:
        gc.collect()
        state.empty_cache_calls += 1
        state.live_audio_during_empty_cache.append(
            sum(1 for ref in state.audio_refs if ref() is not None)
        )

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda: "Fake L4",
        empty_cache=_on_empty_cache,
    )
    fake_torch = _FakeTorchModule(fake_cuda)

    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "whisperx", fake_whisperx)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    user_cls = synchronizer._translate_in(workers.Speech)._user_cls
    load_fn = synchronizer._translate_in(user_cls.load).raw_f
    speech = user_cls()
    load_fn(speech)
    return speech, fake_np, state


def test_speech_samples_in_place_float32_exact_values(monkeypatch):
    speech, fake_np, state = _load_speech_runtime(monkeypatch, segments=[])
    values = [-32768, -32767, -16384, -1, 0, 1, 16384, 32767]
    pcm = struct.pack(f"<{len(values)}h", *values)

    reply = workers.hear(
        {"data": pcm, "lang": "en"},
        *speech.engine,
        {"worker": speech.worker, "input": "in-samples"},
        cleanup=speech.cleanup,
    )
    assert reply["language"] == "en"
    assert fake_np.astype_calls == 1
    assert fake_np.imul_calls == 1
    expected = [_f32(v / 32768.0) for v in values]
    [actual] = state.transcribed_values
    assert actual == expected
    assert all(-1.0 <= v < 1.0 for v in actual)
    assert state.empty_cache_calls == 1
    assert state.live_audio_during_empty_cache == [0]


def test_speech_progressive_detect_windows_intro_boundary_and_silence(monkeypatch):
    speech, _fake_np, state = _load_speech_runtime(monkeypatch, segments=[])
    detect, _transcribe = speech.engine

    # 1. Early speech in a 600s recording stops after the 60s initial window.
    early = _pcm_with_speech(600, [(5.0, 10.0, ES_MARKER)])
    assert detect(early) == "es"
    assert state.window_lengths == [60 * workers.SAMPLE_RATE]
    assert state.detect_snippets == [(5 * workers.SAMPLE_RATE, ES_MARKER)]

    # 2. Silent intro > 60s advances into the 240s stepping window (5s overlap) and stops early.
    state.window_lengths.clear()
    state.detect_snippets.clear()
    late_intro = _pcm_with_speech(600, [(90.0, 100.0, EN_MARKER)])
    assert detect(late_intro) == "en"
    assert state.window_lengths == [
        60 * workers.SAMPLE_RATE,
        240 * workers.SAMPLE_RATE,
    ]
    assert state.detect_snippets == [(10 * workers.SAMPLE_RATE, EN_MARKER)]

    # 3. Speech straddling the 60s window boundary extends up to 30s from speech onset.
    state.window_lengths.clear()
    state.detect_snippets.clear()
    boundary = _pcm_with_speech(600, [(59.5, 68.0, ES_MARKER)])
    assert detect(boundary) == "es"
    assert state.window_lengths == [60 * workers.SAMPLE_RATE]
    assert state.detect_snippets == [(30 * workers.SAMPLE_RATE, ES_MARKER)]

    # 4. Short silent-intro clip (matching test_language.py: 32s silence + 10s speech) uses 1 window.
    state.window_lengths.clear()
    state.detect_snippets.clear()
    short_intro = _pcm_with_speech(42, [(32.0, 42.0, ES_MARKER)])
    assert detect(short_intro) == "es"
    assert state.window_lengths == [42 * workers.SAMPLE_RATE]
    assert state.detect_snippets == [(10 * workers.SAMPLE_RATE, ES_MARKER)]

    # 5. All-silent 400s recording scans cleanly to the end and returns None.
    state.window_lengths.clear()
    state.detect_snippets.clear()
    silent = bytes(400 * workers.SAMPLE_RATE * 2)
    assert detect(silent) is None
    assert state.window_lengths == [
        60 * workers.SAMPLE_RATE,
        240 * workers.SAMPLE_RATE,
        110 * workers.SAMPLE_RATE,
    ]
    assert state.detect_snippets == []
    assert detect(b"") is None


def test_speech_lazy_aligners_and_cuda_cleanup(monkeypatch):
    speech, _fake_np, state = _load_speech_runtime(monkeypatch, segments=SPANISH)
    assert speech.aligners == {}
    assert state.loaded_aligners == []

    pcm = _pcm_with_speech(1, [(0.0, 0.5, ES_MARKER)])

    # First Spanish call loads only "es".
    reply_es_1 = workers.hear(
        {"data": pcm, "lang": "es"},
        *speech.engine,
        {"worker": speech.worker, "input": "in-es-1"},
        cleanup=speech.cleanup,
    )
    assert reply_es_1["language"] == "es"
    assert state.loaded_aligners == ["es"]
    assert set(speech.aligners) == {"es"}
    assert state.empty_cache_calls == 1
    assert state.live_audio_during_empty_cache == [0]

    # Second Spanish call reuses cached aligner without reloading.
    workers.hear(
        {"data": pcm, "lang": "es"},
        *speech.engine,
        {"worker": speech.worker, "input": "in-es-2"},
        cleanup=speech.cleanup,
    )
    assert state.loaded_aligners == ["es"]
    assert state.empty_cache_calls == 2
    assert state.live_audio_during_empty_cache == [0, 0]

    # English call loads "en" on first use and caches it alongside "es".
    workers.hear(
        {"data": pcm, "lang": "en"},
        *speech.engine,
        {"worker": speech.worker, "input": "in-en-1"},
        cleanup=speech.cleanup,
    )
    assert state.loaded_aligners == ["es", "en"]
    assert set(speech.aligners) == {"es", "en"}
    assert state.align_calls == [
        ("model:es", "meta:es"),
        ("model:es", "meta:es"),
        ("model:en", "meta:en"),
    ]
    assert state.empty_cache_calls == 3

    # Transcription failure still deletes audio in transcribe() and empties CUDA cache.
    failing_speech, _np2, fail_state = _load_speech_runtime(
        monkeypatch, transcribe_error="boom"
    )
    with pytest.raises(RuntimeError, match="boom") as exc_info:
        workers.hear(
            {"data": pcm, "lang": "es"},
            *failing_speech.engine,
            {"worker": failing_speech.worker, "input": "in-fail"},
            cleanup=failing_speech.cleanup,
        )
    tb = exc_info.tb
    transcribe_frames = []
    while tb is not None:
        if (
            tb.tb_frame.f_code.co_name == "transcribe"
            and tb.tb_frame.f_code.co_filename == str(APP_FILE)
        ):
            transcribe_frames.append(tb.tb_frame)
        tb = tb.tb_next
    assert len(transcribe_frames) == 1
    assert "audio" not in transcribe_frames[0].f_locals
    assert fail_state.empty_cache_calls == 1
    del transcribe_frames, exc_info
    gc.collect()
    assert fail_state.audio_refs[0]() is None

    # When CUDA is unavailable, empty_cache is not called.
    cpu_speech, _np3, cpu_state = _load_speech_runtime(
        monkeypatch, cuda_available=False, segments=[]
    )
    workers.hear(
        {"data": pcm, "lang": "en"},
        *cpu_speech.engine,
        {"worker": cpu_speech.worker, "input": "in-cpu"},
        cleanup=cpu_speech.cleanup,
    )
    assert cpu_state.loaded_aligners == []
    assert cpu_state.empty_cache_calls == 0

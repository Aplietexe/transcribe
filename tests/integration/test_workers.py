"""The deployable worker app and its recognition logic, driven by stub engines.

Nothing here imports a GPU library or contacts Modal.
"""

import array
import hashlib
import importlib.util
import json
import struct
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


def _reference_ocr_size(
    width: int, height: int, min_dim: int = 1536
) -> tuple[int, int]:
    """Exact dimension math of legacy MIN_IMAGE_DIM upscale + chandra scale_to_fit."""
    if width <= 0 or height <= 0:
        return width, height
    short = min(width, height)
    if short < min_dim:
        k = min_dim / short
        width, height = int(width * k), int(height * k)
    original_ar = width / height
    current_pixels = width * height
    max_pixels = 3072 * 2048
    min_pixels = 1792 * 28
    grid_size = 28
    scale = 1.0
    if current_pixels > max_pixels:
        scale = (max_pixels / current_pixels) ** 0.5
    elif current_pixels < min_pixels:
        scale = (min_pixels / current_pixels) ** 0.5
    w_blocks = max(1, round((width * scale) / grid_size))
    h_blocks = max(1, round((height * scale) / grid_size))
    while (w_blocks * h_blocks * grid_size * grid_size) > max_pixels:
        if w_blocks == 1 and h_blocks == 1:
            break
        if w_blocks == 1:
            h_blocks -= 1
            continue
        if h_blocks == 1:
            w_blocks -= 1
            continue
        ar_w_loss = abs(((w_blocks - 1) / h_blocks) - original_ar)
        ar_h_loss = abs((w_blocks / (h_blocks - 1)) - original_ar)
        if ar_w_loss < ar_h_loss:
            w_blocks -= 1
        else:
            h_blocks -= 1
    return w_blocks * grid_size, h_blocks * grid_size


def test_ocr_prepare_single_pass_matches_scale_to_fit_and_avoids_huge_intermediate():
    shapes = [
        (1, 1),
        (10, 10),
        (28, 28),
        (400, 600),
        (600, 400),
        (1536, 1536),
        (1540, 1540),
        (2044, 2912),
        (2480, 3508),
        (4000, 3000),
        (6000, 8000),
        (200, 2000),
        (100, 4000),
        (50, 5000),
        (10, 5000),
        (5000, 10),
        (1, 50000),
        (50000, 1),
    ]
    for size in shapes:
        expected = _reference_ocr_size(*size)
        got = workers.ocr_target_size(size)
        assert got == expected, f"{size}: {got} != {expected}"
        assert got[0] * got[1] <= 3072 * 2048
        assert got[0] % 28 == 0 and got[1] % 28 == 0

    class SpyImage:
        def __init__(self, image: Image.Image):
            self._image = image
            self.resizes: list[tuple[tuple[int, int], object]] = []

        @property
        def size(self) -> tuple[int, int]:
            return self._image.size

        def resize(self, size: tuple[int, int], resample=None):
            self.resizes.append((size, resample))
            return self._image.resize(size, resample=resample)

    for size in [(400, 600), (50, 5000), (10, 5000)]:
        spy = SpyImage(Image.new("RGB", size, "white"))
        out = workers.prepare_ocr_image(spy)
        expected = _reference_ocr_size(*size)
        assert out.size == expected
        assert spy.resizes == [(expected, Image.Resampling.LANCZOS)]

    exact = SpyImage(Image.new("RGB", (1540, 1540), "white"))
    assert workers.prepare_ocr_image(exact) is exact
    assert exact.resizes == []


def test_decode_png_avoids_redundant_rgb_copy_and_handles_modes(monkeypatch):
    rgb_buf = BytesIO()
    Image.new("RGB", (16, 12), (10, 20, 30)).save(rgb_buf, "PNG")
    rgb_bytes = rgb_buf.getvalue()

    real_convert = Image.Image.convert
    convert_calls: list[tuple[str, str | None]] = []

    def tracked_convert(self, mode=None, *args, **kwargs):
        convert_calls.append((self.mode, mode))
        return real_convert(self, mode, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "convert", tracked_convert)
    decoded_rgb = workers.decode_png(rgb_bytes)
    assert decoded_rgb.mode == "RGB"
    assert decoded_rgb.size == (16, 12)
    assert decoded_rgb.getpixel((0, 0)) == (10, 20, 30)
    assert convert_calls == []

    gray_buf = BytesIO()
    Image.new("L", (8, 8), 128).save(gray_buf, "PNG")
    decoded_gray = workers.decode_png(gray_buf.getvalue())
    assert decoded_gray.mode == "RGB"
    assert decoded_gray.getpixel((0, 0)) == (128, 128, 128)
    assert convert_calls == [("L", "RGB")]

    with pytest.raises(workers.Rejected, match="not a readable PNG image"):
        workers.decode_png(rgb_bytes[: len(rgb_bytes) // 2])


def test_pcm_samples_in_place_and_bit_exact():
    class FakeNumpy:
        def __init__(self):
            self.empty_calls: list[tuple[int, object]] = []
            self.multiply_outs: list[object] = []

        @staticmethod
        def float32(value: float) -> float:
            return struct.unpack("<f", struct.pack("<f", value))[0]

        @staticmethod
        def frombuffer(buf, dtype=None):
            assert dtype == "<i2"
            arr = array.array("h")
            arr.frombytes(buf)
            if sys.byteorder != "little":
                arr.byteswap()
            return arr

        def empty(self, n: int, dtype=None):
            assert dtype is self.float32
            self.empty_calls.append((n, dtype))
            return array.array("f", [0.0]) * n

        def multiply(self, raw, scale, *, out=None):
            assert out is not None
            self.multiply_outs.append(out)
            scale_f32 = self.float32(scale)
            for i, sample in enumerate(raw):
                out[i] = self.float32(self.float32(float(sample)) * scale_f32)
            return out

    fake_np = FakeNumpy()
    values = [
        -32768,
        -32767,
        -16384,
        -1,
        0,
        1,
        16384,
        32767,
        *range(-32000, 32001, 257),
    ]
    pcm = struct.pack(f"<{len(values)}h", *values)
    out = workers.pcm_samples(pcm, fake_np)
    assert len(fake_np.empty_calls) == 1
    assert fake_np.empty_calls[0][0] == len(values)
    assert fake_np.multiply_outs == [out]
    for sample, got in zip(values, out, strict=True):
        expected_bits = struct.pack("<f", float(sample) / 32768.0)
        got_bits = struct.pack("<f", got)
        assert got_bits == expected_bits

    sliced = workers.pcm_samples(memoryview(pcm)[4:12], fake_np)
    assert list(sliced) == list(out[2:6])
    assert list(workers.pcm_samples(b"", fake_np)) == []


def _pcm_with_speech(total_s: int, spans: list[tuple[float, float, int]]) -> bytes:
    """Create s16le 16 kHz PCM where speech spans hold a constant int16 marker."""
    sr = workers.SAMPLE_RATE
    samples = array.array("h", [0]) * (total_s * sr)
    for start_s, end_s, marker in spans:
        lo = int(start_s * sr)
        hi = int(end_s * sr)
        samples[lo:hi] = array.array("h", [marker]) * (hi - lo)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


class FakeSpeechPipeline:
    """Lightweight stub matching WhisperX VAD/ASR/align interfaces without numpy."""

    def __init__(self):
        self.sample_calls: list[int] = []
        self.vad_lengths: list[int] = []
        self.detected_chunks: list[tuple[int, int]] = []
        self.transcribe_lengths: list[int] = []
        self._vad_params = {"vad_onset": 0.5, "vad_offset": 0.363}

    def samples(self, pcm):
        self.sample_calls.append(len(pcm) // 2)
        arr = array.array("h")
        arr.frombytes(pcm)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr

    @staticmethod
    def preprocess_audio(audio):
        return audio

    def __call__(self, payload: dict):
        audio = payload["waveform"]
        self.vad_lengths.append(len(audio))
        sr = workers.SAMPLE_RATE
        step = sr // 2  # 0.5s frame resolution
        active: list[tuple[float, float]] = []
        start = None
        for idx in range(0, len(audio), step):
            nonzero = audio[idx] != 0
            t = idx / sr
            if nonzero and start is None:
                start = t
            elif not nonzero and start is not None:
                active.append((start, t))
                start = None
        if start is not None:
            active.append((start, len(audio) / sr))
        return active

    @staticmethod
    def merge_chunks(scores, chunk_size, onset, offset):
        del onset, offset
        return [{"start": s, "end": min(e, s + chunk_size)} for s, e in scores if e > s]

    def detect_language(self, chunk):
        marker = next((v for v in chunk[::800] if v != 0), 0)
        self.detected_chunks.append((len(chunk), marker))
        return {1000: "es", 2000: "en"}.get(marker, "fr")

    def transcribe(self, audio, batch_size, language):
        del batch_size
        self.transcribe_lengths.append(len(audio))
        return {
            "segments": [{"start": 0.0, "end": 1.0, "text": f"spoken {language}"}],
            "language": language,
        }

    @staticmethod
    def align(segments, model, metadata, audio, device, return_char_alignments=False):
        del model, metadata, audio, device, return_char_alignments
        return {
            "segments": [
                s
                | {"words": [{"word": s["text"], "start": s["start"], "end": s["end"]}]}
                for s in segments
            ]
        }

    def hear(self, pcm: bytes, lang: str = "auto") -> dict:
        aligners = {"es": ("m-es", "meta-es"), "en": ("m-en", "meta-en")}
        detect, transcribe = workers.speech_handlers(
            self.samples, self, self, aligners, self.align
        )
        return workers.hear(
            {"data": pcm, "lang": lang},
            detect,
            transcribe,
            {"worker": "w", "input": "i"},
        )


def test_progressive_detect_immediate_speech_skips_full_file_vad():
    sr = workers.SAMPLE_RATE
    pcm = _pcm_with_speech(300, [(1.0, 12.0, 1000)])
    pipe = FakeSpeechPipeline()
    reply = pipe.hear(pcm, "auto")
    assert reply["language"] == "es"
    # Only the 30s prefix was run through VAD during detect (not all 300s).
    assert pipe.vad_lengths == [30 * sr]
    assert pipe.sample_calls == [30 * sr, 300 * sr]
    assert pipe.transcribe_lengths == [300 * sr]


def test_progressive_detect_expands_for_silent_intro_and_edge_clipped_speech():
    sr = workers.SAMPLE_RATE
    # 32s silent intro (mirrors tests/live/test_language.py) inside a 300s recording.
    pcm_intro = _pcm_with_speech(300, [(32.0, 42.0, 1000)])
    pipe_intro = FakeSpeechPipeline()
    reply_intro = pipe_intro.hear(pcm_intro, "auto")
    assert reply_intro["language"] == "es"
    assert pipe_intro.vad_lengths == [30 * sr, 120 * sr]
    assert pipe_intro.detected_chunks == [(10 * sr, 1000)]

    # Speech starting at 29.5s (0.5s clipped at the 30s edge) triggers a 30s follow-up.
    pcm_edge = _pcm_with_speech(90, [(29.5, 42.0, 2000)])
    pipe_edge = FakeSpeechPipeline()
    reply_edge = pipe_edge.hear(pcm_edge, "auto")
    assert reply_edge["language"] == "en"
    assert len(pipe_edge.vad_lengths) == 2
    assert pipe_edge.detected_chunks == [(int(12.5 * sr), 2000)]


def test_progressive_detect_pure_silence_bounds_window_size_and_skips_transcribe():
    sr = workers.SAMPLE_RATE
    pcm_silent = _pcm_with_speech(900, [])
    pipe = FakeSpeechPipeline()
    reply = pipe.hear(pcm_silent, "auto")
    assert reply["language"] is None
    assert reply["segments"] == []
    assert reply["warnings"] == ["no speech detected"]
    assert max(pipe.vad_lengths) == 600 * sr
    assert pipe.transcribe_lengths == []


def test_hear_reuses_samples_on_short_auto_and_explicit_lang():
    sr = workers.SAMPLE_RATE
    short_pcm = _pcm_with_speech(10, [(1.0, 5.0, 1000)])
    pipe_auto = FakeSpeechPipeline()
    reply_auto = pipe_auto.hear(short_pcm, "auto")
    assert reply_auto["language"] == "es"
    assert pipe_auto.sample_calls == [10 * sr]
    assert pipe_auto.transcribe_lengths == [10 * sr]

    long_pcm = _pcm_with_speech(90, [(1.0, 5.0, 2000)])
    pipe_explicit = FakeSpeechPipeline()
    reply_explicit = pipe_explicit.hear(long_pcm, "en")
    assert reply_explicit["language"] == "en"
    assert pipe_explicit.vad_lengths == []
    assert pipe_explicit.sample_calls == [90 * sr]


def test_hear_and_read_pages_hash_each_unit_once(monkeypatch):
    real_sha256 = hashlib.sha256
    calls: list[int] = []

    def counting_sha256(data=b""):
        calls.append(len(data))
        return real_sha256(data)

    monkeypatch.setattr(workers.hashlib, "sha256", counting_sha256)

    pcm = b"\x01\x00" * 1600
    listener = Listener("es", SPANISH)
    reply = listener.hear({"data": pcm, "lang": "auto"})
    assert reply["provenance"]["sha256"] == real_sha256(pcm).hexdigest()
    assert calls == [len(pcm)]

    calls.clear()
    p1, p2 = png(24, 24), png(32, 32)
    engine = Pages()
    replies = engine.read([{"data": p1, "lang": "auto"}, {"data": p2, "lang": "auto"}])
    assert replies[0]["provenance"]["sha256"] == real_sha256(p1).hexdigest()
    assert replies[1]["provenance"]["sha256"] == real_sha256(p2).hexdigest()
    assert calls == [len(p1), len(p2)]

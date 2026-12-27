"""The deployable worker app and its recognition logic, driven by stub engines.

Nothing here imports a GPU library or contacts Modal.
"""

import hashlib
import json
import runpy
import subprocess
import sys
from io import BytesIO
from unittest.mock import Mock

import modal
import numpy as np
import pytest
from modal._partial_function import _find_callables_for_obj, _PartialFunctionFlags
from PIL import Image

from tests.fakes.audio import speech_flac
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
from workers import app as workers

APP_FILE = workers.__file__
GPU_MODULES = {"torch", "vllm", "whisperx", "numpy", "nltk", "chandra", "transformers"}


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


def test_app_deploys_two_l4_classes_with_one_recognize_method(monkeypatch):
    # Modal 1.7.1 omits autoscaling and snapshot settings from FunctionInfo.
    register = modal.App.cls
    env = modal.Image.env
    environments = {}
    scaling = {}

    def record_env(image, variables):
        configured = env(image, variables)
        environments[configured] = variables.copy()
        return configured

    def check_registration(app, **options):
        variables = environments.pop(options["image"])
        assert variables["HF_HUB_OFFLINE"] == "1"
        assert variables["TRANSFORMERS_OFFLINE"] == "1"
        assert options["enable_memory_snapshot"] is True
        assert options["experimental_options"]["enable_gpu_snapshot"] is True
        decorate = register(app, **options)

        def wrap(cls):
            scaling[cls.__name__] = (
                options["min_containers"],
                options["max_containers"],
                options["scaledown_window"],
            )
            return decorate(cls)

        return wrap

    monkeypatch.setattr(modal.Image, "env", record_env)
    monkeypatch.setattr(modal.App, "cls", check_registration)
    module = runpy.run_path(APP_FILE)
    assert module["app"].name == APP
    assert scaling == {"OCR": (0, 1, 180), "Speech": (0, 1, 60)}

    ocr_info = module["OCR"]._get_class_service_function().info()
    speech_info = module["Speech"]._get_class_service_function().info()
    for info in (ocr_info, speech_info):
        assert info.method_names == ["recognize"]
        assert info.gpus == [("L4", 1)]
        assert info.block_network is False
        assert info.max_retries == 0

    assert (ocr_info.timeout, ocr_info.startup_timeout) == (1500, 900)
    assert ocr_info.batching_info is not None
    assert (
        ocr_info.batching_info.max_batch_size,
        ocr_info.batching_info.wait_ms,
    ) == (4, 1500)
    assert (speech_info.timeout, speech_info.startup_timeout) == (1800, 600)
    assert speech_info.batching_info is None


@pytest.mark.parametrize("worker", [workers.OCR, workers.Speech])
def test_restores_get_distinct_worker_ids(worker, capsys):
    cls = worker._get_user_cls()
    assert _find_callables_for_obj(cls(), _PartialFunctionFlags.ENTER_PRE_SNAPSHOT)
    for _ in range(2):
        instance = cls()
        hooks = _find_callables_for_obj(
            instance, _PartialFunctionFlags.ENTER_POST_SNAPSHOT
        )
        for hook in hooks.values():
            hook()
        assert instance.worker
        if worker is workers.OCR:
            assert instance.batches == 0
    first, second = logged(capsys)
    assert first["worker"] != second["worker"]


def test_app_imports_without_gpu_libraries():
    probe = (
        "import runpy, sys\n"
        f"runpy.run_path({APP_FILE!r})\n"
        f"print(sorted(set(sys.modules) & {GPU_MODULES!r}))\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert run.stdout.strip() == "[]"


@pytest.mark.parametrize(
    ("mode", "color", "expected"),
    [("RGB", (12, 34, 56), (12, 34, 56)), ("L", 120, (120, 120, 120))],
)
def test_decode_png_returns_readable_rgb_pixels(mode, color, expected):
    buf = BytesIO()
    Image.new(mode, (8, 6), color).save(buf, "PNG")
    data = buf.getvalue()
    decoded = workers.decode_png(data)
    assert decoded.mode == "RGB"
    assert decoded.getpixel((7, 5)) == expected
    with pytest.raises(workers.Rejected, match="PNG"):
        workers.decode_png(data[: len(data) // 2])


def test_ocr_bounds_resizes_before_chandra_fits_the_page(monkeypatch):
    resize = Image.Image.resize

    def bounded_resize(image, size, *args, **kwargs):
        assert size[0] * size[1] <= 3072 * 2048, size
        return resize(image, size, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "resize", bounded_resize)
    fit = Mock(side_effect=lambda image: image)
    output = Mock(outputs=[Mock(text="ok", token_ids=[1], finish_reason="stop")])
    generate = Mock(side_effect=lambda requests, *a, **kw: [output] * len(requests))
    modules = {
        "torch": Mock(**{"cuda.get_device_name.return_value": "L4"}),
        "transformers": Mock(),
        "vllm": Mock(LLM=Mock(return_value=Mock(generate=generate))),
        "chandra.prompts": Mock(PROMPT_MAPPING={"ocr_layout": ""}),
        "chandra.settings": Mock(settings=Mock(MIN_IMAGE_DIM=1536)),
        "chandra.model.util": Mock(
            scale_to_fit=fit, detect_repeat_token=lambda text: False
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    worker = runpy.run_path(APP_FILE)["OCR"]()
    sizes = [(640, 480), (1024, 8), (8, 1024), (1024, 1)]
    replies = worker.recognize.local(
        [{"data": png(*size), "lang": "auto"} for size in sizes]
    )
    assert [r["html"] for r in replies[:3]] == ["ok"] * 3
    assert "aspect ratio" in replies[3]["error"]
    images = [r["multi_modal_data"]["image"] for r in generate.call_args.args[0]]
    assert images[0].size == (2048, 1536)
    for size, fitted in zip(sizes[1:3], images[1:], strict=True):
        assert fitted.width * fitted.height == pytest.approx(3072 * 2048, rel=0.01)
        ratio = size[0] / size[1]
        assert fitted.width / fitted.height == pytest.approx(ratio, rel=0.01)

    fit.side_effect = lambda image: Image.new("RGB", (33628, 168))
    [reply] = worker.recognize.local([{"data": png(1672, 9), "lang": "auto"}])
    assert reply["html"] == "ok"
    [request] = generate.call_args.args[0]
    image = request["multi_modal_data"]["image"]
    assert image.width / image.height == pytest.approx(1672 / 9, rel=0.01)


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
        context = {"worker": "w1", "batch": 3, "first_input": "in-first"}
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
    assert prov3.input_id == ""
    assert Layout.model_validate(replies[3]).html == "<p>50x60</p>"
    assert engine.calls == [(2, 0)]
    assert all(builtin_only(reply) for reply in replies)
    [event] = logged(capsys)
    assert event["event"] == "ocr_batch" and event["size"] == 4
    assert event["first_input"] == "in-first"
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
    assert [set(reply) for reply in replies] == [{"error"}] * 4
    assert engine.calls == []


def test_ocr_regenerates_only_repeating_pages(capsys):
    engine = Pages(loops={(50, 60): 1})
    first, second = png(30, 40), png(50, 60)
    replies = engine.read(
        [{"data": first, "lang": "auto"}, {"data": second, "lang": "auto"}]
    )
    assert [r["html"] for r in replies] == ["<p>30x40</p>", "<p>50x60</p>"]
    assert replies[1]["provenance"]["sha256"] == hashlib.sha256(second).hexdigest()
    assert all(r["warnings"] == [] for r in replies)
    assert engine.calls == [(2, 0), (1, 1)]
    [event] = logged(capsys)
    assert [unit["retries"] for unit in event["units"]] == [0, 1]


REPEATS = "output still repeats after retry"
LIMIT = "output stopped at the 12384-token limit"


@pytest.mark.parametrize(
    ("repeats", "finish", "error"),
    [
        (True, "stop", REPEATS),
        (False, "length", LIMIT),
        (False, "abort", "incomplete OCR output"),
        (False, None, "incomplete OCR output"),
        (True, "length", f"{REPEATS}; {LIMIT}"),
    ],
)
def test_incomplete_output_is_never_published(repeats, finish, error):
    engine = Pages(loops={(30, 40): 2} if repeats else {}, finish=finish)
    [reply] = engine.read([{"data": png(30, 40), "lang": "auto"}])
    assert reply == {"error": error}
    assert len(engine.calls) == (2 if repeats else 1)


@pytest.mark.parametrize(
    ("intro", "noise_edges"),
    [
        (1, ()),
        (25, ()),
        (25.5, (21,)),
        (59, ()),
        (59.5, ()),
        (90, ()),
        (294, ()),
        (598, ()),
        (None, ()),
        (None, (60,)),
        (89, (60,)),
        (95, (60,)),
        (None, (21, 56)),
        (95, (21, 56)),
        (225, (221,)),
        (225.5, (221,)),
        (598, (60, 260, 460)),
    ],
)
def test_language_uses_the_first_confirmed_speech(intro, noise_edges, monkeypatch):
    monkeypatch.setattr(workers, "SAMPLE_RATE", 16)
    second = 2 * workers.SAMPLE_RATE
    pcm = bytearray(600 * second)
    for edge in noise_edges:
        pcm[(edge - 2) * second : edge * second] = b"\x02" * (2 * second)
    speech = b"\x01\x01" * (2 * workers.SAMPLE_RATE)
    if intro is not None:
        start = int(intro * second)
        pcm[start : start + len(speech)] = speech
    windows = []

    class FrameScores:
        def __init__(self, frames):
            self.frames = bytearray(frames)

        def __setitem__(self, region, value):
            self.frames[region] = bytes([value]) * len(self.frames[region])

    def voice_activity(payload):
        assert payload["sample_rate"] == 16
        data = payload["waveform"].tobytes()
        windows.append(len(data) / second)
        scores = Mock(data=FrameScores(data.replace(b"\x02", b"\x00")))
        scores.sliding_window.closest_frame.side_effect = lambda t: int(t * second)
        if data.startswith(b"\x02"):
            scores.data.frames[:second] = b"\x01" * second
        if data.endswith(b"\x02"):
            scores.data.frames[-second:] = b"\x01" * second
        return scores

    def merge_chunks(scores, size, *, onset, offset):
        assert (size, onset, offset) == (30, 0.5, 0.363)
        data = scores.data.frames
        start = data.find(b"\x01")
        if start == -1 or len(data) - start < second:
            return []
        return [{"start": start / second, "end": (data.rindex(b"\x01") + 1) / second}]

    vad = Mock(side_effect=voice_activity)
    vad.preprocess_audio.side_effect = lambda audio: audio
    vad.merge_chunks.side_effect = merge_chunks
    asr = Mock(vad_model=vad, _vad_params={"vad_onset": 0.5, "vad_offset": 0.363})
    asr.detect_language.return_value = "es"
    asr.transcribe.return_value = {"segments": []}
    handlers = workers.speech_handlers(asr, Mock(), memoryview)
    monkeypatch.setattr(workers, "decode_audio", Mock(return_value=bytes(pcm)))
    unit = {"data": b"recording", "lang": "auto"}
    reply = workers.hear(unit, *handlers, {})
    assert max(windows) <= 240
    if intro is None:
        assert reply["language"] is None
        asr.detect_language.assert_not_called()
        asr.transcribe.assert_not_called()
    else:
        assert reply["language"] == "es"
        asr.detect_language.assert_called_once()
        assert asr.detect_language.call_args.args[0].tobytes() == speech
        asr.transcribe.assert_called_once_with(pcm, batch_size=16, language="es")
    if intro == 1:
        assert windows == [60]


def test_aligner_is_loaded_only_for_nonempty_segments_and_reused_per_language(
    monkeypatch,
):
    asr = Mock()
    whisperx = Mock()
    whisperx.load_align_model.side_effect = lambda lang, device, **kw: (
        kw["model_name"],
        {"language": lang, "dictionary": {"h": 1}},
    )
    align = Mock(return_value=([1, 2, 3, 4, 5, 6], 8))
    monkeypatch.setattr(workers, "align_waveform", align)
    splitter = Mock()
    splitter.span_tokenize.return_value = [(0, 5)]
    load_splitter = Mock(return_value=splitter)
    monkeypatch.setattr(workers, "sentence_splitter", load_splitter)

    def samples(pcm):
        return memoryview(pcm).cast("h")

    _, transcribe = workers.speech_handlers(asr, whisperx, samples)
    asr.transcribe.return_value = {"segments": []}
    assert transcribe(b"\0\0", "en") == []
    whisperx.load_align_model.assert_not_called()
    load_splitter.assert_not_called()

    segments = [{"text": " hello", "start": 0.5, "end": 1.5}]
    asr.transcribe.return_value = {"segments": segments}
    speech = b"X" * 32000
    pcm = bytes(16000) + speech + bytes(16000)
    for lang in ("es", "en", "es"):
        assert transcribe(pcm, lang) == [
            {
                "text": "hello",
                "start": 0.625,
                "end": 1.25,
                "words": [{"word": "hello", "start": 0.625, "end": 1.25}],
            }
        ]
        asr.transcribe.assert_called_with(samples(pcm), batch_size=16, language=lang)
        load_splitter.assert_called_with(lang)
        align.assert_called_with(
            samples(speech), "hello", workers.ALIGNERS[lang].bundle, {"h": 1}
        )
    align.return_value = ([], 1)
    assert transcribe(pcm, "es") == segments
    assert [call.args[0] for call in whisperx.load_align_model.call_args_list] == [
        "es",
        "en",
    ]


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
        "start": np.float64(0.5),
        "end": np.float64(1.8),
        "text": " Hola mundo.",
        "words": [
            {
                "word": "Hola",
                "start": np.float64(0.5),
                "end": np.float64(0.9),
                "score": 0.9,
            },
            {"word": "mundo.", "start": np.float64(1.0), "end": np.float64(1.8)},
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


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    pcm = bytes(range(256)) * 125
    return pcm, speech_flac(tmp_path_factory.mktemp("speech"), pcm)


def test_speech_detects_language_and_returns_aligned_relative_times(recording, capsys):
    listener = Listener("es", SPANISH)
    pcm, data = recording
    reply = listener.hear({"data": data, "lang": "auto"})
    assert builtin_only(reply)
    prov = Provenance.model_validate(reply.pop("provenance"))
    assert prov == Provenance(
        app=APP,
        settings=SPEECH_SETTINGS,
        revision=ASR,
        sha256=hashlib.sha256(data).hexdigest(),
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
    assert listener.detected == [pcm]
    assert listener.transcribed == [(pcm, "es")]
    [event] = logged(capsys)
    assert event["sha256"] == sha(data) and event["bytes"] == len(data)
    assert event["audio_seconds"] == 1.0
    assert (event["segments"], event["words"], event["language"]) == (2, 4, "es")
    assert "Hola" not in json.dumps(event)


def test_speech_with_explicit_language_skips_detection(recording):
    listener = Listener("fr", SPANISH[:1])
    reply = listener.hear({"data": recording[1], "lang": "en"})
    reply.pop("provenance")
    assert Speech.model_validate(reply).language == "en"
    assert listener.detected == []
    assert listener.transcribed == [(recording[0], "en")]


def test_speech_refuses_an_unsupported_requested_language(recording):
    listener = Listener()
    assert set(listener.hear({"data": recording[1], "lang": "de"})) == {"error"}
    assert listener.detected == listener.transcribed == []


def test_speech_refuses_an_unsupported_detected_language(recording):
    listener = Listener("fr", SPANISH)
    assert listener.hear({"data": recording[1], "lang": "auto"}) == {
        "error": "unsupported language: fr"
    }
    assert listener.transcribed == []


@pytest.mark.parametrize(("lang", "language"), [("auto", None), ("es", "es")])
def test_speech_without_speech_is_an_empty_result(tmp_path, lang, language):
    listener = Listener(None)
    silence = speech_flac(tmp_path, bytes(32000))
    reply = listener.hear({"data": silence, "lang": lang})
    prov = Provenance.model_validate(reply.pop("provenance"))
    assert prov.sha256 == hashlib.sha256(silence).hexdigest()
    assert Speech.model_validate(reply) == Speech(
        language=language, segments=[], warnings=["no speech detected"]
    )
    assert listener.detected == ([bytes(32000)] if lang == "auto" else [])
    assert listener.transcribed == ([] if lang == "auto" else [(bytes(32000), lang)])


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


def test_alignment_uses_original_word_offsets_when_lowercase_expands():
    dictionary = {"i": 1, "|": 2, "a": 3, "z": 4}
    # Columns are blank, i, |, a, z. The i at frame 2 competes with the space.
    # A must take the weaker a at frame 4. Only ! can use the later z peaks.
    scores = np.array(
        [
            (-5, -9, -9, -9, 0),
            (-3, -1, -9, -9, -9),
            (-1, 0, -9, -9, -9),
            (0, -9, 0, -9, -9),
            (0, -9, -9, -2, -9),
            (0, -9, -9, -9, -9),
            (-3, -9, -9, -9, -1),
            (-9, -9, -9, -9, 0),
        ],
        dtype=np.float32,
    )
    frames = workers.token_frame_boundaries(scores, "İ A!", dictionary)
    assert frames == [1, 3, 4, 6, 7]
    [sentence] = workers.timed_sentences("İ A!", [(0, 4)], [f / 8 for f in frames])
    assert sentence["words"] == [
        {"word": "İ", "start": 0.125, "end": 0.375},
        {"word": "A!", "start": 0.5, "end": 0.875},
    ]


def test_alignment_needs_one_frame_per_original_character():
    scores = np.array([(-7, 0, -7), (-7, -7, 0), (-7, 0, -7)], dtype=np.float32)
    dictionary = {"i": 1, "|": 2}
    assert workers.token_frame_boundaries(scores, "İ İ", dictionary) == [0, 1, 2, 3]
    assert workers.token_frame_boundaries(scores, "İ İ!", dictionary) == []


def test_alignment_counts_blank_cost_when_backtracking():
    # The two i scores tie, but only the first frame is free to skip.
    scores = np.array([(0, -2, 0), (-2, -2, -5), (-1, 0, 0)], dtype=np.float32)
    assert workers.token_frame_boundaries(scores, "İ!", {"i": 1, "|": 2}) == [1, 2, 3]


def test_backtrack_keeps_the_earlier_token_on_a_tie_and_excludes_trailing_blank():
    scores = [(0, -7, -7), (-1, -1, -7), (-1, -1, -7), (-7, -7, 0), (0, -7, -7)]
    impossible = -float("inf")
    trellis = [
        (0, impossible, impossible),
        (0, -7, impossible),
        (-1, -1, -14),
        (-2, -2, -8),
        (-9, -9, -2),
        (-9, -9, -2),
    ]
    assert workers.backtrack(trellis, scores, [1, 2]) == [1, 3, 4]


def test_alignment_keeps_punctuation_and_excludes_pauses_from_word_times():
    text = "¡Sí!  A-B  17."
    times = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 2.0, 2.1, 2.2, 2.3, 2.4, 2.7, 2.8, 2.9, 3.0]
    segments = workers.timed_sentences(text, [(0, 4), (6, 14)], times)
    assert workers.speech_reply("es", segments)["segments"] == [
        {
            "text": "¡Sí!",
            "start": 1.0,
            "end": 1.4,
            "words": [{"word": "¡Sí!", "start": 1.0, "end": 1.4}],
        },
        {
            "text": "A-B  17.",
            "start": 2.0,
            "end": 3.0,
            "words": [
                {"word": "A-B", "start": 2.0, "end": 2.3},
                {"word": "17.", "start": 2.7, "end": 3.0},
            ],
        },
    ]


def test_newline_after_sentence_counts_toward_the_last_word_like_whisperx():
    times = [0.0, 0.1, 0.2, 0.3, 0.8, 0.9, 1.0, 1.1, 1.2]
    first, second = workers.timed_sentences("Sí.\n¡No!", [(0, 3), (4, 8)], times)
    assert first["words"] == [{"word": "Sí.", "start": 0.0, "end": 0.8}]
    assert first["end"] == second["start"] == 0.8


def test_adjacent_punctuation_uses_inclusive_word_and_exclusive_text_bounds():
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    first, second = workers.timed_sentences("abc?!def", [(0, 4), (4, 8)], times)
    assert first["text"] == "abc?"
    assert first["words"] == [{"word": "abc?!", "start": 0.0, "end": 0.5}]
    assert second["text"] == "!def"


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
        protocol=1,
        digest="a" * 64,
        kind="speech",
        audio_format="flac",
        pages=(1,),
        lang="es",
        duration=5.0,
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
        {"data": b"", "lang": "auto"},
        {"data": b"\x00\x00\x00", "lang": "auto"},
        {"data": b"\x00\x00", "lang": "auto"},
        {"data": bytearray(2), "lang": "en"},
        {"data": b"\x00\x00"},
        None,
    ],
)
def test_speech_rejects_malformed_units(unit):
    listener = Listener("es", SPANISH)
    assert set(listener.hear(unit)) == {"error"}
    assert listener.detected == listener.transcribed == []


def test_speech_rejects_damaged_flac_before_inference(recording):
    _, data = recording
    flipped = data[:-3] + bytes([data[-3] ^ 1]) + data[-2:]
    wrong_rate = data[:18] + (8000 << 4).to_bytes(3) + data[21:]
    for bad in (b"fLaC", b"fLaC" + bytes(64), data[:-10], flipped, wrong_rate):
        listener = Listener()
        reply = listener.hear({"data": bad, "lang": "auto"})
        assert set(reply) == {"error"} and "FLAC" in reply["error"]
        assert listener.detected == listener.transcribed == []


def test_killed_decoder_is_a_worker_failure(tmp_path, monkeypatch, recording):
    decoder = tmp_path / "ffmpeg"
    decoder.write_text('#!/bin/sh\nkill -KILL "$$"\n')
    decoder.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="signal"):
        Listener().hear({"data": recording[1], "lang": "auto"})


def test_worker_rejects_frames_that_disagree_with_the_flac_header(tmp_path, recording):
    output = tmp_path / "wrong-rate.flac"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono:d=1",
            "-sample_fmt",
            "s16",
            str(output),
        ],
        check=True,
    )
    data = output.read_bytes()
    _, mono_16k = recording
    claimed_mono_16k = data[:18] + mono_16k[18:26] + data[26:]
    with pytest.raises(workers.Rejected, match="FLAC"):
        workers.decode_audio(claimed_mono_16k)


def test_worker_checks_declared_and_decoded_size(recording, monkeypatch):
    pcm, data = recording
    monkeypatch.setattr(workers, "MAX_PCM_BYTES", len(pcm))
    assert workers.decode_audio(data) == pcm
    monkeypatch.setattr(workers, "MAX_PCM_BYTES", len(pcm) - 2)
    with pytest.raises(workers.Rejected, match="exceeds"):
        workers.decode_audio(data)
    monkeypatch.setattr(workers, "MAX_PCM_BYTES", len(pcm) + 2)
    for count in (0, len(pcm) // 2 - 1, len(pcm) // 2 + 1):
        changed = data[:22] + count.to_bytes(4) + data[26:]
        with pytest.raises(workers.Rejected, match="FLAC"):
            workers.decode_audio(changed)

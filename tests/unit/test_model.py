import json

import pytest
from pydantic import ValidationError

from transcribe import model
from transcribe.model import (
    Failure,
    Interval,
    Layout,
    Request,
    Segment,
    Speech,
    Word,
    validate_result,
)

GOLDEN_PDF = "ce9bf0f532df72bd7843f198584bb2a85b6ed07f7f2ac24a09b82e43fd19ac5d"
GOLDEN_IMAGE = "781558159ab7c8b7452262489226f26a03ca8554d8cd2a78e574f2424699f46a"
GOLDEN_SPEECH_ES = "f8c21926350689ccfd384053fe1df578d8f5366a8be78b56ea25d891067872d0"


def test_frozen_golden_cache_keys():
    pdf = Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1,))
    image = Request(
        protocol=1, digest="b" * 64, kind="image", pages=(1,), scope=("alt",)
    )
    speech = Request(
        protocol=1,
        digest="c" * 64,
        kind="speech",
        audio_format="flac",
        pages=(1,),
        lang="es",
    )
    assert pdf.key(1) == GOLDEN_PDF
    assert image.key(1) == GOLDEN_IMAGE
    assert speech.key(1) == GOLDEN_SPEECH_ES


def test_cache_key_sensitivity_and_invariance(monkeypatch):
    base = Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1, 2))
    assert base.key(2) == base.model_copy(update={"pages": (2, 3)}).key(2)
    assert base.key(1) != base.key(2)
    assert base.key(1) != base.model_copy(update={"digest": "b" * 64}).key(1)
    assert base.key(1) != base.model_copy(update={"scope": ("school",)}).key(1)
    assert base.key(1) != Request(
        protocol=1, digest="a" * 64, kind="image", pages=(1,)
    ).key(1)

    sp = Request(
        protocol=1,
        digest="a" * 64,
        kind="speech",
        audio_format="flac",
        pages=(1,),
        lang="auto",
        offset=0.0,
        duration=10.0,
    )
    assert sp.key(1) == sp.model_copy(update={"offset": 42.5, "duration": 999.0}).key(1)
    assert sp.key(1) != sp.model_copy(update={"lang": "es"}).key(1)
    assert sp.key(1) != sp.model_copy(update={"lang": "en"}).key(1)
    assert sp.key(1) != base.key(1)

    for request, name in (
        (base, "OCR"),
        (base, "OCR_SETTINGS"),
        (sp, "ASR"),
        (sp, "SPEECH_SETTINGS"),
        (base, "APP"),
    ):
        original = request.key(1)
        with monkeypatch.context() as patch:
            patch.setattr(model, name, getattr(model, name) + "-next")
            assert request.key(1) != original, name


IMAGE = {"protocol": 1, "digest": "a" * 64, "kind": "image", "pages": [1]}
PDF = IMAGE | {"kind": "pdf"}
SPEECH = IMAGE | {"kind": "speech", "audio_format": "flac"}


@pytest.mark.parametrize(
    "valid, change",
    [
        (IMAGE, {"kind": "speech"}),
        (SPEECH, {"audio_format": "pcm"}),
        (PDF, {"audio_format": "flac"}),
        (IMAGE, {"protocol": True}),
        (IMAGE, {"protocol": 1.0}),
        (IMAGE, {"protocol": 2}),
        (IMAGE, {"digest": "short"}),
        (PDF, {"pages": []}),
        (PDF, {"pages": [2, 1]}),
        (PDF, {"pages": [1, 1]}),
        (IMAGE, {"pages": [2]}),
        (PDF, {"lang": "es"}),
        (PDF, {"offset": 1.0}),
        (IMAGE, {"duration": 2.0}),
        (IMAGE, {"extra": "nope"}),
    ],
)
def test_request_rejects_invalid_payloads(
    valid: dict[str, object], change: dict[str, object]
):
    Request.model_validate_json(json.dumps(valid))
    with pytest.raises(ValidationError):
        Request.model_validate_json(json.dumps(valid | change))


def test_interval_and_speech_validation():
    with pytest.raises(ValidationError):
        Interval(start=2.0, end=1.0)
    with pytest.raises(ValidationError):
        Interval(start=-0.001, end=1.0)
    with pytest.raises(ValidationError):
        Interval(start=float("nan"), end=1.0)
    with pytest.raises(ValidationError):
        Speech(
            language=None,
            segments=[Segment(start=0.0, end=1.0, text="hi", words=[])],
        )


@pytest.fixture
def sp_req() -> Request:
    return Request(
        protocol=1,
        digest="a" * 64,
        kind="speech",
        audio_format="flac",
        pages=(1,),
        lang="es",
        duration=9.0,
    )


def test_validate_result_checks_kind_language_and_order(sp_req: Request):
    pdf_req = Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1,))
    layout = Layout(html="<p>ok</p>", width=10, height=10)
    good_speech = Speech(
        language="es",
        segments=[
            Segment(
                start=0.5,
                end=2.0,
                text="hola mundo",
                words=[
                    Word(word="hola", start=0.5, end=1.0),
                    Word(word="mundo", start=1.1, end=2.0),
                ],
            )
        ],
    )
    assert validate_result(pdf_req, layout) == layout
    assert validate_result(sp_req, good_speech) == good_speech

    with pytest.raises(Failure, match="unexpected speech"):
        validate_result(pdf_req, good_speech)
    with pytest.raises(Failure, match="expected speech"):
        validate_result(sp_req, layout)
    with pytest.raises(Failure, match="unexpected speech"):
        validate_result(sp_req, good_speech.model_copy(update={"language": "en"}))

    bad_seg_order = Speech(
        language="es",
        segments=[
            Segment(start=2.0, end=3.0, text="b", words=[]),
            Segment(start=1.0, end=2.0, text="a", words=[]),
        ],
    )
    with pytest.raises(Failure, match="segments are out of order"):
        validate_result(sp_req, bad_seg_order)

    bad_word_order = Speech(
        language="es",
        segments=[
            Segment(
                start=0.0,
                end=5.0,
                text="a b",
                words=[
                    Word(word="a", start=3.0, end=4.0),
                    Word(word="b", start=1.0, end=2.0),
                ],
            )
        ],
    )
    with pytest.raises(Failure, match="words are out of order"):
        validate_result(sp_req, bad_word_order)


@pytest.mark.parametrize(
    "segment_end, word_end", [(81.0, 2.0), (2.0, 81.0)], ids=["segment", "word"]
)
def test_validate_result_rejects_timestamps_past_duration(
    sp_req: Request, segment_end: float, word_end: float
):
    word = Word(word="late", start=1.0, end=word_end)
    segment = Segment(start=0.0, end=segment_end, text="late", words=[word])
    speech = Speech(language="es", segments=[segment])
    with pytest.raises(Failure, match="exceed recording duration"):
        validate_result(sp_req, speech)

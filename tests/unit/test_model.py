import json
from typing import Any

import pytest
from pydantic import ValidationError

from transcribe import cache, model, wire
from transcribe.model import (
    Failure,
    Interval,
    Layout,
    Provenance,
    Request,
    Segment,
    Speech,
    Word,
    validate_result,
)

GOLDEN_PDF = "ce9bf0f532df72bd7843f198584bb2a85b6ed07f7f2ac24a09b82e43fd19ac5d"
GOLDEN_IMAGE = "781558159ab7c8b7452262489226f26a03ca8554d8cd2a78e574f2424699f46a"
GOLDEN_SPEECH_ES = "02339b5bbd32e02cd9c87eeb165f2c7d446d24976c4810891c8c9b5f7f5e595a"


def test_frozen_golden_cache_keys():
    pdf = Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1,))
    image = Request(
        protocol=1, digest="b" * 64, kind="image", pages=(1,), scope=("alt",)
    )
    speech = Request(protocol=1, digest="c" * 64, kind="speech", pages=(1,), lang="es")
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
        pages=(1,),
        lang="auto",
        offset=0.0,
        duration=10.0,
    )
    assert sp.key(1) == sp.model_copy(update={"offset": 42.5, "duration": 999.0}).key(1)
    assert sp.key(1) != sp.model_copy(update={"lang": "es"}).key(1)
    assert sp.key(1) != sp.model_copy(update={"lang": "en"}).key(1)
    assert sp.key(1) != base.key(1)

    orig_pdf = base.key(1)
    orig_sp = sp.key(1)
    with monkeypatch.context() as m:
        m.setattr(model, "OCR", model.OCR + "-next")
        assert base.key(1) != orig_pdf
    with monkeypatch.context() as m:
        m.setattr(model, "OCR_SETTINGS", model.OCR_SETTINGS + "/next")
        assert base.key(1) != orig_pdf
    with monkeypatch.context() as m:
        m.setattr(model, "ASR", model.ASR + "-next")
        assert sp.key(1) != orig_sp
    with monkeypatch.context() as m:
        m.setattr(model, "SPEECH_SETTINGS", model.SPEECH_SETTINGS + "/next")
        assert sp.key(1) != orig_sp
    with monkeypatch.context() as m:
        m.setattr(model, "APP", "transcribe-v2")
        assert base.key(1) != orig_pdf


@pytest.mark.parametrize(
    "payload",
    [
        {"protocol": True, "digest": "a" * 64, "kind": "image", "pages": [1]},
        {"protocol": 1.0, "digest": "a" * 64, "kind": "image", "pages": [1]},
        {"protocol": 2, "digest": "a" * 64, "kind": "image", "pages": [1]},
        {"protocol": 1, "digest": "short", "kind": "image", "pages": [1]},
        {"protocol": 1, "digest": "a" * 64, "kind": "pdf", "pages": []},
        {"protocol": 1, "digest": "a" * 64, "kind": "pdf", "pages": [2, 1]},
        {"protocol": 1, "digest": "a" * 64, "kind": "pdf", "pages": [1, 1]},
        {"protocol": 1, "digest": "a" * 64, "kind": "image", "pages": [2]},
        {"protocol": 1, "digest": "a" * 64, "kind": "pdf", "pages": [1], "lang": "es"},
        {
            "protocol": 1,
            "digest": "a" * 64,
            "kind": "pdf",
            "pages": [1],
            "offset": 1.0,
        },
        {
            "protocol": 1,
            "digest": "a" * 64,
            "kind": "image",
            "pages": [1],
            "duration": 2.0,
        },
        {
            "protocol": 1,
            "digest": "a" * 64,
            "kind": "image",
            "pages": [1],
            "extra": "nope",
        },
    ],
)
def test_request_rejects_invalid_payloads(payload: dict[str, Any]):
    with pytest.raises(ValidationError):
        Request.model_validate_json(json.dumps(payload))


def test_interval_speech_and_provenance_validation():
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
    prov = Provenance(
        app=model.APP,
        settings=model.OCR_SETTINGS,
        revision=model.OCR,
        sha256="f" * 64,
    )
    assert prov.input_id == ""


def test_validate_result_checks_kind_language_order_and_duration():
    pdf_req = Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1,))
    sp_req = Request(
        protocol=1,
        digest="a" * 64,
        kind="speech",
        pages=(1,),
        lang="es",
        duration=9.0,
    )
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

    past_duration = Speech(
        language="es",
        segments=[
            Segment(
                start=0.0,
                end=81.0,
                text="late",
                words=[Word(word="late", start=80.0, end=81.0)],
            )
        ],
    )
    with pytest.raises(Failure, match="exceed recording duration"):
        validate_result(sp_req, past_duration)


@pytest.mark.parametrize(
    "bad_speech",
    [
        {"language": "fr", "segments": []},
        {"language": True, "segments": []},
        {
            "language": None,
            "segments": [{"start": 0.0, "end": 1.0, "text": "a", "words": []}],
        },
        {"language": "en", "segments": [], "warnings": None},
        {"language": "en", "segments": [], "warnings": [1]},
        {"language": "en", "segments": [], "warnings": [True]},
        {"language": "en", "segments": [], "extra": 1},
        {"language": "en", "segments": [], "warnings": [], "extra": 1},
        {"segments": []},
        {"language": "en"},
        {"language": "en", "segments": "not-a-list"},
        {"language": "en", "segments": ["not-a-dict"]},
        {"language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": "a"}]},
        {
            "language": "en",
            "segments": [
                {"start": 0.0, "end": 1.0, "text": "a", "words": [], "extra": 1}
            ],
        },
        {
            "language": "en",
            "segments": [{"start": True, "end": 1.0, "text": "a", "words": []}],
        },
        {
            "language": "en",
            "segments": [{"start": 0.0, "end": False, "text": "a", "words": []}],
        },
        {
            "language": "en",
            "segments": [{"start": "0.0", "end": 1.0, "text": "a", "words": []}],
        },
        {
            "language": "en",
            "segments": [{"start": -0.1, "end": 1.0, "text": "a", "words": []}],
        },
        {
            "language": "en",
            "segments": [{"start": 2.0, "end": 1.0, "text": "a", "words": []}],
        },
        {
            "language": "en",
            "segments": [{"start": 0.0, "end": 10**400, "text": "a", "words": []}],
        },
        {
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": 123, "words": []}],
        },
        {
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "a", "words": {}}],
        },
        {
            "language": "en",
            "segments": [
                {"start": 0.0, "end": 1.0, "text": "a", "words": ["not-a-dict"]}
            ],
        },
        {
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "a",
                    "words": [{"start": 0.0, "end": 1.0}],
                }
            ],
        },
        {
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "a",
                    "words": [{"start": 0.0, "end": 1.0, "word": "a", "extra": 1}],
                }
            ],
        },
        {
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "a",
                    "words": [{"start": False, "end": 1.0, "word": "a"}],
                }
            ],
        },
        {
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "a",
                    "words": [{"start": 0.0, "end": True, "word": "a"}],
                }
            ],
        },
        {
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "a",
                    "words": [{"start": -0.01, "end": 1.0, "word": "a"}],
                }
            ],
        },
        {
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "a",
                    "words": [{"start": 1.5, "end": 1.0, "word": "a"}],
                }
            ],
        },
        {
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "a",
                    "words": [{"start": 0.0, "end": 10**400, "word": "a"}],
                }
            ],
        },
        {
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "a",
                    "words": [{"start": 0.0, "end": 1.0, "word": 123}],
                }
            ],
        },
        {"html": "<p>x</p>", "width": 10, "height": 10, "segments": []},
    ],
)
def test_speech_strict_validation_rejects_malformed_payloads(
    bad_speech: dict[str, Any],
):
    raw_speech = json.dumps(bad_speech).encode()
    raw_done = json.dumps({"page": 1, "result": bad_speech}).encode()
    raw_complete = json.dumps({"key": "a" * 64, "result": bad_speech}).encode()

    with pytest.raises(ValidationError):
        Speech.model_validate_json(raw_speech)
    with pytest.raises(ValidationError):
        Speech.model_validate(bad_speech)
    with pytest.raises(ValidationError):
        wire.message.validate_json(raw_done)
    with pytest.raises(ValidationError):
        cache.state.validate_json(raw_complete)


@pytest.mark.parametrize(
    "raw_speech_json",
    [
        b'{"language":"en","segments":[{"start":NaN,"end":1.0,"text":"a","words":[]}]}',
        b'{"language":"en","segments":[{"start":0.0,"end":Infinity,"text":"a","words":[]}]}',
        b'{"language":"en","segments":[{"start":-Infinity,"end":1.0,"text":"a","words":[]}]}',
        b'{"language":"en","segments":[{"start":0.0,"end":1.0,"text":"a","words":[{"start":NaN,"end":1.0,"word":"a"}]}]}',
        b'{"language":"en","segments":[{"start":0.0,"end":1.0,"text":"a","words":[{"start":0.0,"end":Infinity,"word":"a"}]}]}',
        b"[]",
        b"{",
    ],
)
def test_speech_rejects_nan_inf_and_bad_json_across_entry_points(
    raw_speech_json: bytes,
):
    with pytest.raises(ValidationError):
        Speech.model_validate_json(raw_speech_json)
    with pytest.raises(ValidationError):
        wire.message.validate_json(b'{"page":1,"result":' + raw_speech_json + b"}")
    with pytest.raises(ValidationError):
        cache.state.validate_json(
            b'{"key":"' + b"a" * 64 + b'","result":' + raw_speech_json + b"}"
        )


@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_speech_model_validate_rejects_python_nonfinite_floats(bad_float: float):
    seg_payload = {
        "language": "en",
        "segments": [{"start": 0.0, "end": bad_float, "text": "a", "words": []}],
    }
    word_payload = {
        "language": "en",
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "text": "a",
                "words": [{"start": 0.0, "end": bad_float, "word": "a"}],
            }
        ],
    }
    with pytest.raises(ValidationError):
        Speech.model_validate(seg_payload)
    with pytest.raises(ValidationError):
        Speech.model_validate(word_payload)


def test_union_discriminators_dispatch_and_reject_invalid_frames_and_entries():
    assert wire.message.validate_json(b'{"page":1}') == wire.Need(page=1)
    assert wire.message.validate_json(b'{"page":2,"kind":"need"}') == wire.Need(page=2)
    assert wire.message.validate_json(b'{"message":"busy","code":75}') == wire.Error(
        message="busy", code=75
    )
    done_layout = wire.message.validate_json(
        b'{"page":1,"result":{"html":"<p>ok</p>","width":10,"height":20}}'
    )
    assert isinstance(done_layout, wire.Done) and isinstance(done_layout.result, Layout)

    for bad_msg in [
        b"{}",
        b"[]",
        b'{"page":true,"result":{"language":"en","segments":[]}}',
        b'{"page":1.0,"result":{"language":"en","segments":[]}}',
        b'{"page":0,"result":{"language":"en","segments":[]}}',
        b'{"page":1,"result":{"language":"en","segments":[]},"extra":1}',
        b'{"page":1,"kind":"need","result":{"language":"en","segments":[]}}',
        b'{"message":"bad","code":true}',
        b'{"message":"bad","code":75.0}',
        b'{"message":"bad","code":99}',
        b'{"page":1,"message":"bad","code":1}',
    ]:
        with pytest.raises(ValidationError):
            wire.message.validate_json(bad_msg)

    key = "a" * 64
    assert isinstance(
        cache.state.validate_json(
            json.dumps({"key": key, "workspace": "owner"}).encode()
        ),
        cache.Pending,
    )
    assert isinstance(
        cache.state.validate_json(
            json.dumps(
                {"key": key, "attempt": "att1", "message": "err", "code": 77}
            ).encode()
        ),
        cache.Failed,
    )
    complete_layout = cache.state.validate_json(
        json.dumps(
            {"key": key, "result": {"html": "<p>ok</p>", "width": 10, "height": 20}}
        ).encode()
    )
    assert isinstance(complete_layout, cache.Complete) and isinstance(
        complete_layout.result, Layout
    )

    for bad_entry in [
        b"{}",
        json.dumps({"key": key}).encode(),
        json.dumps(
            {"key": "A" * 64, "result": {"language": "en", "segments": []}}
        ).encode(),
        json.dumps(
            {"key": key + "\n", "result": {"language": "en", "segments": []}}
        ).encode(),
        json.dumps(
            {
                "key": key,
                "workspace": "owner",
                "result": {"language": "en", "segments": []},
            }
        ).encode(),
        json.dumps(
            {"key": key, "attempt": "att1", "message": "err", "code": True}
        ).encode(),
        json.dumps(
            {"key": key, "attempt": "att1", "message": "err", "code": 1.0}
        ).encode(),
    ]:
        with pytest.raises(ValidationError):
            cache.state.validate_json(bad_entry)


def test_speech_fast_path_preserves_model_semantics_and_standalone_intervals():
    with pytest.raises(ValidationError):
        Interval(start=2.0, end=1.0)
    with pytest.raises(ValidationError):
        Word(word="bad", start=2.0, end=1.0)
    with pytest.raises(ValidationError):
        Segment(start=2.0, end=1.0, text="bad", words=[])

    raw_dict: dict[str, Any] = {
        "language": "es",
        "segments": [
            {
                "start": 0,
                "end": 2,
                "text": "hola mundo",
                "words": [
                    {"start": 0, "end": 1, "word": "hola"},
                    {"start": 1.1, "end": 2, "word": "mundo"},
                ],
            }
        ],
        "warnings": ["low volume"],
    }
    direct = Speech(
        language="es",
        segments=[
            Segment(
                start=0.0,
                end=2.0,
                text="hola mundo",
                words=[
                    Word(word="hola", start=0.0, end=1.0),
                    Word(word="mundo", start=1.1, end=2.0),
                ],
            )
        ],
        warnings=["low volume"],
    )
    from_json = Speech.model_validate_json(json.dumps(raw_dict).encode())
    from_dict = Speech.model_validate(raw_dict)

    # Mutating caller dict must not mutate validated Speech
    raw_dict["segments"][0]["text"] = "MUTATED"
    raw_dict["warnings"].append("MUTATED")

    assert from_json == direct
    assert from_dict == direct
    assert from_json == from_dict
    assert from_json.model_dump() == direct.model_dump()
    assert from_json.model_dump(mode="json") == direct.model_dump(mode="json")
    assert from_json.model_dump_json() == direct.model_dump_json()

    # Mutating dumped dict must not mutate validated Speech
    dumped = from_json.model_dump(mode="json")
    dumped["segments"][0]["text"] = "MUTATED"
    assert from_json == direct

    # Round-trip through Complete and Done preserves exact JSON schema
    key = "b" * 64
    comp = cache.Complete(key=key, result=from_json)
    assert cache.state.validate_json(comp.model_dump_json().encode()) == comp
    done = wire.Done(page=1, result=from_json)
    assert wire.message.validate_json(done.model_dump_json().encode()) == done

    # model_copy works both before and after materialization
    copied_lang = from_json.model_copy(update={"language": "en"})
    assert copied_lang.language == "en"
    assert json.loads(copied_lang.model_dump_json())["language"] == "en"
    assert from_json.language == "es"
    copied_segs = from_json.model_copy(update={"segments": []})
    assert copied_segs.segments == []
    assert json.loads(copied_segs.model_dump_json())["segments"] == []

    # Accessing .segments materializes genuine Segment and Word instances with float timestamps
    assert isinstance(from_json.segments[0], Segment)
    assert isinstance(from_json.segments[0].words[0], Word)
    assert type(from_json.segments[0].start) is float
    assert type(from_json.segments[0].words[0].start) is float
    assert "hola mundo" in repr(from_json)
    missing_attr = "nonexistent_field"
    with pytest.raises(AttributeError):
        getattr(from_json, missing_attr)

    # validate_result catches order and duration errors on JSON-parsed (lazy) Speech too
    sp_req = Request(
        protocol=1, digest="a" * 64, kind="speech", pages=(1,), lang="es", duration=9.0
    )
    bad_seg_lazy = Speech.model_validate_json(
        json.dumps(
            {
                "language": "es",
                "segments": [
                    {"start": 2.0, "end": 3.0, "text": "b", "words": []},
                    {"start": 1.0, "end": 2.0, "text": "a", "words": []},
                ],
            }
        )
    )
    with pytest.raises(Failure, match="segments are out of order"):
        validate_result(sp_req, bad_seg_lazy)

    bad_word_lazy = Speech.model_validate_json(
        json.dumps(
            {
                "language": "es",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 5.0,
                        "text": "a b",
                        "words": [
                            {"start": 3.0, "end": 4.0, "word": "a"},
                            {"start": 1.0, "end": 2.0, "word": "b"},
                        ],
                    }
                ],
            }
        )
    )
    with pytest.raises(Failure, match="words are out of order"):
        validate_result(sp_req, bad_word_lazy)

    past_dur_lazy = Speech.model_validate_json(
        json.dumps(
            {
                "language": "es",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 81.0,
                        "text": "late",
                        "words": [{"start": 80.0, "end": 81.0, "word": "late"}],
                    }
                ],
            }
        )
    )
    with pytest.raises(Failure, match="exceed recording duration"):
        validate_result(sp_req, past_dur_lazy)

    # Mixed dict + Segment model input falls back to standard Pydantic cleanly
    mixed = Speech.model_validate(
        {
            "language": "es",
            "segments": [
                {"start": 0.0, "end": 1.0, "text": "a", "words": []},
                Segment(start=1.0, end=2.0, text="b", words=[]),
            ],
        }
    )
    assert len(mixed.segments) == 2 and mixed.segments[1].text == "b"


def test_unmaterialized_speech_iter_dict_and_model_dump_filtering():
    raw_without_warnings = json.dumps(
        {
            "language": "es",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "hola",
                    "words": [{"start": 0.0, "end": 1.0, "word": "hola"}],
                }
            ],
        }
    ).encode()

    # dict(speech) / iter(speech) must include segments in field order before .segments access
    unmat_iter = Speech.model_validate_json(raw_without_warnings)
    as_items = list(unmat_iter)
    assert [k for k, _ in as_items] == ["language", "segments", "warnings"]
    as_dict = dict(as_items)
    assert as_dict["language"] == "es"
    assert len(as_dict["segments"]) == 1
    assert isinstance(as_dict["segments"][0], Segment)
    assert as_dict["segments"][0].text == "hola"

    # model_dump / model_dump_json filtering options on unmaterialized Speech
    expected_seg = [
        {
            "start": 0.0,
            "end": 1.0,
            "text": "hola",
            "words": [{"start": 0.0, "end": 1.0, "word": "hola"}],
        }
    ]
    unmat_excl = Speech.model_validate_json(raw_without_warnings)
    assert unmat_excl.model_dump(exclude={"warnings"}) == {
        "language": "es",
        "segments": expected_seg,
    }
    unmat_incl = Speech.model_validate_json(raw_without_warnings)
    assert unmat_incl.model_dump(include={"language"}) == {"language": "es"}
    unmat_unset = Speech.model_validate_json(raw_without_warnings)
    assert unmat_unset.model_dump(exclude_unset=True) == {
        "language": "es",
        "segments": expected_seg,
    }
    unmat_defaults = Speech.model_validate_json(raw_without_warnings)
    assert unmat_defaults.model_dump(exclude_defaults=True) == {
        "language": "es",
        "segments": expected_seg,
    }
    unmat_json_excl = Speech.model_validate_json(raw_without_warnings)
    assert json.loads(unmat_json_excl.model_dump_json(exclude={"warnings"})) == {
        "language": "es",
        "segments": expected_seg,
    }

    silent_none = Speech.model_validate_json(b'{"language":null,"segments":[]}')
    assert silent_none.model_dump(exclude_none=True) == {"segments": [], "warnings": []}

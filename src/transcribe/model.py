import hashlib
import json
import sys
from collections.abc import Generator, Mapping
from typing import Annotated, Any, Literal, Self

import pydantic_core
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    PrivateAttr,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    Tag,
    ValidationError,
    model_serializer,
    model_validator,
)

APP = "transcribe-v1"
OCR = "datalab-to/chandra-ocr-2@af93b47dba1b47b6640c86ccf487ed2260ab9a09"
ASR = "Systran/faster-whisper-large-v3@edaa852ec7e145841d8ffdb056a99866b5f0a478"
SPEECH_SETTINGS = (
    "pcm16/16k/mono/whisperx3.8.6/large-v3/fp16/16/align-en-7a889657-es-272a92b1"
)
OCR_SETTINGS = "pdfium-300dpi/rgb/chandra0.2.0/layout/vllm0.25.1/bf16/12384"
Kind = Literal["pdf", "image", "speech"]
Language = Literal["auto", "es", "en"]
Token = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")]
Distro = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_MAX_FLOAT = sys.float_info.max
_WORD_FIELDS = frozenset(("start", "end", "word"))
_SEGMENT_FIELDS = frozenset(("start", "end", "text", "words"))
type _FieldItems = Generator[tuple[str, Any], None, None]


class _FallbackToPydantic(Exception):
    pass


def validation_error(
    title: str, message: str, *, input_type: Literal["python", "json"] = "json"
) -> ValidationError:
    return ValidationError.from_exception_data(
        title,
        [
            pydantic_core.InitErrorDetails(
                type="value_error",
                loc=(),
                input=None,
                ctx={"error": ValueError(message)},
            )
        ],
        input_type=input_type,
        hide_input=True,
    )


def exact_int(value: object) -> object:
    if type(value) is not int:
        raise ValueError("expected an exact integer")
    return value


ExactProtocol = Annotated[Literal[1], BeforeValidator(exact_int)]
ExitCode = Annotated[Literal[1, 2, 75, 77], BeforeValidator(exact_int)]


class Failure(Exception):
    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


class Record(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )


class Request(Record):
    protocol: ExactProtocol
    digest: Digest
    kind: Kind
    pages: tuple[Annotated[int, Field(gt=0)], ...] = Field(
        min_length=1, max_length=100000
    )
    lang: Language = "auto"
    scope: tuple[Token, ...] | None = None
    offset: float = 0
    duration: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check(self) -> Self:
        if tuple(sorted(set(self.pages))) != self.pages or (
            self.kind != "pdf" and self.pages != (1,)
        ):
            raise ValueError("invalid page selection")
        if self.kind != "speech" and (
            self.lang != "auto" or self.offset or self.duration
        ):
            raise ValueError("incompatible media options")
        return self

    @property
    def revision(self) -> str:
        return ASR if self.kind == "speech" else OCR

    @property
    def settings(self) -> str:
        return SPEECH_SETTINGS if self.kind == "speech" else OCR_SETTINGS

    def key(self, page: int) -> str:
        signature = [
            APP,
            self.kind,
            self.digest,
            page,
            self.lang,
            self.revision,
            self.settings,
            self.scope,
        ]
        return hashlib.sha256(json.dumps(signature).encode()).hexdigest()


class Provenance(Record):
    app: Token
    settings: str
    revision: str
    sha256: Digest
    input_id: str = ""


class Layout(Record):
    html: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    warnings: list[str] = Field(default_factory=list)


class Interval(Record):
    start: float = Field(ge=0)
    end: float = Field(ge=0)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.start > self.end:
            raise ValueError("invalid time interval")
        return self


class Word(Interval):
    word: str


class Segment(Interval):
    text: str
    words: list[Word]


def _validate_speech_dict(
    data: dict[Any, Any], *, copy: bool, allow_models: bool = False
) -> tuple[Literal["en", "es"] | None, list[dict[str, Any]], list[str]]:
    _type = type
    _dict = dict
    _float = float
    _int = int
    _str = str
    _list = list
    _len = len
    max_f = _MAX_FLOAT

    n = _len(data)
    if n == 2:
        warnings: list[str] = []
    elif n == 3 and "warnings" in data:
        raw_warnings = data["warnings"]
        if _type(raw_warnings) is not _list:
            raise ValueError("warnings must be a list of strings")
        for item in raw_warnings:
            if _type(item) is not _str:
                raise ValueError("warnings must contain strings")
        warnings = _list(raw_warnings) if copy else raw_warnings
    else:
        raise ValueError("unexpected or missing speech fields")

    try:
        raw_lang = data["language"]
        raw_segments = data["segments"]
    except KeyError:
        raise ValueError("missing required speech field") from None

    lang: Literal["en", "es"] | None
    if raw_lang is None:
        lang = None
    elif _type(raw_lang) is _str and raw_lang == "en":
        lang = "en"
    elif _type(raw_lang) is _str and raw_lang == "es":
        lang = "es"
    else:
        raise ValueError("invalid speech language")

    if _type(raw_segments) is not _list:
        raise ValueError("segments must be a list")
    if raw_segments and lang is None:
        raise ValueError("recognized speech requires a language")

    segs_out: list[dict[str, Any]] = [] if copy else raw_segments
    for sd in raw_segments:
        if _type(sd) is not _dict:
            if allow_models and isinstance(sd, Segment):
                raise _FallbackToPydantic
            raise ValueError("invalid segment object")
        if _len(sd) != 4:
            raise ValueError("invalid segment object")
        try:
            ss = sd["start"]
            se = sd["end"]
            st = sd["text"]
            sw = sd["words"]
        except KeyError:
            raise ValueError("missing segment field") from None
        ts = _type(ss)
        te = _type(se)
        if (
            (ts is not _float and ts is not _int)
            or (te is not _float and te is not _int)
            or not (0 <= ss <= se <= max_f)
            or _type(st) is not _str
            or _type(sw) is not _list
        ):
            raise ValueError("invalid segment field")
        if ts is _int:
            ss = _float(ss)
            if not copy:
                sd["start"] = ss
        if te is _int:
            se = _float(se)
            if not copy:
                sd["end"] = se

        words_out: list[dict[str, Any]] = [] if copy else sw
        for wd in sw:
            if _type(wd) is not _dict:
                if allow_models and isinstance(wd, Word):
                    raise _FallbackToPydantic
                raise ValueError("invalid word object")
            if _len(wd) != 3:
                raise ValueError("invalid word object")
            try:
                ws = wd["start"]
                we = wd["end"]
                wt = wd["word"]
            except KeyError:
                raise ValueError("missing word field") from None
            tws = _type(ws)
            twe = _type(we)
            if (
                (tws is not _float and tws is not _int)
                or (twe is not _float and twe is not _int)
                or not (0 <= ws <= we <= max_f)
                or _type(wt) is not _str
            ):
                raise ValueError("invalid word field")
            if tws is _int:
                ws = _float(ws)
                if not copy:
                    wd["start"] = ws
            if twe is _int:
                we = _float(we)
                if not copy:
                    wd["end"] = we
            if copy:
                words_out.append({"start": ws, "end": we, "word": wt})
        if copy:
            segs_out.append({"start": ss, "end": se, "text": st, "words": words_out})
    return lang, segs_out, warnings


def _raw_segments_equal(raw: list[dict[str, Any]], segments: list[Segment]) -> bool:
    if len(raw) != len(segments):
        return False
    for sd, seg in zip(raw, segments):
        if (
            sd["start"] != seg.start
            or sd["end"] != seg.end
            or sd["text"] != seg.text
            or len(sd["words"]) != len(seg.words)
        ):
            return False
        for wd, word in zip(sd["words"], seg.words):
            if (
                wd["start"] != word.start
                or wd["end"] != word.end
                or wd["word"] != word.word
            ):
                return False
    return True


class Speech(Record):
    language: Literal["en", "es"] | None
    segments: list[Segment]
    warnings: list[str] = Field(default_factory=list)
    _raw_segments: list[dict[str, Any]] | None = PrivateAttr(default=None)

    @classmethod
    def _from_validated_dict(
        cls, data: dict[Any, Any], *, copy: bool, allow_models: bool = False
    ) -> Self:
        lang, segs, warnings = _validate_speech_dict(
            data, copy=copy, allow_models=allow_models
        )
        fields_set = {"language", "segments"}
        if "warnings" in data:
            fields_set.add("warnings")
        obj = cls.model_construct(
            _fields_set=fields_set,
            language=lang,
            warnings=warnings,
        )
        obj._raw_segments = segs
        return obj

    @classmethod
    def model_validate(
        cls,
        obj: Any,
        **kwargs: Any,
    ) -> Self:
        if not kwargs:
            if isinstance(obj, cls):
                return obj
            if type(obj) is dict:
                try:
                    return cls._from_validated_dict(obj, copy=True, allow_models=True)
                except _FallbackToPydantic:
                    pass
                except ValueError as exc:
                    raise validation_error(
                        cls.__name__, str(exc), input_type="python"
                    ) from exc
        return super().model_validate(obj, **kwargs)

    @classmethod
    def model_validate_json(
        cls,
        json_data: str | bytes | bytearray,
        **kwargs: Any,
    ) -> Self:
        if not kwargs:
            try:
                obj = pydantic_core.from_json(json_data, allow_inf_nan=False)
            except ValueError:
                return super().model_validate_json(json_data)
            if type(obj) is dict:
                try:
                    return cls._from_validated_dict(obj, copy=False)
                except ValueError as exc:
                    raise validation_error(cls.__name__, str(exc)) from exc
        return super().model_validate_json(json_data, **kwargs)

    @model_validator(mode="after")
    def language_required(self) -> Self:
        has_segments = (
            bool(self._raw_segments)
            if self._raw_segments is not None
            else bool(self.segments)
        )
        if has_segments and self.language is None:
            raise ValueError("recognized speech requires a language")
        return self

    def __getattr__(self, name: str) -> Any:
        priv: dict[str, Any] | None = object.__getattribute__(
            self, "__pydantic_private__"
        )
        if name == "segments":
            raw: list[dict[str, Any]] | None = (
                priv.get("_raw_segments") if priv is not None else None
            )
            if raw is not None:
                word_construct = Word.model_construct
                seg_construct = Segment.model_construct
                w_fields = _WORD_FIELDS
                s_fields = _SEGMENT_FIELDS
                built = [
                    seg_construct(
                        _fields_set=set(s_fields),
                        start=sd["start"],
                        end=sd["end"],
                        text=sd["text"],
                        words=[
                            word_construct(
                                _fields_set=set(w_fields),
                                start=wd["start"],
                                end=wd["end"],
                                word=wd["word"],
                            )
                            for wd in sd["words"]
                        ],
                    )
                    for sd in raw
                ]
                object.__setattr__(self, "segments", built)
                assert priv is not None
                priv["_raw_segments"] = None
                return built
        if priv is not None and name in priv:
            return priv[name]
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        copied = super().model_copy(update=update, deep=deep)
        if update is not None and "segments" in update:
            copied._raw_segments = None
        return copied

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other) or not isinstance(other, Speech):
            return super().__eq__(other)
        if self.language != other.language or self.warnings != other.warnings:
            return False
        s_raw = self._raw_segments
        o_raw = other._raw_segments
        if s_raw is not None and o_raw is not None:
            return s_raw == o_raw
        if s_raw is not None:
            return _raw_segments_equal(s_raw, other.segments)
        if o_raw is not None:
            return _raw_segments_equal(o_raw, self.segments)
        return self.segments == other.segments

    def __iter__(self) -> _FieldItems:
        yield "language", self.language
        yield "segments", self.segments
        yield "warnings", self.warnings

    def __repr_args__(self) -> list[tuple[str | None, Any]]:
        return [
            ("language", self.language),
            ("segments", self.segments),
            ("warnings", self.warnings),
        ]

    @model_serializer(mode="wrap")
    def _serialize(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> Any:
        if (
            info.exclude is not None
            or info.include is not None
            or info.exclude_unset
            or info.exclude_defaults
            or info.exclude_none
        ):
            _ = self.segments
            return handler(self)
        raw = self._raw_segments
        if raw is not None:
            return {
                "language": self.language,
                "segments": [
                    {
                        "start": sd["start"],
                        "end": sd["end"],
                        "text": sd["text"],
                        "words": [dict(wd) for wd in sd["words"]],
                    }
                    for sd in raw
                ],
                "warnings": list(self.warnings),
            }
        return handler(self)

    def model_dump_json(self, **kwargs: Any) -> str:
        if not kwargs and self._raw_segments is not None:
            return pydantic_core.to_json(
                {
                    "language": self.language,
                    "segments": self._raw_segments,
                    "warnings": self.warnings,
                }
            ).decode()
        return super().model_dump_json(**kwargs)


def validate_speech_payload(data: dict[Any, Any], *, copy: bool = True) -> Speech:
    return Speech._from_validated_dict(data, copy=copy)


def speech_to_raw_dict(speech: Speech) -> dict[str, Any] | None:
    raw = speech._raw_segments
    if raw is None:
        return None
    return {
        "language": speech.language,
        "segments": raw,
        "warnings": speech.warnings,
    }


def _result_tag(value: Any) -> str | None:
    if isinstance(value, Layout):
        return "layout"
    if isinstance(value, Speech):
        return "speech"
    if isinstance(value, dict):
        if "html" in value:
            return "layout"
        if "segments" in value:
            return "speech"
    return None


type Result = Annotated[
    Annotated[Layout, Tag("layout")] | Annotated[Speech, Tag("speech")],
    Discriminator(_result_tag),
]


def validate_result(request: Request, result: Result) -> Result:
    if isinstance(result, Speech):
        if request.kind != "speech" or request.lang not in ("auto", result.language):
            raise Failure("unexpected speech result or language")
        limit = (
            max(request.duration + 10.0, request.duration * 1.15)
            if request.duration > 0
            else None
        )
        raw = result._raw_segments
        if raw is not None:
            prev_seg = -1.0
            for sd in raw:
                ss = sd["start"]
                if ss < prev_seg:
                    raise Failure("speech segments are out of order")
                prev_seg = ss
            for sd in raw:
                prev_word = -1.0
                exceeded = limit is not None and sd["end"] > limit
                for wd in sd["words"]:
                    ws = wd["start"]
                    if ws < prev_word:
                        raise Failure("speech words are out of order")
                    prev_word = ws
                    if limit is not None and wd["end"] > limit:
                        exceeded = True
                if exceeded:
                    raise Failure("speech timestamps exceed recording duration")
            return result
        prev_seg = -1.0
        for segment in result.segments:
            if segment.start < prev_seg:
                raise Failure("speech segments are out of order")
            prev_seg = segment.start
        for segment in result.segments:
            prev_word = -1.0
            exceeded = limit is not None and segment.end > limit
            for word in segment.words:
                if word.start < prev_word:
                    raise Failure("speech words are out of order")
                prev_word = word.start
                if limit is not None and word.end > limit:
                    exceeded = True
            if exceeded:
                raise Failure("speech timestamps exceed recording duration")
    elif request.kind == "speech":
        raise Failure("expected speech result")
    return result

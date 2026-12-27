import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

APP = "transcribe-v1"
MAX_PAGES = 100_000
OCR = "datalab-to/chandra-ocr-2@af93b47dba1b47b6640c86ccf487ed2260ab9a09"
ASR = "Systran/faster-whisper-large-v3@edaa852ec7e145841d8ffdb056a99866b5f0a478"
SPEECH_SETTINGS = (
    "pcm16/16k/mono/whisperx3.8.6/large-v3/fp16/16/align-en-7a889657-es-272a92b1"
)
OCR_SETTINGS = "pdfium-300dpi/rgb/chandra0.2.0/layout/vllm0.25.1/bf16/12384"
Kind = Literal["pdf", "image", "speech"]
Language = Literal["auto", "es", "en"]
LANGUAGES: dict[str, Language] = {"auto": "auto", "es": "es", "en": "en"}
Token = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")]
Distro = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


def package_version() -> str:
    try:
        return version("transcribe-filter")
    except PackageNotFoundError:
        return "0.0.0"


def exact_int(value: object) -> object:
    if type(value) is not int:
        raise ValueError("expected an exact integer")
    return value


ExactProtocol = Annotated[Literal[1], BeforeValidator(exact_int)]
ExitCode = Annotated[Literal[1, 2, 75, 77], BeforeValidator(exact_int)]


class Failure(Exception):
    def __init__(self, message: str, code: ExitCode = 1):
        super().__init__(message)
        self.code: ExitCode = code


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
        min_length=1, max_length=MAX_PAGES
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


class Speech(Record):
    language: Literal["en", "es"] | None
    segments: list[Segment]
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def language_required(self) -> Self:
        if self.segments and self.language is None:
            raise ValueError("recognized speech requires a language")
        return self


type Result = Layout | Speech


def validate_result(request: Request, result: Result) -> Result:
    if isinstance(result, Speech):
        if request.kind != "speech" or request.lang not in ("auto", result.language):
            raise Failure("unexpected speech result or language")
        if any(b.start < a.start for a, b in zip(result.segments, result.segments[1:])):
            raise Failure("speech segments are out of order")
        limit = (
            max(request.duration + 10.0, request.duration * 1.15)
            if request.duration > 0
            else None
        )
        for segment in result.segments:
            if any(b.start < a.start for a, b in zip(segment.words, segment.words[1:])):
                raise Failure("speech words are out of order")
            if limit is not None and (
                segment.end > limit or any(word.end > limit for word in segment.words)
            ):
                raise Failure("speech timestamps exceed recording duration")
    elif request.kind == "speech":
        raise Failure("expected speech result")
    return result

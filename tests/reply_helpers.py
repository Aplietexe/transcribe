"""Shared worker reply and provenance builders for tests (zero modal imports)."""

from __future__ import annotations

import hashlib
from typing import Any

from transcribe.model import (
    APP,
    ASR,
    OCR,
    OCR_SETTINGS,
    SPEECH_SETTINGS,
    Request,
)


def make_provenance(
    request: Request | None = None,
    data: bytes | None = None,
    *,
    sha256: str | None = None,
    kind: str = "pdf",
    app: str = APP,
    settings: str | None = None,
    revision: str | None = None,
    input_id: str | None = None,
) -> dict[str, str]:
    if sha256 is None:
        if data is None:
            raise ValueError("either data or sha256 is required")
        sha256 = hashlib.sha256(data).hexdigest()
    is_speech = request.kind == "speech" if request is not None else kind == "speech"
    prov: dict[str, str] = {
        "app": app,
        "settings": settings
        if settings is not None
        else (
            request.settings
            if request is not None
            else (SPEECH_SETTINGS if is_speech else OCR_SETTINGS)
        ),
        "revision": revision
        if revision is not None
        else (request.revision if request is not None else (ASR if is_speech else OCR)),
        "sha256": sha256,
    }
    if input_id is not None:
        prov["input_id"] = input_id
    return prov


def make_ocr_reply(
    request: Request | None = None,
    data: bytes | None = None,
    *,
    html: str | None = None,
    width: int = 16,
    height: int = 16,
    warnings: list[str] | None = None,
    sha256: str | None = None,
    app: str = APP,
    settings: str | None = None,
    revision: str | None = None,
    input_id: str | None = None,
) -> dict[str, Any]:
    if html is None:
        if data is None:
            raise ValueError("either html or data is required")
        html = data.decode()
    reply: dict[str, Any] = {
        "html": html,
        "width": width,
        "height": height,
        "provenance": make_provenance(
            request,
            data,
            sha256=sha256,
            kind="pdf",
            app=app,
            settings=settings,
            revision=revision,
            input_id=input_id,
        ),
    }
    if warnings is not None:
        reply["warnings"] = warnings
    return reply


def make_speech_reply(
    request: Request | None = None,
    data: bytes | None = None,
    *,
    text: str | None = None,
    language: str | None = None,
    segments: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
    sha256: str | None = None,
    app: str = APP,
    settings: str | None = None,
    revision: str | None = None,
    input_id: str | None = None,
) -> dict[str, Any]:
    if segments is None:
        if text is None:
            if data is None:
                raise ValueError("either segments, text, or data is required")
            text = data.decode()
        segments = [{"start": 0.0, "end": 1.0, "text": text, "words": []}]
    if language is None and segments:
        language = "es" if request is not None and request.lang == "es" else "en"
    return {
        "language": language,
        "segments": segments,
        "warnings": [] if warnings is None else warnings,
        "provenance": make_provenance(
            request,
            data,
            sha256=sha256,
            kind="speech",
            app=app,
            settings=settings,
            revision=revision,
            input_id=input_id,
        ),
    }

import io
import math
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Annotated, NamedTuple

import pypdfium2 as pdfium
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, BeforeValidator, Field, ValidationError

from transcribe.model import Failure, Language, Request

DPI = 300
PIXELS = 2**25
IMAGES = ["PNG", "JPEG", "WEBP", "TIFF"]
DEMUXERS = "mov,matroska,ogg,mp3,wav,flac,aac,avi,asf,flv,mpegts,mpeg,aiff,caf,amr,w64"
GUARD = ["-protocol_whitelist", "file", "-format_whitelist", DEMUXERS]
LANGUAGES: dict[str, Language] = {"auto": "auto", "es": "es", "en": "en"}
UNSUPPORTED = "unsupported input: expected a PDF, a PNG, JPEG, WebP or TIFF image, or audio or video"
PAGES_ONLY = "--pages applies only to PDF input"
LANG_ONLY = "--lang applies only to audio and video input"


def _probe_float(value: object) -> object:
    if isinstance(value, str) and value.strip().upper() in ("", "N/A"):
        return None
    return value


ProbeFloat = Annotated[float | None, BeforeValidator(_probe_float)]


class Stream(BaseModel):
    index: int
    codec_type: str = ""
    start_time: ProbeFloat = None
    duration: ProbeFloat = None
    disposition: dict[str, int] = Field(default_factory=dict)


class Container(BaseModel):
    start_time: ProbeFloat = None
    duration: ProbeFloat = None


class Probe(BaseModel):
    format: Container
    streams: list[Stream] = Field(default_factory=list)


class Track(NamedTuple):
    index: int
    offset: float
    duration: float


def prepare(
    path: Path,
    digest: str,
    pages: str | None,
    lang: str | None,
    scope: tuple[str, ...] | None,
) -> Request:
    if lang is not None and lang not in LANGUAGES:
        raise Failure(f"unsupported language {lang!r}: use auto, es or en", 2)
    if is_image(path):
        if pages is not None:
            raise Failure(PAGES_ONLY, 2)
        if lang is not None:
            raise Failure(LANG_ONLY, 2)
        return Request(protocol=1, digest=digest, kind="image", pages=(1,), scope=scope)
    with path.open("rb") as source:
        head = source.read(1024)
    if b"%PDF-" in head:
        with open_pdf(path) as pdf:
            count = len(pdf)
        if lang is not None:
            raise Failure(LANG_ONLY, 2)
        return Request(
            protocol=1,
            digest=digest,
            kind="pdf",
            pages=select(pages, count),
            scope=scope,
        )
    track = default_track(path)
    if pages is not None:
        raise Failure(PAGES_ONLY, 2)
    return Request(
        protocol=1,
        digest=digest,
        kind="speech",
        pages=(1,),
        lang=LANGUAGES[lang or "auto"],
        scope=scope,
        offset=track.offset,
        duration=track.duration,
    )


def payload(path: Path, request: Request, page: int) -> bytes:
    match request.kind:
        case "pdf":
            return png(render_page(path, page))
        case "image":
            return png(load_image(path))
        case "speech":
            return pcm(path)


def select(spec: str | None, count: int) -> tuple[int, ...]:
    if not count:
        raise Failure("the PDF has no pages", 2)
    if spec is None:
        if count > 100000:
            raise Failure("select at most 100000 pages", 2)
        return tuple(range(1, count + 1))
    chosen: set[int] = set()
    for part in spec.split(","):
        bounds = re.fullmatch(r"([0-9]{1,12})(?:-([0-9]{1,12}))?", part)
        first, last = map(int, bounds.groups(bounds[1])) if bounds else (0, 0)
        if not 1 <= first <= last:
            raise Failure(
                f"invalid page range {spec!r}: use page numbers such as 2,5-8", 2
            )
        if last > count:
            raise Failure(f"page {last} does not exist: the PDF has {count} pages", 2)
        if last - first >= 100000:
            raise Failure("select at most 100000 pages", 2)
        chosen.update(range(first, last + 1))
        if len(chosen) > 100000:
            raise Failure("select at most 100000 pages", 2)
    return tuple(sorted(chosen))


def open_pdf(path: Path) -> pdfium.PdfDocument:
    try:
        return pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        raise Failure(f"unreadable PDF: {error}", 2) from None


def render_page(path: Path, page: int) -> Image.Image:
    with open_pdf(path) as pdf:
        pdf.init_forms()
        sheet = pdf[page - 1]
        width, height = sheet.get_size()
        return sheet.render(
            scale=DPI / 72 * fit(width * DPI / 72, height * DPI / 72)
        ).to_pil()


def is_image(path: Path) -> bool:
    try:
        with Image.open(path, formats=IMAGES) as image:
            frames = 1 if image.format == "MPO" else getattr(image, "n_frames", 1)
    except UnidentifiedImageError:
        return False
    except Image.DecompressionBombError:
        raise Failure("the image is too large to decode safely", 2) from None
    if frames > 1:
        raise Failure(f"the image has {frames} frames: convert it to PDF first", 2)
    return True


def load_image(path: Path) -> Image.Image:
    try:
        with Image.open(path, formats=IMAGES) as image:
            scale = fit(image.width, image.height)
            image.thumbnail(
                (
                    max(1, round(image.width * scale)),
                    max(1, round(image.height * scale)),
                )
            )
            picture = ImageOps.exif_transpose(image)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise Failure(f"cannot decode the image: {error}", 2) from None
    if picture.mode == "F":
        lo, hi = picture.getextrema()
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            if hi <= 1.0 and lo >= 0.0:
                picture = picture.point(lambda v: v * 255.0).convert("L")
            elif hi > lo:
                span = hi - lo
                picture = picture.point(lambda v: (v - lo) * 255.0 / span).convert("L")
            else:
                picture = picture.convert("L")
    elif picture.mode.startswith("I"):
        picture = picture.convert("I").point(lambda v: v * (1 / 256)).convert("L")
    if picture.has_transparency_data:
        white = Image.new("RGBA", picture.size, "white")
        picture = Image.alpha_composite(white, picture.convert("RGBA"))
    return picture.convert("RGB")


def fit(width: float, height: float) -> float:
    if not math.isfinite(width * height) or width <= 0 or height <= 0:
        raise Failure("invalid page dimensions", 2)
    return min(1.0, math.sqrt(PIXELS / (width * height)))


def is_white(path: Path, request: Request, page: int) -> bool:
    image = render_page(path, page) if request.kind == "pdf" else load_image(path)
    return image.convert("RGB").getextrema() == ((255, 255),) * 3


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()


def _probe_track(path: Path) -> Track:
    probe = ["ffprobe", "-v", "error", *GUARD, "-show_format", "-show_streams"]
    output = run([*probe, "-of", "json", f"file:{path}"], UNSUPPORTED)
    try:
        info = Probe.model_validate_json(output)
    except ValidationError:
        raise Failure(UNSUPPORTED, 2) from None
    audio = [stream for stream in info.streams if stream.codec_type == "audio"]
    if not audio:
        raise Failure("no audio track", 2)
    track = next((s for s in audio if s.disposition.get("default")), audio[0])
    origin = info.format.start_time or 0.0
    start = origin if track.start_time is None else track.start_time
    end = origin + (info.format.duration or 0.0)
    duration = end - start if track.duration is None else track.duration
    return Track(track.index, max(0.0, start - origin), max(0.0, duration))


@lru_cache(maxsize=64)
def _cached_track(
    resolved: str,
    mtime_ns: int,
    ctime_ns: int,
    size: int,
    dev: int,
    ino: int,
    path_env: str,
    run_fn: object,
    sub_run: object,
    raw_path: str,
) -> Track:
    return _probe_track(Path(raw_path))


def default_track(path: Path) -> Track:
    try:
        st = path.stat()
        resolved = str(path.resolve())
        hash(run)
        hash(subprocess.run)
    except (OSError, TypeError):
        return _probe_track(path)
    return _cached_track(
        resolved,
        st.st_mtime_ns,
        st.st_ctime_ns,
        st.st_size,
        st.st_dev,
        st.st_ino,
        os.environ.get("PATH", ""),
        run,
        subprocess.run,
        str(path),
    )


def pcm(path: Path) -> bytes:
    track = default_track(path)
    decode = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *GUARD]
    mono = "-af aresample=async=1 -ac 1 -ar 16000 -c:a pcm_s16le -f s16le pipe:1"
    command = [*decode, "-i", f"file:{path}", "-map", f"0:{track.index}", *mono.split()]
    audio = run(command, "cannot decode the audio track")
    if not audio:
        raise Failure("the audio track has no samples", 2)
    return audio


def run(command: list[str], failure: str) -> bytes:
    try:
        done = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, check=False
        )
    except FileNotFoundError:
        raise Failure(f"{command[0]} is not installed", 1) from None
    if done.returncode:
        raise Failure(failure, 2)
    return done.stdout

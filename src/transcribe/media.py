import io
import math
import re
import subprocess
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NamedTuple

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, BeforeValidator, Field, ValidationError

from transcribe.model import Failure, Language, Request
from transcribe.wire import MAX_MEDIA

if TYPE_CHECKING:
    import pypdfium2 as pdfium

DPI = 300
PIXELS = 2**25
PCM_CHUNK = 1024 * 1024
IMAGES = ["PNG", "JPEG", "WEBP", "TIFF"]
DEMUXERS = "mov,matroska,ogg,mp3,wav,flac,aac,avi,asf,flv,mpegts,mpeg,aiff,caf,amr,w64"
GUARD = ["-protocol_whitelist", "file", "-format_whitelist", DEMUXERS]
LANGUAGES: dict[str, Language] = {"auto": "auto", "es": "es", "en": "en"}
UNSUPPORTED = "unsupported input: expected a PDF, a PNG, JPEG, WebP or TIFF image, or audio or video"
PAGES_ONLY = "--pages applies only to PDF input"
LANG_ONLY = "--lang applies only to audio and video input"
PAYLOAD_BOUNDS = "media payload is empty or exceeds 1 GiB"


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


class Prepared(NamedTuple):
    request: Request
    track_index: int | None = None


def prepare_media(
    path: Path,
    digest: str,
    pages: str | None,
    lang: str | None,
    scope: tuple[str, ...] | None,
) -> Prepared:
    if lang is not None and lang not in LANGUAGES:
        raise Failure(f"unsupported language {lang!r}: use auto, es or en", 2)
    if is_image(path):
        if pages is not None:
            raise Failure(PAGES_ONLY, 2)
        if lang is not None:
            raise Failure(LANG_ONLY, 2)
        return Prepared(
            Request(protocol=1, digest=digest, kind="image", pages=(1,), scope=scope)
        )
    with path.open("rb") as source:
        head = source.read(1024)
    if b"%PDF-" in head:
        with open_pdf(path) as pdf:
            count = len(pdf)
        if lang is not None:
            raise Failure(LANG_ONLY, 2)
        return Prepared(
            Request(
                protocol=1,
                digest=digest,
                kind="pdf",
                pages=select(pages, count),
                scope=scope,
            )
        )
    track = default_track(path)
    if pages is not None:
        raise Failure(PAGES_ONLY, 2)
    return Prepared(
        Request(
            protocol=1,
            digest=digest,
            kind="speech",
            pages=(1,),
            lang=LANGUAGES[lang or "auto"],
            scope=scope,
            offset=track.offset,
            duration=track.duration,
        ),
        track_index=track.index,
    )


def prepare(
    path: Path,
    digest: str,
    pages: str | None,
    lang: str | None,
    scope: tuple[str, ...] | None,
) -> Request:
    return prepare_media(path, digest, pages, lang, scope).request


def payload(
    path: Path,
    request: Request,
    page: int,
    *,
    pdf: "pdfium.PdfDocument | None" = None,
    track_index: int | None = None,
) -> bytes:
    match request.kind:
        case "pdf":
            image = render_page(path, page, pdf=pdf)
            try:
                return png(image)
            finally:
                image.close()
        case "image":
            image = load_image(path)
            try:
                return png(image)
            finally:
                image.close()
        case "speech":
            return pcm(path, track_index=track_index)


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


def open_pdf(path: Path, *, forms: bool = False) -> "pdfium.PdfDocument":
    import pypdfium2 as pdfium

    try:
        doc = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        raise Failure(f"unreadable PDF: {error}", 2) from None
    if forms:
        try:
            doc.init_forms()
        except BaseException:
            doc.close()
            raise
    return doc


def _render_pdf(pdf: "pdfium.PdfDocument", page: int) -> Image.Image:
    sheet = pdf[page - 1]
    try:
        width, height = sheet.get_size()
        scale = DPI / 72 * fit(width * DPI / 72, height * DPI / 72)
        bitmap = sheet.render(scale=scale)
        try:
            return bitmap.to_pil()
        finally:
            bitmap.close()
    finally:
        sheet.close()


def render_page(
    path: Path, page: int, *, pdf: "pdfium.PdfDocument | None" = None
) -> Image.Image:
    if pdf is not None:
        return _render_pdf(pdf, page)
    with open_pdf(path, forms=True) as doc:
        return _render_pdf(doc, page)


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
            image.load()
            ImageOps.exif_transpose(image, in_place=True)
            picture: Image.Image = image
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise Failure(f"cannot decode the image: {error}", 2) from None
    if picture.mode == "F":
        lo, hi = picture.getextrema()
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            if hi <= 1.0 and lo >= 0.0:
                scaled = picture.point(lambda v: v * 255.0)
                picture.close()
                picture = scaled.convert("L")
                scaled.close()
            elif hi > lo:
                span = hi - lo
                scaled = picture.point(lambda v: (v - lo) * 255.0 / span)
                picture.close()
                picture = scaled.convert("L")
                scaled.close()
            else:
                gray = picture.convert("L")
                picture.close()
                picture = gray
    elif picture.mode.startswith("I"):
        int32 = picture if picture.mode == "I" else picture.convert("I")
        if int32 is not picture:
            picture.close()
        scaled = int32.point(lambda v: v * (1 / 256))
        int32.close()
        picture = scaled.convert("L")
        scaled.close()
    if picture.has_transparency_data:
        rgba = picture if picture.mode == "RGBA" else picture.convert("RGBA")
        if rgba is not picture:
            picture.close()
        white = Image.new("RGBA", rgba.size, "white")
        composited = Image.alpha_composite(white, rgba)
        white.close()
        rgba.close()
        picture = composited
    if picture.mode != "RGB":
        rgb = picture.convert("RGB")
        picture.close()
        picture = rgb
    return picture


def fit(width: float, height: float) -> float:
    if not math.isfinite(width * height) or width <= 0 or height <= 0:
        raise Failure("invalid page dimensions", 2)
    return min(1.0, math.sqrt(PIXELS / (width * height)))


def is_white(
    path: Path,
    request: Request,
    page: int,
    *,
    pdf: "pdfium.PdfDocument | None" = None,
) -> bool:
    image = (
        render_page(path, page, pdf=pdf) if request.kind == "pdf" else load_image(path)
    )
    try:
        if image.mode != "RGB":
            rgb = image.convert("RGB")
            image.close()
            image = rgb
        return image.getextrema() == ((255, 255),) * 3
    finally:
        image.close()


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()


def default_track(path: Path) -> Track:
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


def _pcm_command(path: Path, track_index: int | None) -> list[str]:
    index = default_track(path).index if track_index is None else track_index
    decode = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *GUARD]
    mono = "-af aresample=async=1 -ac 1 -ar 16000 -c:a pcm_s16le -f s16le pipe:1"
    return [*decode, "-i", f"file:{path}", "-map", f"0:{index}", *mono.split()]


def _terminate(proc: subprocess.Popen[bytes]) -> None:
    if proc.stdout is not None:
        with suppress(OSError):
            proc.stdout.close()
    if proc.poll() is None:
        with suppress(OSError):
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with suppress(OSError):
                proc.kill()
            proc.wait(timeout=5)


def _stream_pcm(
    path: Path,
    sink: Callable[[bytes], object],
    *,
    track_index: int | None = None,
    limit: int = MAX_MEDIA,
) -> int:
    command = _pcm_command(path, track_index)
    try:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        raise Failure(f"{command[0]} is not installed", 1) from None
    total = 0
    try:
        assert proc.stdout is not None
        while True:
            want = min(PCM_CHUNK, (limit - total) + 1)
            chunk = proc.stdout.read(want)
            if not chunk:
                break
            if total + len(chunk) > limit:
                raise Failure(PAYLOAD_BOUNDS, 2)
            sink(chunk)
            total += len(chunk)
        proc.stdout.close()
        if proc.wait():
            raise Failure("cannot decode the audio track", 2)
    except BaseException:
        _terminate(proc)
        raise
    if total == 0:
        raise Failure("the audio track has no samples", 2)
    return total


def pcm(path: Path, *, track_index: int | None = None, limit: int = MAX_MEDIA) -> bytes:
    chunks: list[bytes] = []
    _stream_pcm(path, chunks.append, track_index=track_index, limit=limit)
    return b"".join(chunks)


def pcm_file(
    path: Path,
    dest: Path,
    *,
    track_index: int | None = None,
    limit: int = MAX_MEDIA,
) -> int:
    try:
        with dest.open("wb") as out:
            return _stream_pcm(path, out.write, track_index=track_index, limit=limit)
    except BaseException:
        with suppress(OSError):
            dest.unlink()
        raise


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

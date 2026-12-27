import io
import math
import re
import struct
import subprocess
import wave
import zlib
from pathlib import Path
from typing import Annotated, NamedTuple, Self

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, BeforeValidator, Field, ValidationError

from transcribe.model import Failure, Language, Request
from transcribe.wire import MAX_MEDIA

DPI = 300
PIXELS = 2**25
IMAGES = ["PNG", "JPEG", "WEBP", "TIFF"]
DEMUXERS = "mov,matroska,ogg,mp3,wav,flac,aac,avi,asf,flv,mpegts,mpeg,aiff,caf,amr,w64"
GUARD = ["-protocol_whitelist", "file", "-format_whitelist", DEMUXERS]
LANGUAGES: dict[str, Language] = {"auto": "auto", "es": "es", "en": "en"}
UNSUPPORTED = "unsupported input: expected a PDF, a PNG, JPEG, WebP or TIFF image, or audio or video"
PAGES_ONLY = "--pages applies only to PDF input"
LANG_ONLY = "--lang applies only to audio and video input"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_WHITE_CHUNK = b"\xff" * (1 << 20)
_PNG_BATCH_BYTES = 1 << 20


def _probe_scalar(value: object) -> object:
    if isinstance(value, str) and value.strip().upper() in ("", "N/A"):
        return None
    return value


ProbeFloat = Annotated[float | None, BeforeValidator(_probe_scalar)]
ProbeInt = Annotated[int | None, BeforeValidator(_probe_scalar)]


class Stream(BaseModel):
    index: int
    codec_type: str = ""
    codec_name: str = ""
    sample_rate: ProbeInt = None
    channels: ProbeInt = None
    start_time: ProbeFloat = None
    duration: ProbeFloat = None
    disposition: dict[str, int] = Field(default_factory=dict)


class Container(BaseModel):
    format_name: str = ""
    start_time: ProbeFloat = None
    duration: ProbeFloat = None


class Probe(BaseModel):
    format: Container
    streams: list[Stream] = Field(default_factory=list)


class Track(NamedTuple):
    index: int
    offset: float
    duration: float
    wav_pcm16_16k_mono: bool = False


class Source:
    """Reusable per-file media state across prepare(), payload(), and is_white()."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._pdf: pdfium.PdfDocument | None = None
        self._pdf_forms: bool = False
        self._track: Track | None = None
        self._white: dict[int, bool] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if self._pdf is not None:
            self._pdf.close()
            self._pdf = None
            self._pdf_forms = False

    def _get_pdf(self, *, forms: bool = False) -> pdfium.PdfDocument:
        if self._pdf is None:
            self._pdf = open_pdf(self.path)
        if forms and not self._pdf_forms:
            self._pdf.init_forms()
            self._pdf_forms = True
        return self._pdf

    def prepare(
        self,
        digest: str,
        pages: str | None,
        lang: str | None,
        scope: tuple[str, ...] | None,
    ) -> Request:
        if lang is not None and lang not in LANGUAGES:
            raise Failure(f"unsupported language {lang!r}: use auto, es or en", 2)
        if is_image(self.path):
            if pages is not None:
                raise Failure(PAGES_ONLY, 2)
            if lang is not None:
                raise Failure(LANG_ONLY, 2)
            return Request(
                protocol=1, digest=digest, kind="image", pages=(1,), scope=scope
            )
        with self.path.open("rb") as source:
            head = source.read(1024)
        if b"%PDF-" in head:
            pdf = self._get_pdf()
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
        track = default_track(self.path)
        self._track = track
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

    def payload(self, request: Request, page: int) -> bytes:
        match request.kind:
            case "pdf":
                data, white = _pdf_page_payload(self._get_pdf(forms=True), page)
                self._white[page] = white
                return data
            case "image":
                data, white = _image_payload(self.path)
                if white is not None:
                    self._white[page] = white
                return data
            case "speech":
                return pcm(self.path, track=self._track)

    def is_white(self, request: Request, page: int) -> bool:
        cached = self._white.get(page)
        if cached is not None:
            return cached
        if request.kind == "pdf":
            white = _pdf_page_is_white(self, page)
        else:
            image = load_image(self.path)
            white = _rgb_buffer_is_white(
                image.width,
                image.height,
                image.width * 3,
                memoryview(image.tobytes()),
            )
        self._white[page] = white
        return white


def open_source(path: Path) -> Source:
    return Source(path)


def prepare(
    path: Path,
    digest: str,
    pages: str | None,
    lang: str | None,
    scope: tuple[str, ...] | None,
) -> Request:
    with Source(path) as source:
        return source.prepare(digest, pages, lang, scope)


def payload(path: Path, request: Request, page: int) -> bytes:
    with Source(path) as source:
        return source.payload(request, page)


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
        try:
            width, height = sheet.get_size()
            return sheet.render(
                scale=DPI / 72 * fit(width * DPI / 72, height * DPI / 72),
                rev_byteorder=True,
            ).to_pil()
        finally:
            sheet.close()


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(kind)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def _encode_rgb_png(
    width: int, height: int, stride: int, data: memoryview
) -> tuple[bytes, bool]:
    row_bytes = width * 3
    row_len = row_bytes + 1
    batch = max(1, min(height, _PNG_BATCH_BYTES // row_len))
    scratch = bytearray(batch * row_len)
    smv = memoryview(scratch)
    all_white = (
        row_bytes > 0
        and height > 0
        and data[0] == 0xFF
        and data[1] == 0xFF
        and data[2] == 0xFF
    )
    white_block = (b"\x00" + b"\xff" * row_bytes) * batch if all_white else b""
    comp = zlib.compressobj(1)
    parts: list[bytes] = []
    for y0 in range(0, height, batch):
        rows = min(batch, height - y0)
        for dy in range(rows):
            dst = dy * row_len
            src = (y0 + dy) * stride
            smv[dst + 1 : dst + row_len] = data[src : src + row_bytes]
        if all_white:
            if rows == batch:
                if scratch != white_block:
                    all_white = False
                    white_block = b""
            elif scratch[: rows * row_len] != white_block[: rows * row_len]:
                all_white = False
                white_block = b""
        compressed = comp.compress(smv[: rows * row_len])
        if compressed:
            parts.append(compressed)
    tail = comp.flush()
    if tail:
        parts.append(tail)
    idat = b"".join(parts)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b""),
        all_white,
    )


def _bytes_all_ff(buf: memoryview) -> bool:
    n = len(buf)
    if n == 0:
        return True
    if buf[0] != 0xFF or buf[n - 1] != 0xFF:
        return False
    step = len(_WHITE_CHUNK)
    end = n - (n % step)
    for i in range(0, end, step):
        if buf[i : i + step].tobytes() != _WHITE_CHUNK:
            return False
    return end == n or buf[end:].tobytes() == _WHITE_CHUNK[: n - end]


def _rgb_buffer_is_white(
    width: int, height: int, stride: int, data: memoryview
) -> bool:
    row_bytes = width * 3
    if stride == row_bytes:
        return _bytes_all_ff(data[: height * row_bytes])
    white_row = b"\xff" * row_bytes
    for y in range(height):
        start = y * stride
        if data[start : start + row_bytes].tobytes() != white_row:
            return False
    return True


def _bitmap_is_white(bitmap: pdfium.PdfBitmap) -> bool:
    if bitmap.mode == "RGB" and bitmap.n_channels == 3:
        return _rgb_buffer_is_white(
            bitmap.width,
            bitmap.height,
            bitmap.stride,
            memoryview(bitmap.buffer).cast("B"),
        )
    image = bitmap.to_pil()
    if image.mode != "RGB":
        image = image.convert("RGB")
    return _rgb_buffer_is_white(
        image.width, image.height, image.width * 3, memoryview(image.tobytes())
    )


def _pdf_page_payload(pdf: pdfium.PdfDocument, page: int) -> tuple[bytes, bool]:
    sheet = pdf[page - 1]
    try:
        width, height = sheet.get_size()
        scale = DPI / 72 * fit(width * DPI / 72, height * DPI / 72)
        bitmap = sheet.render(scale=scale, rev_byteorder=True)
        try:
            if bitmap.mode == "RGB" and bitmap.n_channels == 3:
                buf = memoryview(bitmap.buffer).cast("B")
                return _encode_rgb_png(bitmap.width, bitmap.height, bitmap.stride, buf)
            image = bitmap.to_pil()
            if image.mode != "RGB":
                image = image.convert("RGB")
            return _encode_rgb_png(
                image.width, image.height, image.width * 3, memoryview(image.tobytes())
            )
        finally:
            bitmap.close()
    finally:
        sheet.close()


def _pdf_page_is_white(source: Source, page: int) -> bool:
    pdf = source._get_pdf()
    sheet = pdf[page - 1]
    try:
        width, height = sheet.get_size()
        scale = DPI / 72 * fit(width * DPI / 72, height * DPI / 72)
        if (
            pdfium_c.FPDF_GetFormType(pdf.raw) == 0
            and pdfium_c.FPDFPage_CountObjects(sheet.raw) == 0
            and pdfium_c.FPDFPage_GetAnnotCount(sheet.raw) == 0
        ):
            return True
    finally:
        sheet.close()
    pdf = source._get_pdf(forms=True)
    sheet = pdf[page - 1]
    try:
        bitmap = sheet.render(scale=scale, rev_byteorder=True)
        try:
            return _bitmap_is_white(bitmap)
        finally:
            bitmap.close()
    finally:
        sheet.close()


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


def _has_post_idat_exif(raw: bytes) -> bool:
    """Return True if a verified PNG carries EXIF metadata after the first IDAT."""
    pos = len(_PNG_SIGNATURE)
    end = len(raw)
    seen_idat = False
    while pos + 12 <= end:
        (length,) = struct.unpack_from(">I", raw, pos)
        kind = raw[pos + 4 : pos + 8]
        if kind == b"IEND":
            return False
        if kind == b"IDAT":
            seen_idat = True
        elif seen_idat:
            if kind == b"eXIf":
                return True
            if kind in (b"tEXt", b"zTXt", b"iTXt") and raw[
                pos + 8 : pos + 8 + min(length, 22)
            ].startswith(b"Raw profile type exif\x00"):
                return True
        pos += 12 + length
    return False


def _image_payload(path: Path) -> tuple[bytes, bool | None]:
    try:
        file_size = path.stat().st_size
        with Image.open(path, formats=IMAGES) as image:
            scale = fit(image.width, image.height)
            pre_exif_ok = "Raw profile type exif" not in image.info and (
                "exif" not in image.info or image.getexif().get(0x0112) in (None, 1)
            )
            can_passthrough = (
                image.format == "PNG"
                and image.mode == "RGB"
                and scale == 1.0
                and not image.has_transparency_data
                and "transparency" not in image.info
                and getattr(image, "n_frames", 1) == 1
                and not getattr(image, "is_animated", False)
                and pre_exif_ok
                and 0 < file_size <= MAX_MEDIA
            )
        if can_passthrough:
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw), formats=["PNG"]) as checked:
                if checked.format != "PNG" or checked.mode != "RGB" or not checked.tile:
                    raise ValueError("corrupt PNG image")
                checked.verify()
            if (
                len(raw) >= 33
                and raw[24] == 8
                and raw[25] == 2
                and not _has_post_idat_exif(raw)
            ):
                return raw, None
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise Failure(f"cannot decode the image: {error}", 2) from None
    image = load_image(path)
    raw_rgb = image.tobytes()
    encoded, white = _encode_rgb_png(
        image.width, image.height, image.width * 3, memoryview(raw_rgb)
    )
    return encoded, white


def load_image(path: Path) -> Image.Image:
    try:
        with Image.open(path, formats=IMAGES) as image:
            scale = fit(image.width, image.height)
            if scale < 1.0:
                image.thumbnail(
                    (
                        max(1, round(image.width * scale)),
                        max(1, round(image.height * scale)),
                    )
                )
            image.load()
            ImageOps.exif_transpose(image, in_place=True)
            picture = image
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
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
        rgba = picture if picture.mode == "RGBA" else picture.convert("RGBA")
        white = Image.new("RGB", rgba.size, (255, 255, 255))
        white.paste(rgba, mask=rgba)
        return white
    if picture.mode == "RGB":
        return picture
    return picture.convert("RGB")


def fit(width: float, height: float) -> float:
    if not math.isfinite(width * height) or width <= 0 or height <= 0:
        raise Failure("invalid page dimensions", 2)
    return min(1.0, math.sqrt(PIXELS / (width * height)))


def is_white(path: Path, request: Request, page: int) -> bool:
    with Source(path) as source:
        return source.is_white(request, page)


def png(image: Image.Image) -> bytes:
    if image.mode == "RGB":
        raw = image.tobytes()
        encoded, _ = _encode_rgb_png(
            image.width, image.height, image.width * 3, memoryview(raw)
        )
        return encoded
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
    wav_fast = (
        info.format.format_name == "wav"
        and len(info.streams) == 1
        and track.codec_name == "pcm_s16le"
        and track.sample_rate == 16000
        and track.channels == 1
        and info.format.start_time in (None, 0.0)
        and track.start_time in (None, 0.0)
    )
    return Track(track.index, max(0.0, start - origin), max(0.0, duration), wav_fast)


def _read_wav_pcm16_16k_mono(path: Path) -> bytes | None:
    try:
        file_size = path.stat().st_size
        with wave.open(str(path), "rb") as reader:
            if (
                reader.getnchannels() != 1
                or reader.getsampwidth() != 2
                or reader.getframerate() != 16000
                or reader.getcomptype() != "NONE"
            ):
                return None
            frames = reader.getnframes()
            expected = frames * 2
            if expected <= 0:
                return None
            if expected > MAX_MEDIA:
                if file_size > MAX_MEDIA:
                    raise Failure("media payload is empty or exceeds 1 GiB", 2)
                return None
            if expected > file_size:
                return None
            audio = reader.readframes(frames)
    except (wave.Error, EOFError, OSError):
        return None
    if len(audio) != expected:
        return None
    return audio


def pcm(path: Path, *, track: Track | None = None) -> bytes:
    if track is None:
        track = default_track(path)
    if track.wav_pcm16_16k_mono:
        audio = _read_wav_pcm16_16k_mono(path)
        if audio is not None:
            return audio
    decode = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *GUARD]
    mono = "-vn -sn -dn -af aresample=async=1 -ac 1 -ar 16000 -c:a pcm_s16le -f s16le pipe:1"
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

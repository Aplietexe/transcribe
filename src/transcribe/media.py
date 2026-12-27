from __future__ import annotations

import errno
import io
import math
import re
import subprocess
import sys
import tempfile
from collections.abc import Generator, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import IO, TYPE_CHECKING, Annotated, NamedTuple

from PIL import ExifTags, Image, ImageMath, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, BeforeValidator, Field, ValidationError

from transcribe import LANGUAGES
from transcribe.model import MAX_PAGES, Failure, Request
from transcribe.wire import MAX_MEDIA, Frame

if TYPE_CHECKING:
    import pypdfium2 as pdfium

CHUNK = 1024 * 1024
DPI = 300
PIXELS = 2**25
IMAGES = ["PNG", "JPEG", "WEBP", "TIFF"]
DEMUXERS = "mov,matroska,ogg,mp3,wav,flac,aac,avi,asf,flv,mpegts,mpeg,aiff,caf,amr,w64"
GUARD = ["-protocol_whitelist", "file", "-format_whitelist", DEMUXERS]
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


class Media(NamedTuple):
    request: Request
    path: Path
    pdf: pdfium.PdfDocument | None = None
    track: Track | None = None

    @contextmanager
    def image(self, page: int) -> Generator[Image.Image]:
        if self.pdf is None:
            with closing(load_image(self.path)) as image:
                yield image
            return
        with closing(self.pdf[page - 1]) as sheet:
            width, height = sheet.get_size()
            scale = DPI / 72 * fit(width * DPI / 72, height * DPI / 72)
            with (
                closing(sheet.render(scale=scale)) as bitmap,
                closing(bitmap.to_pil()) as image,
            ):
                yield image

    def is_white(self, page: int) -> bool:
        with self.image(page) as image:
            return image.getextrema() == ((255, 255),) * 3

    @contextmanager
    def payload(self, page: int) -> Generator[Frame]:
        if self.track is not None:
            with tempfile.TemporaryDirectory(
                dir=self.path.parent, ignore_cleanup_errors=sys.platform == "win32"
            ) as folder:
                output = Path(folder) / "speech.flac"
                size = encode_flac(self.path, self.track.index, output)
                with output.open("rb") as audio:
                    yield Frame(size, audio_chunks(audio, size))
            return
        with self.image(page) as image:
            buffer = io.BytesIO()
            image.save(buffer, "PNG", compress_level=1)
        data = buffer.getvalue()
        yield Frame(len(data), (data,))


@contextmanager
def prepare(
    path: Path,
    digest: str,
    pages: str | None,
    lang: str | None,
    scope: tuple[str, ...] | None,
) -> Generator[Media]:
    if lang is not None and lang not in LANGUAGES:
        raise Failure(f"unsupported language {lang!r}: use auto, es or en", 2)
    if is_image(path):
        if pages is not None:
            raise Failure(PAGES_ONLY, 2)
        if lang is not None:
            raise Failure(LANG_ONLY, 2)
        request = Request(
            protocol=1, digest=digest, kind="image", pages=(1,), scope=scope
        )
        yield Media(request, path)
        return
    with path.open("rb") as source:
        head = source.read(1024)
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        raise Failure("cannot decode the PNG image header", 2)
    if b"%PDF-" in head:
        if lang is not None:
            raise Failure(LANG_ONLY, 2)
        import pypdfium2 as pdfium

        try:
            with pdfium.PdfDocument(path) as pdf:
                pdf.init_forms()
                request = Request(
                    protocol=1,
                    digest=digest,
                    kind="pdf",
                    pages=select(pages, len(pdf)),
                    scope=scope,
                )
                yield Media(request, path, pdf=pdf)
        except pdfium.PdfiumError as error:
            raise Failure(f"unreadable PDF: {error}", 2) from None
        return
    track = default_track(path)
    if pages is not None:
        raise Failure(PAGES_ONLY, 2)
    request = Request(
        protocol=1,
        digest=digest,
        kind="speech",
        audio_format="flac",
        pages=(1,),
        lang=LANGUAGES[lang or "auto"],
        scope=scope,
        offset=track.offset,
        duration=track.duration,
    )
    yield Media(request, path, track=track)


def select(spec: str | None, count: int) -> tuple[int, ...]:
    if not count:
        raise Failure("the PDF has no pages", 2)
    if spec is None:
        if count > MAX_PAGES:
            raise Failure(f"select at most {MAX_PAGES} pages", 2)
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
        if last - first >= MAX_PAGES:
            raise Failure(f"select at most {MAX_PAGES} pages", 2)
        chosen.update(range(first, last + 1))
        if len(chosen) > MAX_PAGES:
            raise Failure(f"select at most {MAX_PAGES} pages", 2)
    return tuple(sorted(chosen))


@contextmanager
def open_image(path: Path) -> Generator[Image.Image]:
    # Pillow's TIFF mmap path uses the rotated size to read unrotated rows.
    with path.open("rb") as source:
        try:
            with Image.open(source, formats=IMAGES) as image:
                yield image
        except UnidentifiedImageError:
            raise
        except Image.DecompressionBombError:
            raise Failure("the image is too large to decode safely", 2) from None
        except (KeyError, OSError, SyntaxError, TypeError, ValueError) as error:
            # A malformed TIFF can direct the decoder to seek to an invalid offset.
            if isinstance(error, OSError) and error.errno not in (None, errno.EINVAL):
                raise
            raise Failure(f"cannot decode the image: {error}", 2) from None


def is_image(path: Path) -> bool:
    try:
        with open_image(path) as image:
            frames = 1 if image.format == "MPO" else getattr(image, "n_frames", 1)
    except UnidentifiedImageError:
        return False
    if frames > 1:
        raise Failure(f"the image has {frames} frames: convert it to PDF first", 2)
    return True


def load_image(path: Path) -> Image.Image:
    with open_image(path) as image:
        if image.format == "TIFF":
            image.load()
        picture = image
        unsigned32 = (
            image.mode == "I"
            and image.format == "TIFF"
            and image.getexif().get(ExifTags.Base.SampleFormat, 1) == 1
        )
        if unsigned32:
            # Pillow stores uint32 as signed. Flip the sign bit before interpolation.
            picture = ImageMath.lambda_eval(
                lambda args: args["scan"] ^ -(2**31), scan=image
            )
        scale = fit(*picture.size)
        width, height = (max(1, round(side * scale)) for side in picture.size)
        if width >= height:
            width = min(width, PIXELS // height)
        else:
            height = min(height, PIXELS // width)
        if picture.mode in ("I", "F"):
            # Bicubic overshoot breaks float calibration and can overflow int32.
            # Pillow's block reduction can also overflow on wide integers.
            picture.thumbnail(
                (width, height), Image.Resampling.BILINEAR, reducing_gap=None
            )
        else:
            picture.thumbnail((width, height))
        ImageOps.exif_transpose(picture, in_place=True)
    if picture.mode in ("F", "I"):
        lo, hi = picture.getextrema()
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            if picture.mode == "F" and 0 <= lo <= hi <= 1:
                lo, hi = 0, 1
            if hi > lo:
                span = hi - lo
                picture = picture.point(lambda v: (v - lo) * 255.0 / span).convert("L")
    if picture.mode.startswith("I"):
        offset = 2**31 if unsigned32 else 0
        picture = picture.convert("I").point(lambda v: (v + offset) / 256).convert("L")
    if picture.has_transparency_data:
        white = Image.new("RGBA", picture.size, "white")
        picture = Image.alpha_composite(white, picture.convert("RGBA"))
    return picture if picture.mode == "RGB" else picture.convert("RGB")


def fit(width: float, height: float) -> float:
    if not math.isfinite(width * height) or width <= 0 or height <= 0:
        raise Failure("invalid page dimensions", 2)
    return min(1.0, math.sqrt(PIXELS / (width * height)))


def default_track(path: Path) -> Track:
    probe = ["ffprobe", "-v", "error", *GUARD, "-show_format", "-show_streams"]
    try:
        output = subprocess.run(
            [*probe, "-of", "json", f"file:{path}"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
        )
        info = Probe.model_validate_json(output.stdout)
    except FileNotFoundError:
        raise Failure("ffprobe is not installed") from None
    except (subprocess.CalledProcessError, ValidationError):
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


@contextmanager
def ffmpeg(
    args: list[str],
    *,
    stdin: IO[bytes] | int = subprocess.DEVNULL,
    stdout: int = subprocess.DEVNULL,
    stderr: int = subprocess.DEVNULL,
) -> Generator[subprocess.Popen[bytes]]:
    try:
        proc = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-v", "error", *args],
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )
    except FileNotFoundError:
        raise Failure("ffmpeg is not installed") from None
    with proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()


def encode_flac(path: Path, index: int, output: Path) -> int:
    # FFmpeg 4.4 loses partial FLAC frames when the source changes sample rate
    # or channel count. Feed the encoder a stream whose format never changes.
    mono = "-af aresample=async=1 -ac 1 -ar 16000 -c:a pcm_s16le -f s16le pipe:1"
    decode = [*GUARD, "-i", f"file:{path}", "-map", f"0:{index}", *mono.split()]
    pcm = "-f s16le -ar 16000 -ac 1 -i pipe:0"
    encode = [
        *pcm.split(),
        "-af",
        f"atrim=end_sample={MAX_MEDIA // 2 + 1}",
        "-f",
        "flac",
        "-fs",
        str(MAX_MEDIA + 1),
        f"file:{output}",
    ]
    with ffmpeg(decode, stdout=subprocess.PIPE) as decoder:
        assert decoder.stdout is not None
        with ffmpeg(encode, stdin=decoder.stdout, stderr=subprocess.PIPE) as encoder:
            decoder.stdout.close()
            assert encoder.stderr is not None
            # FFmpeg 4.4 can exit successfully after a failed final write.
            if error := encoder.stderr.readline():
                if b"No space left on device" in error:
                    raise Failure("not enough temporary disk space to encode audio")
                raise Failure("cannot write temporary FLAC audio")
            if encoder.wait():
                raise Failure("cannot encode the audio track")
        # A seekable output lets FFmpeg finalize the 36-bit sample count in STREAMINFO.
        size = output.stat().st_size
        with output.open("rb") as audio:
            header = audio.read(42)
        if len(header) < 42 or not header.startswith(b"fLaC"):
            raise Failure("invalid FLAC output from ffmpeg")
        samples = int.from_bytes(header[21:26]) & ((1 << 36) - 1)
        if size > MAX_MEDIA or samples * 2 > MAX_MEDIA:
            raise Failure("audio exceeds 1 GiB encoded or decoded", 2)
        if decoder.wait():
            raise Failure("cannot decode the audio track", 2)
        if not samples:
            raise Failure("the audio track has no samples", 2)
        return size


def audio_chunks(audio: IO[bytes], size: int) -> Iterator[bytes]:
    while size:
        try:
            chunk = audio.read(min(CHUNK, size))
        except OSError as exc:
            raise Failure(f"cannot read encoded audio: {exc}") from exc
        if not chunk:
            raise Failure("interrupted local audio read")
        size -= len(chunk)
        yield chunk

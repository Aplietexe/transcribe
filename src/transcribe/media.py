"""What kind of file it is, and the pictures and sound that the models get from it."""

import io
import math
import subprocess
import threading
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Self

import pillow_heif
import pypdfium2 as pdfium
from PIL import Image, ImageChops, ImageOps, UnidentifiedImageError

from . import Failure

IMAGES = (
    "AVIF",
    "BMP",
    "GIF",
    "HEIF",
    "JPEG",
    "JPEG2000",
    "PNG",
    "PPM",
    "TIFF",
    "WEBP",
)
pillow_heif.register_heif_opener()
Image.MAX_IMAGE_PIXELS = None  # A large scan is not an attack.
SHARP = 300 / 72  # 300 dots per inch
# Dots in a picture. The model reads fewer, so a poster or a large scan is sent with these.
LARGE = 2**25
PDFIUM_LOCK = threading.Lock()


@contextmanager
def readable(what: str = "the file") -> Generator[None]:
    try:
        yield
    except Exception as error:
        raise Failure(f"cannot read {what}: {error}", 2) from error


class Sheets:
    """One open PDF, rendering pages under a lock so callers can encode them in parallel."""

    def __init__(self, path: Path) -> None:
        with PDFIUM_LOCK:
            self.pdf = pdfium.PdfDocument(path)
            try:
                self.pdf.init_forms()
            except Exception:
                self.pdf.close()
                raise

    def render(self, page: int) -> Image.Image:
        with PDFIUM_LOCK, closing(self.pdf[page - 1]) as drawn:
            width, height = drawn.get_size()
            scale = min(SHARP, math.sqrt(LARGE / (width * height)))
            with closing(drawn.render(scale=scale)) as bitmap:
                picture = bitmap.to_pil()
                return picture if picture.mode == "RGB" else picture.convert("RGB")

    def close(self) -> None:
        with PDFIUM_LOCK:
            self.pdf.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@readable()
def identify(path: Path) -> dict:
    with path.open("rb") as file:
        if b"%PDF-" in file.read(1024):
            with PDFIUM_LOCK, pdfium.PdfDocument(path) as pdf:
                return {"kind": "pdf", "pages": len(pdf)}
    try:
        with Image.open(path, formats=IMAGES):
            return {"kind": "image"}
    except UnidentifiedImageError:
        return {"kind": "recording"}


def prepare(
    path: Path, kind: str, page: int | None, sheets: Sheets | None = None
) -> bytes | None:
    """A PNG picture or FLAC sound, or None for an empty page."""
    with readable(f"page {page}" if page else "the file"):
        if kind == "recording":
            return sound(path)
        if page:
            picture = sheets.render(page) if sheets else sheet(path, page)
        else:
            picture = photo(path)
    return encode(picture)


def encode(picture: Image.Image) -> bytes | None:
    if picture.mode == "L":
        if picture.getextrema() == (255, 255):
            return None
    else:
        r, g, b = picture.split()
        if (
            r.getextrema() == (255, 255)
            and g.getextrema() == (255, 255)
            and b.getextrema() == (255, 255)
        ):
            return None
        if (
            ImageChops.difference(r, g).getbbox() is None
            and ImageChops.difference(r, b).getbbox() is None
        ):
            picture = r
    png = io.BytesIO()
    picture.save(png, "PNG", compress_level=1)
    return png.getvalue()


def sheet(path: Path, page: int) -> Image.Image:
    with Sheets(path) as sheets:
        return sheets.render(page)


def photo(path: Path) -> Image.Image:
    # Given a path instead of a file, Pillow scrambles the rows of a turned TIFF.
    with path.open("rb") as file, Image.open(file, formats=IMAGES) as image:
        # A phone keeps previews behind its photo in one file. Pillow calls that MPO.
        if getattr(image, "n_frames", 1) > 1 and image.format != "MPO":
            raise ValueError("it holds several pictures, make a PDF of them")
        if image.mode.startswith(("I", "F")):
            raise ValueError(f"its colour format {image.mode} is unusual")
        picture = ImageOps.exif_transpose(image)
    if picture.has_transparency_data:
        paper = Image.new("RGBA", picture.size, "white")
        picture = Image.alpha_composite(paper, picture.convert("RGBA"))
    # A large scan is mostly black and white. It takes a third of the time without colours.
    picture = picture.convert("L" if picture.mode in ("1", "L") else "RGB")
    scale = math.sqrt(LARGE / (picture.width * picture.height))
    picture.thumbnail((picture.width * scale, picture.height * scale))  # Never larger.
    return picture


def sound(path: Path) -> bytes:
    """The default track, with silence where the recording has none, from second 0."""
    command = ["ffmpeg", "-v", "error", "-i", path, "-vn"]
    command += ["-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000"]
    command += ["-sample_fmt", "s16", "-f", "flac", "pipe:1"]
    done = subprocess.run(
        command, stdin=subprocess.DEVNULL, capture_output=True, check=False
    )
    if done.returncode:
        why = done.stderr.decode(errors="replace").strip().splitlines()[-1]
        raise ValueError(f"no PDF, no image, and as a recording FFmpeg says: {why}")
    return done.stdout

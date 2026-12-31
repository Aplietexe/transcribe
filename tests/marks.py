"""Files whose pages and sounds each carry a mark, and stand-in models that read the marks.

So a check can tell from the text alone what was really read, however it got there.
"""

import io
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

RATE = 16000
BEEP = 0.5
WHITE = 0xFFFFFF  # The mark of an empty page.
DAMAGED = 1  # The mark of a page in a PDF that no program can draw.


def page(number: int, size: tuple[int, int] = (40, 60)) -> Image.Image:
    return Image.new("RGB", size, tuple(number.to_bytes(3)))


def pdf(path: Path, numbers: list[int]) -> Path:
    first, *rest = [page(number) for number in numbers]
    # Without loss, because the colour is the mark.
    first.save(path, save_all=True, append_images=rest, resolution=72, quality=100)
    head, *pages = path.read_bytes().split(b"/Type /Page\n")
    for number, rest_of_page in zip(numbers, pages, strict=True):
        kind = b"/Type /None\n" if number == DAMAGED else b"/Type /Page\n"
        head += kind + rest_of_page
    path.write_bytes(head)
    return path


def read_page(png: bytes) -> dict:
    with Image.open(io.BytesIO(png)) as image:
        middle = image.convert("RGB").getpixel((image.width // 2, image.height // 2))
    assert isinstance(middle, tuple)
    return {"html": f"<p>mark {nearest(middle)}</p>"}


def recording(
    path: Path, beeps: list[tuple[float, int]], seconds: float, *options: str
) -> Path:
    """Silence with short beeps. FFmpeg's options choose the format and what else is in it."""
    clock = np.arange(int(seconds * RATE)) / RATE
    wave = np.zeros(len(clock))
    for start, pitch in beeps:
        heard = (clock >= start) & (clock < start + BEEP)
        wave[heard] = np.sin(2 * np.pi * pitch * clock[heard]) / 2
    raw = f"-f f32le -ar {RATE} -ac 1 -i pipe:0".split()
    ffmpeg(*raw, *options, path, given=wave.astype("<f4").tobytes())
    return path


def ffmpeg(*options: str | Path, given: bytes = b"") -> bytes:
    command = ["ffmpeg", "-v", "error", *options]
    return subprocess.run(
        command, input=given, stdout=subprocess.PIPE, check=True
    ).stdout


def read_sound(flac: bytes) -> dict:
    """One sentence for each beep, with its time and pitch."""
    plain = ffmpeg("-i", "pipe:0", "-f", "f32le", "pipe:1", given=flac)
    wave = np.frombuffer(plain, "<f4")
    step = RATE // 100
    pieces = wave[: len(wave) // step * step].reshape(-1, step)
    loud = np.abs(pieces).max(axis=1, initial=0) > 0.1
    edges = np.flatnonzero(np.diff(np.concatenate([[False], loud, [False]])))
    sentences = []
    for first, last in edges.reshape(-1, 2).tolist():
        beep = wave[first * step : last * step]
        pitch = np.abs(np.fft.rfft(beep)).argmax() * RATE / len(beep)
        times = {"start": first / 100, "end": last / 100}
        sentences.append(times | {"text": f" beep {round(pitch, -2):.0f}"})
    return {"sentences": sentences}


def read(unit: dict) -> dict:
    png = unit["data"].startswith(b"\x89PNG")
    return read_page(unit["data"]) if png else read_sound(unit["data"])


def nearest(colour: tuple[int, ...]) -> int:
    """Marks are multiples of 16 in each part, which survive a JPEG inside a PDF."""
    return int.from_bytes(bytes(min(255, round(part / 16) * 16) for part in colour))


def mark(number: int) -> int:
    """The number-th mark."""
    assert number < 4096
    return int.from_bytes(bytes(16 * (number >> shift & 15) for shift in (8, 4, 0)))

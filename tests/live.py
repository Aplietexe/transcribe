"""The installed program with the real models at Modal. This uses credit.

Everything is new in each run, so nothing is saved from the last one.
"""

import json
import os
import random
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from tests.marks import ffmpeg
from transcribe import RECOGNIZER
from transcribe.remote import Remote

pytestmark = pytest.mark.timeout(0)
VOICES = Path(__file__).with_name("voices")
WORDS = [
    "any",
    "bound",
    "chain",
    "dense",
    "every",
    "field",
    "given",
    "hence",
    "image",
    "joint",
    "kernel",
    "proof",
    "matrix",
    "null",
    "open",
    "prime",
    "quotient",
    "ring",
    "simple",
    "tensor",
    "unit",
    "vector",
    "where",
    "yield",
    "zero",
    "función",
    "límite",
    "espacio",
    "según",
    "teoría",
    "también",
    "número",
    "demostración",
    "raíz",
    "conjunto",
    "único",
    "análisis",
    "señal",
]


@pytest.fixture(params=Remote().profiles.items(), ids=str)
def run(request, tmp_path, monkeypatch):
    """An empty home that can use only one of the workspaces."""
    (tmp_path / ".modal.toml").symlink_to(Path.home() / ".modal.toml")
    name, profile = request.param
    file = tmp_path / ".config/transcribe/config.toml"
    file.parent.mkdir(parents=True)
    file.write_text(f'[[workspace]]\nname = "{name}"\nprofile = "{profile}"\n')
    program = shutil.which("transcribe")
    assert program
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def run(*arguments: str) -> str:
        return subprocess.check_output([program, *arguments], text=True)

    return run


def write_page(points: float) -> tuple[Image.Image, list[str]]:
    """A page of print at 300 dots per inch, and its words."""
    page = Image.new("RGB", (1800, 2400), "white")
    font = ImageFont.truetype("DejaVuSerif.ttf", points * 300 / 72)
    lines = [random.choices(WORDS, k=6) for _ in range(12)]
    text = "\n".join(map(" ".join, lines))
    ImageDraw.Draw(page).multiline_text((150, 150), text, "black", font, spacing=30)
    return page, [word for line in lines for word in line]


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


def test_pages(run):
    """Pages with small and large print, and an empty one."""
    pages = [write_page(points) for points in (6, 8, 10, 12, 7, 9)]
    pages.insert(3, (Image.new("RGB", (1800, 2400), "white"), []))
    first, *rest = [page for page, _ in pages]
    first.save("book.pdf", save_all=True, append_images=rest, resolution=300)
    records = [json.loads(line) for line in run("--jsonl", "book.pdf").splitlines()]
    assert [words(record["text"]) for record in records] == [said for _, said in pages]


@pytest.mark.parametrize(
    ("lang", "seconds", "said"),
    [
        ("en", 6.7, ["prime number", "even number"]),
        ("es", 4.8, ["función es continua", "valor máximo"]),
    ],
)
def test_recording(lang, seconds, said, run):
    """Somebody speaks twice, the first time after more than half a minute."""
    voice = VOICES / f"{lang}.opus"
    starts = [random.uniform(35, 60), random.uniform(80, 120)]
    late = [f"[{i}]adelay={start * 1000:.0f}[v{i}]" for i, start in enumerate(starts)]
    mix = ";".join([*late, "[v0][v1]amix=normalize=0"])
    ffmpeg("-i", voice, "-i", voice, "-filter_complex", mix, "-b:a", "48k", "talk.m4a")
    records = [json.loads(line) for line in run("--jsonl", "talk.m4a").splitlines()]
    text = " ".join(record["text"] for record in records)
    assert [text.count(part) for part in said] == [2, 2], text
    times = [record["start"] for record in records]
    assert times == sorted(times)
    for start in starts:
        assert any(abs(time - start) < 1 for time in times), (starts, times)
    # Nothing is made up where nobody speaks.
    spoken = [(start - 1, start + seconds + 1) for start in starts]
    for record in records:
        start, end = record["start"], record["end"]
        assert any(a < start <= end < b for a, b in spoken), record


def test_silence(run):
    ffmpeg("-f", "lavfi", "-i", "anoisesrc=d=90:a=0.001", "quiet.m4a")
    assert run("quiet.m4a") == ""


def test_killed(run, tmp_path):
    """The next command gets the text from the work that the first one began."""
    page, said = write_page(10)
    page.save("page.png")
    with subprocess.Popen(["transcribe", "page.png"], start_new_session=True) as first:
        saved = tmp_path / ".cache/transcribe" / RECOGNIZER

        def number() -> str:
            return "".join(call.read_text() for call in saved.glob("*/image.call"))

        while not (first_number := number()):
            assert first.poll() is None
            time.sleep(0.1)
        os.killpg(first.pid, signal.SIGKILL)
    assert words(run("page.png")) == said
    assert number() == first_number


def test_unreachable(run, monkeypatch):
    """Without Modal, saved text still comes out, and new work is for later."""
    Image.new("RGB", (900, 900), "white").save("white.png")
    write_page(10)[0].save("page.png")
    monkeypatch.setenv("MODAL_SERVER_URL", "http://127.0.0.1:9")
    assert run("white.png") == ""
    with pytest.raises(subprocess.CalledProcessError) as failed:
        run("page.png")
    assert failed.value.returncode == 75

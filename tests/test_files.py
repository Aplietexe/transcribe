"""What the models get from every kind of file: the right page or sound, upright and sharp."""

import io
import json
import random
from typing import NamedTuple

import numpy as np
import pillow_heif
import pytest
from PIL import Image

from tests import marks
from tests.modal_server import Call

pillow_heif.register_heif_opener()
CORNERS = ["top left", "top right", "bottom right", "bottom left"]  # Clockwise.
RED, WHITE = (240, 0, 0), (255, 255, 255)


def look(call: Call) -> dict:
    """A model that says which corner of the picture is marked, and how large it is."""
    with Image.open(io.BytesIO(call.unit["data"])) as image:
        w, h = image.size
        assert w * h < 178_956_970  # What Pillow opens, unless told otherwise.
        dots = np.asarray(image)
    left, right, top, bottom = w // 9, w * 8 // 9, h // 9, h * 8 // 9
    places = [(top, left), (top, right), (bottom, right), (bottom, left)]
    marked = [(255 - dots[place]).sum() > 90 for place in places]
    assert marked.count(True) == 1, marked
    return {"html": f"<p>{CORNERS[marked.index(True)]}, {w} by {h}</p>"}


@pytest.fixture
def looking(modal):
    modal.model = look


class Sheet(NamedTuple):
    size: tuple[float, float]  # In points, from a ticket to a poster.
    turned: int  # Degrees, clockwise.
    form: bool  # Whether only a form field draws on it.


def write_pdf(pages: list[Sheet]) -> bytes:
    """A PDF, byte by byte. Its pages can be turned, or drawn only by a form field."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [%s] >> >>", b""]
    kids, fields = [], []
    for page in pages:
        w, h = page.size
        draw = b"0.94 0 0 rg 0 0 %f %f re f" % (w / 3, h / 3)
        stream = b"<< %s /Length %d >> stream\n%s\nendstream"
        number = len(objects) + 1
        box = b"/MediaBox [0 0 %f %f] /Rotate %d" % (w, h, page.turned)
        kids.append(b"%d 0 R" % number)
        if page.form:
            fields.append(b"%d 0 R" % (number + 1))
            objects += [
                b"<< /Type /Page /Parent 2 0 R %s /Annots [%s] >>" % (box, fields[-1]),
                b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (f%d) /F 4 /P %s"
                b" /Rect [0 0 %f %f] /AP << /N %d 0 R >> >>"
                % (number, kids[-1], w / 3, h / 3, number + 2),
                stream
                % (
                    b"/Type /XObject /Subtype /Form /BBox [0 0 %f %f]" % (w / 3, h / 3),
                    len(draw),
                    draw,
                ),
            ]
        else:
            objects += [
                b"<< /Type /Page /Parent 2 0 R %s /Contents %d 0 R >>"
                % (box, number + 1),
                stream % (b"", len(draw), draw),
            ]
    objects[0] %= b" ".join(fields)
    count = len(pages)
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(kids), count)
    data, places = b"%PDF-1.7\n", []
    for number, body in enumerate(objects, 1):
        places.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % place for place in places)
    size = len(objects) + 1
    end = b"xref\n0 %d\n0000000000 65535 f \n%strailer\n<< /Size %d /Root 1 0 R >>\n"
    return data + end % (size, table, size) + b"startxref\n%d\n%%%%EOF" % len(data)


@pytest.mark.parametrize("seed", range(12))
def test_pdf(seed, looking, ask, tmp_path):
    chance = random.Random(seed)
    pages = [
        Sheet(
            size=(chance.uniform(150, 1000), chance.uniform(150, 1000)),
            turned=chance.choice([0, 90, 180, 270]),
            form=chance.random() < 0.3,
        )
        for _ in range(chance.randint(1, 6))
    ]
    if seed % 4 == 0:
        pages.append(Sheet(size=(7000, 9000), turned=90, form=False))
    file = tmp_path / "some.pdf"
    file.write_bytes(write_pdf(pages))
    code, text, why = ask(file)
    assert code == 0, why
    parts = text.split("## Page ")[1:]
    assert [part.split()[0] for part in parts] == [
        str(n) for n in range(1, len(pages) + 1)
    ]
    for page, part in zip(pages, parts, strict=True):
        # Page space starts at the bottom left. Turning goes clockwise.
        corner = CORNERS[(3 + page.turned // 90) % 4]
        assert corner in part
        w, h = (int(side) for side in part.split(", ")[1].split(" by "))
        wide, high = page.size
        if page.turned % 180:
            wide, high = high, wide
        assert w / h == pytest.approx(wide / high, rel=0.02)
        # 300 dots per inch, or at least as many dots as the model can read.
        assert w * h >= min(wide * high * (300 / 72) ** 2 * 0.98, 3072 * 2048)


# The formats that can say in EXIF how a phone or scanner was held.
TURNED = ["AVIF", "JPEG", "PNG", "TIFF", "WEBP"]


def photo(chance: random.Random, kind: str) -> tuple[Image.Image, dict]:
    size = chance.randint(60, 400), chance.randint(60, 400)
    image = Image.new("RGB", size, WHITE)
    image.paste(RED, (0, 0, size[0] // 3, size[1] // 3))
    modes = {"PNG": ["RGB", "RGBA", "P"], "TIFF": ["RGB", "L", "CMYK", "P"]}
    mode = chance.choice(modes.get(kind, ["RGB"]))
    options: dict = {"format": kind}
    if mode == "RGBA":
        # A screenshot with nothing where the paper would be.
        see = Image.new("L", size, 0)
        see.paste(255, (0, 0, size[0] // 3, size[1] // 3))
        image = Image.composite(image, Image.new("RGB", size, "black"), see)
        image.putalpha(see)
    elif mode != "RGB":
        image = image.convert(mode)
    if kind in TURNED and chance.random() < 0.8:
        # How a phone was held: the stored picture and what turns it upright.
        orientation, back = chance.choice(
            [
                (3, Image.Transpose.ROTATE_180),
                (6, Image.Transpose.ROTATE_90),
                (8, Image.Transpose.ROTATE_270),
            ]
        )
        image = image.transpose(back)
        about = Image.Exif()
        about[274] = orientation
        options["exif"] = about
    return image, options


@pytest.mark.parametrize("kind", [*TURNED, "BMP", "GIF", "HEIF", "JPEG2000", "PPM"])
def test_image(kind, looking, ask, tmp_path):
    for seed in range(15):
        image, options = photo(random.Random(seed), kind)
        file = tmp_path / f"{seed}"
        image.save(file, **options)
        code, text, why = ask(file)
        assert code == 0, why
        assert text.startswith("top left"), (seed, text)


def test_large_scan(looking, ask, tmp_path):
    drawing = Image.new("1", (14000, 13000), 1)
    drawing.paste(0, (0, 0, 4000, 4000))
    drawing.save(tmp_path / "drawing.png")
    code, text, why = ask(tmp_path / "drawing.png")
    assert code == 0, why
    w, h = (int(side) for side in text.split(", ")[1].split(" by "))
    assert w / h == pytest.approx(14 / 13, rel=0.01) and w * h > 3072 * 2048


RECORDINGS = {
    "talk.wav": "",
    "talk.mp3": "-ar 44100 -ac 2",
    "talk.m4a": "-ar 48000 -ac 2",
    "talk.ogg": "-c:a libopus",
    "talk.flac": "-ar 8000",
    "video.mp4": "-f lavfi -i testsrc=size=64x64:rate=5:duration=9 -c:v libx264 -c:a aac",
    "video.mkv": "-f lavfi -i testsrc=size=64x64:rate=5:duration=9 -c:v libx264 -c:a mp3",
    # A second language, louder and with more channels, that is not the default.
    "two.mkv": "-f lavfi -i sine=f=2500:d=9 -map 1 -map 0 -c:a aac -ac:a:0 6"
    " -disposition:a:0 0 -disposition:a:1 default",
}


# With some cameras, the sound starts later than the picture.
@pytest.mark.parametrize(
    ("name", "late"),
    [(name, 0) for name in RECORDINGS] + [("video.mp4", 3), ("video.mkv", 3)],
)
def test_recording(name, late, ask, tmp_path):
    chance = random.Random(name)
    starts = sorted(chance.sample(range(9), 3))
    beeps = [
        (s + 0.25 * chance.randint(0, 1), 100 * chance.randint(4, 24)) for s in starts
    ]
    file = marks.recording(tmp_path / name, beeps, 10, *RECORDINGS[name].split())
    if late:
        early, file = file, tmp_path / f"late-{name}"
        put = ["-i", early, "-itsoffset", str(late), "-i", early, "-map", "0:v", "-map"]
        marks.ffmpeg(*put, "1:a", "-c", "copy", file)
    code, text, why = ask(file, "--jsonl")
    assert code == 0, why
    heard = [json.loads(line) for line in text.splitlines()]
    assert [line["text"].strip() for line in heard] == [f"beep {p}" for _, p in beeps]
    for line, (start, _) in zip(heard, beeps, strict=True):
        assert line["start"] == pytest.approx(start + late, abs=0.08)


def test_silence(ask, tmp_path):
    assert ask(marks.recording(tmp_path / "quiet.m4a", [], 3)) == (0, "", "")


@pytest.mark.parametrize(
    "data", [b"", b"words", b"%PDF-1.7 broken", b"\x89PNG\r\n\x1a\n"]
)
def test_other_files(data, ask, tmp_path):
    (tmp_path / "file").write_bytes(data)
    assert ask(tmp_path / "file")[0] == 2


def test_wrong_options(ask, tmp_path):
    book = marks.pdf(tmp_path / "book.pdf", [16, 32, 48])
    talk = marks.recording(tmp_path / "talk.wav", [(1, 500)], 2)
    for file, options in [
        (talk, ["--pages", "1"]),
        (book, ["--lang", "es"]),
        (book, ["--pages", "4"]),
        (book, ["--pages", "0"]),
        (book, ["--pages", "3-2"]),
        (book, ["--pages", "1-3,2-99999999999999"]),
    ]:
        assert ask(file, *options)[0] == 2

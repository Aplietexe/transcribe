import io
import json
import math
import struct
import subprocess
import sys
import wave
import zlib
from array import array
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from transcribe.media import PIXELS, payload, prepare
from transcribe.model import Failure, Request

DIGEST = "f" * 64
RED, LIME, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)
PAGES = 12


def ffmpeg(*args: str | Path) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)], check=True
    )


def tone(path: Path, onset: float, rate: int = 48000, channels: int = 2) -> Path:
    samples = array("h", bytes(2 * channels * rate * 3))
    for i in range(int(onset * rate), int((onset + 0.3) * rate)):
        level = int(12000 * math.sin(2 * math.pi * 440 * i / rate))
        samples[i * channels : (i + 1) * channels] = array("h", [level] * channels)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())
    return path


def onsets(pcm: bytes) -> list[float]:
    samples = array("h", pcm)
    loud = [i for i, level in enumerate(samples) if abs(level) > 3000]
    starts = [i for n, i in enumerate(loud) if n == 0 or i - loud[n - 1] > 1600]
    return [i / 16000 for i in starts]


def decoded(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    assert image.format == "PNG"
    return image.convert("RGB")


def png_header(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        size, crc = len(data), zlib.crc32(kind + data)
        return struct.pack(">I", size) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 1, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b""))
        + chunk(b"IEND", b"")
    )


def near(image: Image.Image, xy: tuple[int, int], color: tuple[int, int, int]) -> bool:
    pixel = image.getpixel(xy)
    return isinstance(pixel, tuple) and all(
        abs(a - b) <= 8 for a, b in zip(pixel, color)
    )


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("inputs")
    sheets = [Image.new("RGB", (8, 8), (20 * n, 0, 0)) for n in range(PAGES)]
    sheets[0].save(root / "book", "PDF", save_all=True, append_images=sheets[1:])
    Image.new("RGB", (8, 8)).save(root / "photo", "PNG")
    (root / "broken").write_bytes(b"%PDF-1.7\nnot really a document")
    return root


def test_pdf_selects_every_page_by_default(inputs):
    request = prepare(inputs / "book", DIGEST, None, None, ("school",))
    assert (request.kind, request.digest, request.scope) == ("pdf", DIGEST, ("school",))
    assert request.pages == tuple(range(1, PAGES + 1))


def test_selected_pages_are_unique_and_in_document_order(inputs):
    request = prepare(inputs / "book", DIGEST, "9,2-4,3,12", None, None)
    assert request.pages == (2, 3, 4, 9, 12)


@pytest.mark.parametrize(
    "spec", ["", "0", "4-2", "1,,2", "2-", "-3", "x", "٣", " 2", "13", "1-13"]
)
def test_bad_page_ranges_are_input_errors(inputs, spec):
    with pytest.raises(Failure) as failure:
        prepare(inputs / "book", DIGEST, spec, None, None)
    assert failure.value.code == 2


ranges = st.lists(
    st.tuples(st.integers(1, PAGES), st.integers(0, PAGES)).map(
        lambda r: (r[0], min(PAGES, r[0] + r[1]))
    ),
    min_size=1,
)


@settings(deadline=None)
@given(ranges)
def test_any_range_list_selects_its_union(inputs, chosen):
    spec = ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in chosen)
    union = {page for a, b in chosen for page in range(a, b + 1)}
    assert prepare(inputs / "book", DIGEST, spec, None, None).pages == tuple(
        sorted(union)
    )


def test_image_is_one_unit(inputs):
    request = prepare(inputs / "photo", DIGEST, None, None, None)
    assert (request.kind, request.pages, request.lang) == ("image", (1,), "auto")


@pytest.mark.parametrize(
    ("name", "pages", "lang"),
    [
        ("photo", "1", None),
        ("photo", None, "es"),
        ("book", None, "en"),
        ("book", None, "auto"),
        ("book", None, "fr"),
        ("photo", None, "ES"),
        ("broken", None, None),
    ],
)
def test_incompatible_or_unreadable_inputs_are_refused(inputs, name, pages, lang):
    with pytest.raises(Failure) as failure:
        prepare(inputs / name, DIGEST, pages, lang, None)
    assert failure.value.code == 2


def test_pdf_pages_render_at_300_dpi_with_their_rotation(tmp_path):
    sheets = [
        Image.new("RGB", size, color)
        for size, color in [((144, 72), RED), ((72, 72), LIME), ((72, 144), BLUE)]
    ]
    sheets[0].save(
        tmp_path / "draft",
        "PDF",
        save_all=True,
        append_images=sheets[1:],
        resolution=72,
    )
    with pdfium.PdfDocument(tmp_path / "draft") as pdf:
        pdf[2].set_rotation(90)
        pdf.save(tmp_path / "book")
    request = prepare(tmp_path / "book", DIGEST, "3,1", None, None)
    assert request.pages == (1, 3)
    first, third = (
        decoded(payload(tmp_path / "book", request, n)) for n in request.pages
    )
    assert first.size == third.size == (600, 300)
    assert near(first, (300, 150), RED)
    assert near(third, (300, 150), BLUE)


@pytest.mark.timeout(300)
def test_huge_pdf_page_renders_within_the_pixel_budget(tmp_path):
    Image.new("RGB", (100, 100), LIME).save(tmp_path / "poster", "PDF", resolution=1)
    request = prepare(tmp_path / "poster", DIGEST, None, None, None)
    width, height = Image.open(
        io.BytesIO(payload(tmp_path / "poster", request, 1))
    ).size
    assert width == height and abs(width * height - PIXELS) <= 0.001 * PIXELS


def test_photo_is_turned_upright(tmp_path):
    stored = Image.new("RGB", (40, 20), BLUE)
    stored.paste(RED, (0, 0, 20, 20))
    exif = Image.Exif()
    exif[0x0112] = 6
    stored.save(tmp_path / "photo", "JPEG", exif=exif, quality=95)
    request = prepare(tmp_path / "photo", DIGEST, None, None, None)
    upright = decoded(payload(tmp_path / "photo", request, 1))
    assert upright.size == (20, 40)
    assert near(upright, (10, 5), RED) and near(upright, (10, 35), BLUE)


def test_transparency_becomes_white(tmp_path):
    sticker = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    sticker.paste((0, 0, 0, 255), (5, 0, 10, 10))
    sticker.save(tmp_path / "sticker", "PNG")
    request = prepare(tmp_path / "sticker", DIGEST, None, None, None)
    flat = decoded(payload(tmp_path / "sticker", request, 1))
    assert flat.getpixel((2, 5)) == (255, 255, 255)
    assert flat.getpixel((7, 5)) == (0, 0, 0)


def test_sixteen_bit_scan_keeps_its_gray_level(tmp_path):
    Image.new("I;16", (10, 10), 30000).save(tmp_path / "scan", "PNG")
    request = prepare(tmp_path / "scan", DIGEST, None, None, None)
    scan = decoded(payload(tmp_path / "scan", request, 1))
    assert near(scan, (5, 5), (117, 117, 117))


def test_phone_jpeg_with_a_gain_map_uses_the_primary_image(tmp_path):
    primary = Image.new("RGB", (40, 20), RED)
    primary.save(
        tmp_path / "hdr",
        "MPO",
        save_all=True,
        append_images=[Image.new("RGB", (10, 10), BLUE)],
    )
    request = prepare(tmp_path / "hdr", DIGEST, None, None, None)
    image = decoded(payload(tmp_path / "hdr", request, 1))
    assert image.size == (40, 20) and near(image, (20, 10), RED)


@pytest.mark.timeout(300)
def test_large_photo_is_scaled_into_the_pixel_budget(tmp_path):
    Image.new("L", (9000, 4000), 200).save(tmp_path / "panorama", "PNG")
    request = prepare(tmp_path / "panorama", DIGEST, None, None, None)
    width, height = Image.open(
        io.BytesIO(payload(tmp_path / "panorama", request, 1))
    ).size
    assert abs(width * height - PIXELS) <= 0.001 * PIXELS
    assert abs(width / height - 9 / 4) < 0.01


def test_multipage_tiff_and_oversized_images_are_refused(tmp_path):
    first = Image.new("RGB", (8, 8), RED)
    first.save(
        tmp_path / "fax",
        "TIFF",
        save_all=True,
        append_images=[Image.new("RGB", (8, 8), BLUE)],
    )
    (tmp_path / "bomb").write_bytes(png_header(20000, 20000))
    for name in ("fax", "bomb"):
        with pytest.raises(Failure) as failure:
            prepare(tmp_path / name, DIGEST, None, None, None)
        assert failure.value.code == 2


@pytest.fixture
def lecture(tmp_path) -> Path:
    path = tmp_path / "lecture"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=5:d=5",
        "-itsoffset",
        "2",
        "-i",
        tone(tmp_path / "other.wav", 0.5),
        "-itsoffset",
        "2",
        "-i",
        tone(tmp_path / "main.wav", 1.0),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-c:v",
        "ffv1",
        "-c:a",
        "flac",
        "-disposition:a:0",
        "0",
        "-disposition:a:1",
        "default",
        "-f",
        "matroska",
        path,
    )
    return path


def test_default_audio_track_is_extracted_with_its_offset(lecture):
    request = prepare(lecture, DIGEST, None, "es", None)
    assert (request.kind, request.lang) == ("speech", "es")
    assert (request.offset, request.duration) == (2.0, 3.0)
    pcm = payload(lecture, request, 1)
    assert len(pcm) == 3 * 16000 * 2
    assert onsets(pcm) == [pytest.approx(1.0, abs=0.005)]


def test_timestamp_gap_stays_on_the_source_timeline(tmp_path):
    gap = tmp_path / "gap"
    ffmpeg(
        "-i",
        tone(tmp_path / "a.wav", 0.5),
        "-i",
        tone(tmp_path / "b.wav", 1.0),
        "-filter_complex",
        "[0][1]concat=n=2:v=0:a=1,asetpts='if(gte(T,3),PTS+2/TB,PTS)'",
        "-c:a",
        "flac",
        "-f",
        "matroska",
        gap,
    )
    request = prepare(gap, DIGEST, None, None, None)
    found = onsets(payload(gap, request, 1))
    assert found == [pytest.approx(0.5, abs=0.005), pytest.approx(6.0, abs=0.005)]


@pytest.mark.parametrize(("codec", "container"), [("libopus", "ogg"), ("aac", "ipod")])
def test_voice_notes_decode_to_16_khz_mono(tmp_path, codec, container):
    note = tmp_path / "note"
    wav = tone(tmp_path / "t.wav", 1.0, 44100, 1)
    ffmpeg("-i", wav, "-c:a", codec, "-f", container, note)
    request = prepare(note, DIGEST, None, None, None)
    assert (request.kind, request.lang, request.offset) == ("speech", "auto", 0.0)
    assert onsets(payload(note, request, 1)) == [pytest.approx(1.0, abs=0.01)]


def test_media_without_audio_and_unknown_inputs_are_refused(tmp_path):
    silent = tmp_path / "silent"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=s=64x64:r=5:d=1",
        "-c:v",
        "ffv1",
        "-f",
        "matroska",
        silent,
    )
    (tmp_path / "notes").write_text("teorema de Bolzano\n")
    tone(tmp_path / "clip", 1.0)
    for name, pages in [("silent", None), ("notes", None), ("clip", "1")]:
        with pytest.raises(Failure) as failure:
            prepare(tmp_path / name, DIGEST, pages, None, None)
        assert failure.value.code == 2


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("script", "ffconcat version 1.0\nfile clip.wav\n"),
        (
            "list.m3u8",
            "#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3,\nclip.ts\n#EXT-X-ENDLIST\n",
        ),
    ],
)
def test_ffmpeg_does_not_follow_playlists(tmp_path, name, text):
    tone(tmp_path / "clip.wav", 1.0)
    ffmpeg(
        "-i",
        tmp_path / "clip.wav",
        "-c:a",
        "aac",
        "-f",
        "mpegts",
        tmp_path / "clip.ts",
    )
    (tmp_path / name).write_text(text)
    unguarded = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", tmp_path / name],
        capture_output=True,
        check=True,
    )
    assert [s["codec_type"] for s in json.loads(unguarded.stdout)["streams"]] == [
        "audio"
    ]
    with pytest.raises(Failure) as refused:
        prepare(tmp_path / name, DIGEST, None, None, None)
    assert refused.value.code == 2
    forged = Request(protocol=1, digest=DIGEST, kind="speech", pages=(1,))
    with pytest.raises(Failure):
        payload(tmp_path / name, forged, 1)


def test_path_that_looks_like_a_url_is_read_as_a_local_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    filename = "-option-like.wav" if sys.platform == "win32" else "http:example"
    tone(tmp_path / filename, 1.0)
    request = prepare(Path(filename), DIGEST, None, None, None)
    assert onsets(payload(Path(filename), request, 1)) == [
        pytest.approx(1.0, abs=0.005)
    ]


def test_png_with_embedded_pdf_magic_is_detected_as_image(tmp_path):
    from PIL.PngImagePlugin import PngInfo

    meta = PngInfo()
    meta.add_text("Comment", "%PDF-1.7 embedded in metadata")
    path = tmp_path / "photo_with_pdf_text"
    Image.new("RGB", (16, 16), RED).save(path, format="PNG", pnginfo=meta)
    assert b"%PDF-" in path.read_bytes()[:1024]
    req = prepare(path, DIGEST, None, None, None)
    assert req.kind == "image"
    assert near(decoded(payload(path, req, 1)), (8, 8), RED)


def test_cmyk_palette_la_float_tiff_and_extreme_aspect_images(tmp_path):
    # CMYK JPEG
    cmyk = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (20, 20), (0, 255, 255, 0)).save(cmyk, format="JPEG")
    req = prepare(cmyk, DIGEST, None, None, None)
    assert decoded(payload(cmyk, req, 1)).size == (20, 20)

    # Palette P with tRNS transparency
    pal = tmp_path / "pal.png"
    im_p = Image.new("P", (10, 10), 0)
    im_p.putpalette([0, 0, 0, 255, 0, 0] + [0] * (254 * 3))
    im_p.paste(1, (5, 0, 10, 10))
    im_p.save(pal, format="PNG", transparency=0)
    req_p = prepare(pal, DIGEST, None, None, None)
    flat_p = decoded(payload(pal, req_p, 1))
    assert flat_p.getpixel((2, 5)) == (255, 255, 255)
    assert flat_p.getpixel((7, 5)) == (255, 0, 0)

    # LA grayscale + alpha
    la = tmp_path / "la.png"
    im_la = Image.new("LA", (10, 10), (0, 0))
    im_la.paste((100, 255), (5, 0, 10, 10))
    im_la.save(la, format="PNG")
    flat_la = decoded(payload(la, prepare(la, DIGEST, None, None, None), 1))
    assert flat_la.getpixel((2, 5)) == (255, 255, 255)
    assert flat_la.getpixel((7, 5)) == (100, 100, 100)

    # 32-bit float grayscale TIFF in [0.0, 1.0] preserves mid-gray (not black!)
    ftiff = tmp_path / "float.tiff"
    Image.new("F", (10, 10), 0.5).save(ftiff, format="TIFF")
    flat_f = decoded(payload(ftiff, prepare(ftiff, DIGEST, None, None, None), 1))
    assert near(flat_f, (5, 5), (127, 127, 127))

    # Animated WebP refused
    anim = tmp_path / "anim.webp"
    Image.new("RGB", (8, 8), RED).save(
        anim,
        format="WEBP",
        save_all=True,
        append_images=[Image.new("RGB", (8, 8), BLUE)],
    )
    with pytest.raises(Failure) as err:
        prepare(anim, DIGEST, None, None, None)
    assert err.value.code == 2

    # Truncated PNG passes lazy header open in prepare(), fails decode cleanly with exit 2
    good_png = tmp_path / "good.png"
    Image.new("RGB", (64, 64), RED).save(good_png, format="PNG")
    raw_png = good_png.read_bytes()
    trunc = tmp_path / "trunc.png"
    trunc.write_bytes(raw_png[: len(raw_png) // 2])
    req_t = prepare(trunc, DIGEST, None, None, None)
    with pytest.raises(Failure) as err:
        payload(trunc, req_t, 1)
    assert err.value.code == 2


def test_select_and_fit_extreme_boundaries():
    from transcribe.media import fit, select

    with pytest.raises(Failure) as err:
        select(None, 0)
    assert err.value.code == 2
    with pytest.raises(Failure) as err:
        select(None, 100_001)
    assert err.value.code == 2
    with pytest.raises(Failure) as err:
        select("1-100001", 200_000)
    assert err.value.code == 2
    with pytest.raises(Failure) as err:
        select("1-60000,60001-100001", 200_000)
    assert err.value.code == 2
    assert len(select("1-100000", 100_000)) == 100_000

    for w, h in [(0, 10), (-1, 10), (float("nan"), 10), (float("inf"), 10)]:
        with pytest.raises(Failure) as err:
            fit(w, h)
        assert err.value.code == 2


def test_probe_na_values_containers_cover_art_and_missing_ffmpeg(tmp_path, monkeypatch):
    from transcribe.media import Probe

    # ffprobe N/A duration/start_time must parse cleanly as None
    parsed = Probe.model_validate_json(
        '{"format": {"start_time": "N/A", "duration": "N/A"}, '
        '"streams": [{"index": 0, "codec_type": "audio", "start_time": "N/A", "duration": "N/A"}]}'
    )
    assert parsed.format.duration is None and parsed.streams[0].start_time is None

    # MP3 with embedded cover art (stream 0 video, stream 1 audio) & WebM/Opus & MP4/AAC
    wav = tone(tmp_path / "src.wav", 1.0, 44100, 2)
    cover = tmp_path / "cover.png"
    Image.new("RGB", (16, 16), RED).save(cover, format="PNG")
    mp3 = tmp_path / "album.mp3"
    ffmpeg(
        "-i",
        wav,
        "-i",
        cover,
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-c:a",
        "libmp3lame",
        "-c:v",
        "mjpeg",
        "-disposition:v:0",
        "attached_pic",
        mp3,
    )
    req_mp3 = prepare(mp3, DIGEST, None, None, None)
    assert req_mp3.kind == "speech"
    assert onsets(payload(mp3, req_mp3, 1)) == [pytest.approx(1.0, abs=0.05)]

    webm = tmp_path / "meet.webm"
    ffmpeg("-i", wav, "-c:a", "libopus", "-f", "webm", webm)
    req_webm = prepare(webm, DIGEST, None, None, None)
    assert onsets(payload(webm, req_webm, 1)) == [pytest.approx(1.0, abs=0.02)]

    # Multi-audio container with NO default disposition picks first audio track
    no_def = tmp_path / "nodefault.mkv"
    ffmpeg(
        "-i",
        tone(tmp_path / "t1.wav", 0.5),
        "-i",
        tone(tmp_path / "t2.wav", 1.5),
        "-map",
        "0:a",
        "-map",
        "1:a",
        "-c:a",
        "flac",
        "-disposition:a:0",
        "0",
        "-disposition:a:1",
        "0",
        no_def,
    )
    req_nd = prepare(no_def, DIGEST, None, None, None)
    assert onsets(payload(no_def, req_nd, 1)) == [pytest.approx(0.5, abs=0.01)]

    # Missing ffprobe on isolated PATH -> exit 1 (tool not installed)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(Failure, match="not installed") as err:
        prepare(webm, DIGEST, None, None, None)
    assert err.value.code == 1


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(kind)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def test_pdf_is_white_fast_path_memoization_and_fallbacks(tmp_path, monkeypatch):
    import pypdfium2.raw as pdfium_c

    from transcribe import media

    # 1. Truly empty PDF page -> CountObjects==0 & AnnotCount==0 skips render completely
    empty_pdf = tmp_path / "empty.pdf"
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792).close()
    doc.save(empty_pdf)
    doc.close()

    render_calls = 0
    orig_render = pdfium.PdfPage.render

    def counting_render(self, *args, **kwargs):
        nonlocal render_calls
        render_calls += 1
        return orig_render(self, *args, **kwargs)

    monkeypatch.setattr(pdfium.PdfPage, "render", counting_render)

    req_empty = prepare(empty_pdf, DIGEST, None, None, None)
    assert media.is_white(empty_pdf, req_empty, 1) is True
    assert render_calls == 0

    # 2. Empty page with a colored annotation MUST fall back to render and return False
    annot_pdf = tmp_path / "annot.pdf"
    doc = pdfium.PdfDocument.new()
    pg = doc.new_page(612, 792)
    annot = pdfium_c.FPDFPage_CreateAnnot(pg.raw, pdfium_c.FPDF_ANNOT_SQUARE)
    pdfium_c.FPDFAnnot_SetRect(annot, pdfium_c.FS_RECTF(100, 100, 200, 200))
    pdfium_c.FPDFAnnot_SetColor(
        annot, pdfium_c.FPDFANNOT_COLORTYPE_InteriorColor, 255, 0, 0, 255
    )
    pdfium_c.FPDFPage_CloseAnnot(annot)
    pg.close()
    doc.save(annot_pdf)
    doc.close()

    req_annot = prepare(annot_pdf, DIGEST, None, None, None)
    assert media.is_white(annot_pdf, req_annot, 1) is False
    assert render_calls == 1

    # 3. Single dark mark at bottom-right corner on white page -> False
    dot_img = Image.new("RGB", (60, 60), "white")
    dot_img.putpixel((59, 59), (0, 0, 0))
    dot_pdf = tmp_path / "dot.pdf"
    dot_img.save(dot_pdf, "PDF", resolution=72)
    req_dot = prepare(dot_pdf, DIGEST, None, None, None)
    assert media.is_white(dot_pdf, req_dot, 1) is False

    # Single off-by-1 pixel (254, 255, 255) on lossless PNG -> False
    dot_png_img = Image.new("RGB", (60, 60), "white")
    dot_png_img.putpixel((59, 59), (254, 255, 255))
    dot_png = tmp_path / "dot.png"
    dot_png_img.save(dot_png, "PNG")
    req_dot_png = prepare(dot_png, DIGEST, None, None, None)
    assert media.is_white(dot_png, req_dot_png, 1) is False

    # 4. Source keeps one PdfDocument open and memoizes is_white from payload()
    mixed_pdf = tmp_path / "mixed.pdf"
    pages = [
        Image.new("RGB", (40, 40), RED),
        Image.new("RGB", (40, 40), "white"),
    ]
    pages[0].save(
        mixed_pdf, "PDF", save_all=True, append_images=pages[1:], resolution=72
    )
    open_calls = 0
    orig_open = media.open_pdf

    def counting_open(path: Path):
        nonlocal open_calls
        open_calls += 1
        return orig_open(path)

    monkeypatch.setattr(media, "open_pdf", counting_open)
    render_calls = 0
    with media.open_source(mixed_pdf) as src:
        req = src.prepare(DIGEST, None, None, None)
        assert len(src.payload(req, 1)) > 0
        assert len(src.payload(req, 2)) > 0
        assert render_calls == 2
        assert src.is_white(req, 1) is False
        assert src.is_white(req, 2) is True
        assert render_calls == 2  # zero re-renders after payload()!
        assert open_calls == 1  # single open_pdf for entire session!
    assert src._pdf is None


def test_rgb_png_passthrough_and_adversarial_fallbacks(tmp_path, monkeypatch):
    from transcribe import media

    # 1. Compliant RGB PNG (plain, with icc_profile, and with EXIF orientation 1) passes through verbatim
    plain = tmp_path / "plain.png"
    Image.new("RGB", (32, 24), RED).save(plain, "PNG", compress_level=1)
    req_plain = prepare(plain, DIGEST, None, None, None)
    assert payload(plain, req_plain, 1) == plain.read_bytes()

    icc = tmp_path / "icc.png"
    Image.new("RGB", (32, 24), BLUE).save(
        icc, "PNG", icc_profile=b"fake-icc-profile-bytes"
    )
    req_icc = prepare(icc, DIGEST, None, None, None)
    assert payload(icc, req_icc, 1) == icc.read_bytes()

    exif_id = Image.Exif()
    exif_id[0x0112] = 1
    orient1 = tmp_path / "orient1.png"
    Image.new("RGB", (32, 24), LIME).save(orient1, "PNG", exif=exif_id)
    req_o1 = prepare(orient1, DIGEST, None, None, None)
    assert payload(orient1, req_o1, 1) == orient1.read_bytes()

    # Source.is_white after passthrough payload still evaluates accurately
    white_png = tmp_path / "white.png"
    Image.new("RGB", (16, 16), "white").save(white_png, "PNG")
    with media.open_source(white_png) as src:
        req_w = src.prepare(DIGEST, None, None, None)
        assert src.payload(req_w, 1) == white_png.read_bytes()
        assert src.is_white(req_w, 1) is True
    with media.open_source(plain) as src:
        assert src.payload(req_plain, 1) == plain.read_bytes()
        assert src.is_white(req_plain, 1) is False

    # 2. Corrupt PNGs (truncated, bad IDAT CRC, IDAT-less, and valid-CRC corrupt IDATs) fail with exit 2
    good = tmp_path / "good_noise.png"
    Image.effect_noise((64, 64), 40).convert("RGB").save(good, "PNG")
    raw = good.read_bytes()
    bad_crc = bytearray(raw)
    bad_crc[len(bad_crc) // 2] ^= 0xFF
    ihdr16 = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0))
    iend = _png_chunk(b"IEND", b"")
    sig = b"\x89PNG\r\n\x1a\n"
    for name, blob in [
        ("trunc.png", raw[: len(raw) // 2]),
        ("bad_crc.png", bytes(bad_crc)),
        ("no_idat.png", sig + ihdr16 + iend),
        ("corrupt_zlib.png", sig + ihdr16 + _png_chunk(b"IDAT", b"not-zlib") + iend),
        ("empty_idat.png", sig + ihdr16 + _png_chunk(b"IDAT", b"") + iend),
        (
            "short_pixels.png",
            sig + ihdr16 + _png_chunk(b"IDAT", zlib.compress(b"\x00" * 10)) + iend,
        ),
        (
            "bad_filter.png",
            sig
            + ihdr16
            + _png_chunk(b"IDAT", zlib.compress((b"\x99" + b"\x00" * 48) * 16))
            + iend,
        ),
    ]:
        p = tmp_path / name
        p.write_bytes(blob)
        req_b = prepare(p, DIGEST, None, None, None)
        with pytest.raises(Failure) as err:
            payload(p, req_b, 1)
        assert err.value.code == 2

    # Missing IEND after valid IDAT does not passthrough raw bytes; emits valid PNG ending in IEND
    no_iend = tmp_path / "no_iend.png"
    no_iend.write_bytes(raw[:-12])
    out_no_iend = payload(no_iend, prepare(no_iend, DIGEST, None, None, None), 1)
    assert out_no_iend != no_iend.read_bytes() and out_no_iend.endswith(iend)
    assert decoded(out_no_iend).size == (64, 64)

    # 3. RGB PNG with tRNS transparent color key must NOT passthrough; becomes white
    trns = tmp_path / "trns.png"
    im_trns = Image.new("RGB", (10, 10), (0, 0, 0))
    im_trns.paste(RED, (5, 0, 10, 10))
    im_trns.save(trns, "PNG", transparency=(0, 0, 0))
    req_trns = prepare(trns, DIGEST, None, None, None)
    out_trns = payload(trns, req_trns, 1)
    assert out_trns != trns.read_bytes()
    flat = decoded(out_trns)
    assert flat.getpixel((2, 5)) == (255, 255, 255)
    assert flat.getpixel((7, 5)) == RED

    # 4. RGB PNG with pre-IDAT and post-IDAT EXIF orientation 6 must rotate upright
    rot = Image.new("RGB", (40, 20), BLUE)
    rot.paste(RED, (0, 0, 20, 20))
    exif_rot = Image.Exif()
    exif_rot[0x0112] = 6
    pre_exif = tmp_path / "pre_exif.png"
    rot.save(pre_exif, "PNG", exif=exif_rot)
    out_pre = payload(pre_exif, prepare(pre_exif, DIGEST, None, None, None), 1)
    assert out_pre != pre_exif.read_bytes()
    upright_pre = decoded(out_pre)
    assert upright_pre.size == (20, 40)
    assert (
        upright_pre.getpixel((10, 5)) == RED and upright_pre.getpixel((10, 35)) == BLUE
    )

    # Move eXIf chunk AFTER IDAT (right before IEND) to verify post-IDAT detection
    plain_rot = tmp_path / "plain_rot.png"
    rot.save(plain_rot, "PNG")
    plain_bytes = plain_rot.read_bytes()
    exif_bytes = exif_rot.tobytes()
    # Strip "Exif\x00\x00" header if present (PNG eXIf chunk carries raw TIFF header)
    tiff_exif = exif_bytes[6:] if exif_bytes.startswith(b"Exif\x00\x00") else exif_bytes
    post_exif = tmp_path / "post_exif.png"
    post_exif.write_bytes(
        plain_bytes[:-12] + _png_chunk(b"eXIf", tiff_exif) + plain_bytes[-12:]
    )
    out_post = payload(post_exif, prepare(post_exif, DIGEST, None, None, None), 1)
    assert out_post != post_exif.read_bytes()
    upright_post = decoded(out_post)
    assert upright_post.size == (20, 40)
    assert (
        upright_post.getpixel((10, 5)) == RED
        and upright_post.getpixel((10, 35)) == BLUE
    )

    # Pre-IDAT and post-IDAT XMP iTXt orientation 6 must also rotate upright (never passthrough)
    xmp_xml = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/>'
        b"</rdf:RDF></x:xmpmeta>"
    )
    itxt_xmp = _png_chunk(b"iTXt", b"XML:com.adobe.xmp\x00\x00\x00\x00\x00" + xmp_xml)
    for xmp_name, xmp_blob in [
        ("pre_xmp.png", plain_bytes[:33] + itxt_xmp + plain_bytes[33:]),
        ("post_xmp.png", plain_bytes[:-12] + itxt_xmp + plain_bytes[-12:]),
    ]:
        xp = tmp_path / xmp_name
        xp.write_bytes(xmp_blob)
        out_xmp = payload(xp, prepare(xp, DIGEST, None, None, None), 1)
        assert out_xmp != xmp_blob
        upright_xmp = decoded(out_xmp)
        assert upright_xmp.size == (20, 40)
        assert (
            upright_xmp.getpixel((10, 5)) == RED
            and upright_xmp.getpixel((10, 35)) == BLUE
        )

    # 5. 16-bit RGB PNG must NOT passthrough raw 16-bit bytes; normalizes to 8-bit RGB
    raw16 = b"\x00" + (b"\x80\x00\x40\x00\x20\x00" * 4)
    p16 = tmp_path / "rgb16.png"
    p16.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 1, 16, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(raw16))
        + _png_chunk(b"IEND", b"")
    )
    out16 = payload(p16, prepare(p16, DIGEST, None, None, None), 1)
    assert out16 != p16.read_bytes()
    assert out16[24] == 8 and decoded(out16).getpixel((0, 0)) == (128, 64, 32)

    # 6. Animated PNG (APNG) is refused by prepare()
    apng = tmp_path / "anim.png"
    Image.new("RGB", (8, 8), RED).save(
        apng,
        format="PNG",
        save_all=True,
        append_images=[Image.new("RGB", (8, 8), BLUE)],
    )
    with pytest.raises(Failure) as err:
        prepare(apng, DIGEST, None, None, None)
    assert err.value.code == 2

    # 7. Oversized RGB PNG (> PIXELS) must NOT passthrough and scales down
    big = tmp_path / "oversized_rgb.png"
    Image.new("RGB", (40, 20), RED).save(big, "PNG")
    monkeypatch.setattr(media, "PIXELS", 200)
    out_big = payload(big, prepare(big, DIGEST, None, None, None), 1)
    assert out_big != big.read_bytes()
    w, h = decoded(out_big).size
    assert w * h <= 210 and w < 40


def test_rgba_flatten_is_bit_exact_against_alpha_composite(tmp_path):
    from transcribe.media import load_image

    rgba = Image.new("RGBA", (256, 256))
    rgba.putdata(
        [(c, 255 - c, (c * 7) & 255, a) for a in range(256) for c in range(256)]
    )
    path = tmp_path / "gradient_rgba.png"
    rgba.save(path, "PNG", compress_level=1)
    expected = Image.alpha_composite(
        Image.new("RGBA", (256, 256), "white"), rgba
    ).convert("RGB")
    actual = load_image(path)
    assert actual.mode == "RGB"
    assert actual.tobytes() == expected.tobytes()


def test_wav_fast_path_single_probe_cap_and_fallbacks(tmp_path, monkeypatch):
    from transcribe import media

    # 1. Standard 16kHz mono s16le WAV: single ffprobe, zero ffmpeg, byte-exact match
    wav16 = tone(tmp_path / "fast.wav", 0.5, rate=16000, channels=1)
    ref_pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            f"file:{wav16}",
            "-map",
            "0:0",
            "-af",
            "aresample=async=1",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )

    commands: list[str] = []
    orig_run = media.run

    def tracking_run(command: list[str], failure: str) -> bytes:
        commands.append(command[0])
        return orig_run(command, failure)

    monkeypatch.setattr(media, "run", tracking_run)

    with media.open_source(wav16) as src:
        req = src.prepare(DIGEST, None, None, None)
        fast_pcm = src.payload(req, 1)
    assert commands == ["ffprobe"]
    assert fast_pcm == ref_pcm

    # 2. Non-16kHz and stereo WAVs fall back to FFmpeg with single ffprobe
    for name, rate, ch in [("48k_mono.wav", 48000, 1), ("16k_stereo.wav", 16000, 2)]:
        commands.clear()
        p = tone(tmp_path / name, 0.5, rate=rate, channels=ch)
        with media.open_source(p) as src:
            req_s = src.prepare(DIGEST, None, None, None)
            out_s = src.payload(req_s, 1)
        assert commands == ["ffprobe", "ffmpeg"]
        assert onsets(out_s) == [pytest.approx(0.5, abs=0.005)]

    # 3. Empty 0-frame 16kHz mono WAV falls back to FFmpeg -> exit 2 "no samples"
    empty_wav = tmp_path / "empty.wav"
    with wave.open(str(empty_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"")
    req_ew = prepare(empty_wav, DIGEST, None, None, None)
    with pytest.raises(Failure, match="no samples") as err:
        payload(empty_wav, req_ew, 1)
    assert err.value.code == 2

    # 4. Truncated 16kHz mono WAV falls back cleanly to FFmpeg
    trunc_wav = tmp_path / "trunc.wav"
    trunc_wav.write_bytes(wav16.read_bytes()[:200])
    commands.clear()
    with media.open_source(trunc_wav) as src:
        req_tw = src.prepare(DIGEST, None, None, None)
        pcm_tw = src.payload(req_tw, 1)
    assert commands == ["ffprobe", "ffmpeg"]
    assert len(pcm_tw) == 156

    # 5. Corrupt WAV header fails prepare() with exit 2
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(
        b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\xff\xff" + b"\x00" * 30
    )
    with pytest.raises(Failure) as err:
        prepare(corrupt, DIGEST, None, None, None)
    assert err.value.code == 2

    # 6. 1 GiB cap rejects genuinely oversized WAV immediately without invoking ffmpeg,
    #    while a truncated WAV claiming > MAX_MEDIA falls back cleanly to ffmpeg
    commands.clear()
    monkeypatch.setattr(media, "MAX_MEDIA", 1000)
    with media.open_source(wav16) as src:
        req_cap = src.prepare(DIGEST, None, None, None)
        with pytest.raises(Failure, match="1 GiB") as err:
            src.payload(req_cap, 1)
    assert err.value.code == 2
    assert commands == ["ffprobe"]

    commands.clear()
    with media.open_source(trunc_wav) as src:
        req_trunc_cap = src.prepare(DIGEST, None, None, None)
        pcm_trunc_cap = src.payload(req_trunc_cap, 1)
    assert commands == ["ffprobe", "ffmpeg"]
    assert len(pcm_trunc_cap) == 156


def test_lossless_pdf_png_encoding_bit_exact_and_stride_padding(tmp_path):
    from transcribe import media

    # Odd width (101x50) and varied RGB colors to verify lossless PNG + stride handling
    src_img = Image.effect_noise((101, 50), 40).convert("RGB")
    odd_pdf = tmp_path / "odd.pdf"
    src_img.save(odd_pdf, "PDF", resolution=72)
    req = prepare(odd_pdf, DIGEST, None, None, None)
    ref = media.render_page(odd_pdf, 1).convert("RGB")
    enc = payload(odd_pdf, req, 1)
    dec = decoded(enc)
    assert dec.size == ref.size
    assert dec.tobytes() == ref.tobytes()

    # Non-RGB fallback in media.png() still emits valid lossless PNG
    gray = Image.new("L", (12, 8), 123)
    dec_gray = Image.open(io.BytesIO(media.png(gray)))
    assert dec_gray.format == "PNG" and dec_gray.getpixel((6, 4)) == 123

    # Padded-stride _rgb_buffer_is_white ignores non-0xFF padding bytes
    width, height, stride = 5, 4, 16  # row_bytes = 15, 1 zero pad byte per row
    padded = bytearray(height * stride)
    for y in range(height):
        padded[y * stride : y * stride + width * 3] = b"\xff" * (width * 3)
        padded[y * stride + width * 3] = 0x00
    assert media._rgb_buffer_is_white(width, height, stride, memoryview(padded)) is True
    padded[(height - 1) * stride + width * 3 - 1] = 0xFE
    assert (
        media._rgb_buffer_is_white(width, height, stride, memoryview(padded)) is False
    )

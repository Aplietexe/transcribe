import errno
import io
import json
import math
import random
import struct
import subprocess
import sys
import wave
from array import array
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from PIL import Image
from PIL.TiffImagePlugin import TiffImageFile

from tests.fakes.audio import speech_flac
from transcribe import media
from transcribe.media import PIXELS, Media, prepare
from transcribe.model import Failure, Request
from transcribe.wire import receive, send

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


def decode_flac(data: bytes) -> bytes:
    assert data.startswith(b"fLaC")
    return subprocess.check_output(
        ["ffmpeg", "-v", "error", "-xerror", "-i", "pipe:0", "-f", "s16le", "pipe:1"],
        input=data,
    )


def onsets(audio: bytes) -> list[float]:
    samples = array("h", decode_flac(audio))
    loud = [i for i, level in enumerate(samples) if abs(level) > 3000]
    starts = [i for n, i in enumerate(loud) if n == 0 or i - loud[n - 1] > 1600]
    return [i / 16000 for i in starts]


def request_for(path, pages=None, lang=None, scope=None) -> Request:
    with prepare(path, DIGEST, pages, lang, scope) as source:
        return source.request


def payload(source: Media, page: int = 1) -> bytes:
    wire = io.BytesIO()
    with source.payload(page) as frame:
        send(wire, frame)
    wire.seek(0)
    data = receive(wire, media.MAX_MEDIA)
    assert wire.read() == b""
    return data


def load(path: Path, lang: str | None = None) -> tuple[Request, bytes]:
    with prepare(path, DIGEST, None, lang, None) as source:
        return source.request, payload(source)


def decoded(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "PNG"
        assert image.mode == "RGB"
        return image.copy()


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
    request = request_for(inputs / "book", scope=("school",))
    assert (request.kind, request.digest, request.scope) == ("pdf", DIGEST, ("school",))
    assert request.pages == tuple(range(1, PAGES + 1))


@pytest.mark.parametrize(
    "spec", ["", "0", "4-2", "1,,2", "2-", "-3", "x", "٣", " 2", "13", "1-13"]
)
def test_bad_page_ranges_are_input_errors(inputs, spec):
    with pytest.raises(Failure) as failure:
        request_for(inputs / "book", spec)
    assert failure.value.code == 2


ranges = st.lists(
    st.tuples(st.integers(1, PAGES), st.integers(0, PAGES)).map(
        lambda r: (r[0], min(PAGES, r[0] + r[1]))
    ),
    min_size=1,
)


@settings(deadline=None)
@given(ranges)
@example([(9, 9), (2, 4), (3, 3), (12, 12)])
def test_any_range_list_selects_its_union(inputs, chosen):
    spec = ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in chosen)
    union = {page for a, b in chosen for page in range(a, b + 1)}
    assert request_for(inputs / "book", spec).pages == tuple(sorted(union))


def test_image_is_one_unit(inputs):
    request = request_for(inputs / "photo")
    assert (request.kind, request.pages, request.lang) == ("image", (1,), "auto")


@pytest.mark.parametrize(
    ("name", "pages", "lang"),
    [
        ("photo", "1", None),
        ("photo", None, "es"),
        ("book", None, "en"),
        ("book", None, "auto"),
        ("broken", None, None),
    ],
)
def test_incompatible_or_unreadable_inputs_are_refused(inputs, name, pages, lang):
    with pytest.raises(Failure) as failure:
        request_for(inputs / name, pages, lang)
    assert failure.value.code == 2


@pytest.mark.parametrize("lang", ["fr", "ES"])
def test_unsupported_language_is_refused_for_audio(tmp_path, lang):
    path = tone(tmp_path / "clip.wav", 1.0)
    with pytest.raises(Failure, match="unsupported language") as err:
        request_for(path, lang=lang)
    assert err.value.code == 2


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
    with prepare(tmp_path / "book", DIGEST, "3,1", None, None) as source:
        assert source.request.pages == (1, 3)
        first, third = (decoded(payload(source, n)) for n in source.request.pages)
    assert first.size == third.size == (600, 300)
    assert near(first, (300, 150), RED)
    assert near(third, (300, 150), BLUE)


@pytest.mark.timeout(300)
def test_huge_pdf_page_renders_within_the_pixel_budget(tmp_path):
    Image.new("RGB", (100, 100), LIME).save(tmp_path / "poster", "PDF", resolution=1)
    width, height = Image.open(io.BytesIO(load(tmp_path / "poster")[1])).size
    assert width == height and abs(width * height - PIXELS) <= 0.001 * PIXELS


def test_photo_is_turned_upright(tmp_path):
    stored = Image.new("RGB", (40, 20), BLUE)
    stored.paste(RED, (0, 0, 20, 20))
    exif = Image.Exif()
    exif[0x0112] = 6
    stored.save(tmp_path / "photo", "JPEG", exif=exif, quality=95)
    upright = decoded(load(tmp_path / "photo")[1])
    assert upright.size == (20, 40)
    assert near(upright, (10, 5), RED) and near(upright, (10, 35), BLUE)


def test_transparency_becomes_white(tmp_path):
    sticker = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    sticker.paste((0, 0, 0, 255), (5, 0, 10, 10))
    sticker.save(tmp_path / "sticker", "PNG")
    flat = decoded(load(tmp_path / "sticker")[1])
    assert flat.getpixel((2, 5)) == (255, 255, 255)
    assert flat.getpixel((7, 5)) == (0, 0, 0)


@pytest.mark.parametrize("format", ["PNG", "TIFF"])
@pytest.mark.parametrize(("left", "gray"), [(30000, 117), (10000, 39)])
def test_sixteen_bit_scan_keeps_its_gray_level(tmp_path, format, left, gray):
    scan = Image.new("I;16", (2, 1))
    scan.putdata((left, 30000))
    scan.save(tmp_path / "scan", format)
    image = decoded(load(tmp_path / "scan")[1])
    assert image.getpixel((0, 0)) == (gray, gray, gray)
    assert image.getpixel((1, 0)) == (117, 117, 117)


def test_rotated_sixteen_bit_tiff_keeps_its_rows(tmp_path):
    path = tmp_path / "scan.tiff"
    scan = Image.new("I;16", (3, 2))
    scan.putdata((0, 30000, 65535) * 2)
    scan.save(path, tiffinfo={0x0112: 6})
    upright = decoded(load(path)[1])
    assert upright.size == (2, 3)
    assert upright.convert("L").tobytes() == bytes([0, 0, 117, 117, 255, 255])


@pytest.mark.parametrize(
    "tones",
    [
        (100_000, 550_000, 1_000_000),
        (-100_000, -50_000, 0),
        (2**31 - 3, 2**31 - 2, 2**31 - 1),
    ],
)
def test_integer_tiff_keeps_distinct_tones(tmp_path, tones):
    scan = Image.new("I", (3, 1))
    scan.putdata(tones)
    scan.save(tmp_path / "scan", "TIFF")
    image = decoded(load(tmp_path / "scan")[1])
    for x, gray in enumerate((0, 127, 255)):
        assert near(image, (x, 0), (gray, gray, gray))


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize(
    ("tones", "expected"),
    [
        ((0, 2**31 - 1, -1), (0, 127, 255)),
        ((65535,) * 3, (255,) * 3),
        ((-1,) * 3, (255,) * 3),
    ],
)
def test_unsigned_tiff_keeps_tone_order_and_blank_pages(
    tmp_path, monkeypatch, tones, expected, rotated
):
    path = tmp_path / "unsigned.tif"
    scan = Image.new("I", (30, 10))
    for i, tone in enumerate(tones):
        scan.paste(tone, (10 * i, 0, 10 * (i + 1), 10))
    if rotated:
        xmp = b'<tiff:Image xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/>'
        scan = scan.transpose(Image.Transpose.ROTATE_90)
        scan.save(path, tiffinfo={700: xmp})
    else:
        scan.save(path)
    # Pillow writes signed samples. Change only the TIFF SampleFormat tag.
    signed = struct.pack("<HHII", 339, 3, 1, 2)
    unsigned = struct.pack("<HHII", 339, 3, 1, 1)
    path.write_bytes(path.read_bytes().replace(signed, unsigned))
    monkeypatch.setattr(media, "PIXELS", 75)
    image = decoded(load(path)[1])
    assert image.size == (15, 5)
    for x, gray in zip((2, 7, 12), expected):
        assert image.getpixel((x, 2)) == (gray, gray, gray)


@pytest.mark.parametrize("width", [12, 24])
def test_shrinking_full_range_tiff_keeps_bright_edges(tmp_path, monkeypatch, width):
    scan = Image.new("I", (width, 1), -(2**31))
    scan.paste(2**31 - 1, (width // 2, 0, width, 1))
    scan.save(tmp_path / "scan", "TIFF")
    monkeypatch.setattr(media, "PIXELS", 6)
    row = decoded(load(tmp_path / "scan")[1]).convert("L").tobytes()
    assert row[:2] == b"\0\0" and row[-2:] == b"\xff\xff"


def test_shrinking_float_scan_keeps_mid_gray(tmp_path, monkeypatch):
    scan = Image.new("F", (20, 20), 0.5)
    scan.paste(1.0, (10, 0, 20, 20))
    scan.save(tmp_path / "scan", "TIFF")
    monkeypatch.setattr(media, "PIXELS", 100)
    image = decoded(load(tmp_path / "scan")[1])
    assert near(image, (0, 0), (127, 127, 127))
    assert image.getpixel((9, 0)) == (255, 255, 255)


@pytest.mark.parametrize(
    ("size", "expected"), [((500, 1), (100, 1)), ((1, 500), (1, 100))]
)
def test_thin_images_fit_the_pixel_budget(tmp_path, monkeypatch, size, expected):
    strip = tmp_path / "strip.png"
    Image.new("RGB", size, RED).save(strip)
    monkeypatch.setattr(media, "PIXELS", 100)
    assert decoded(load(strip)[1]).size == expected


@pytest.mark.parametrize("chunk", [b"", b"\0\0\0\x01IHDR\0", b"\0\0\0\rIHDR\0"])
def test_malformed_png_header_is_an_input_error(tmp_path, monkeypatch, chunk):
    path = tmp_path / "bad.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(Failure, match="image") as err:
        request_for(path)
    assert err.value.code == 2


def test_image_read_error_stays_a_filesystem_error(inputs, monkeypatch):
    def read_error(*args, **kwargs):
        raise OSError(errno.EIO, "disk read failed")

    monkeypatch.setattr(Image, "open", read_error)
    with pytest.raises(OSError) as err:
        request_for(inputs / "photo")
    assert err.value.errno == errno.EIO


def test_phone_jpeg_with_a_gain_map_uses_the_primary_image(tmp_path):
    primary = Image.new("RGB", (40, 20), RED)
    primary.save(
        tmp_path / "hdr",
        "MPO",
        save_all=True,
        append_images=[Image.new("RGB", (10, 10), BLUE)],
    )
    image = decoded(load(tmp_path / "hdr")[1])
    assert image.size == (40, 20) and near(image, (20, 10), RED)


@pytest.mark.timeout(300)
def test_large_photo_is_scaled_into_the_pixel_budget(tmp_path):
    Image.new("L", (9000, 4000), 200).save(
        tmp_path / "panorama", "PNG", compress_level=1
    )
    width, height = Image.open(io.BytesIO(load(tmp_path / "panorama")[1])).size
    assert 0.999 * PIXELS <= width * height <= PIXELS
    assert abs(width / height - 9 / 4) < 0.01


@pytest.mark.parametrize("format", ["TIFF", "WEBP"])
def test_multiframe_images_are_refused(tmp_path, format):
    path = tmp_path / "frames"
    Image.new("RGB", (8, 8), RED).save(
        path,
        format,
        save_all=True,
        append_images=[Image.new("RGB", (8, 8), BLUE)],
    )
    with pytest.raises(Failure, match="2 frames") as err:
        request_for(path)
    assert err.value.code == 2


@pytest.mark.parametrize("damage", ["missing-dimensions", "unsupported-compression"])
def test_tiff_with_broken_second_frame_is_an_input_error(tmp_path, damage):
    path = tmp_path / "fax.tiff"
    page = Image.new("L", (8, 8))
    page.save(path, save_all=True, append_images=[page])
    with TiffImageFile(path) as fax:
        fax.seek(1)
        offset = fax.tag_v2.offset
    raw = path.read_bytes()
    if damage == "missing-dimensions":
        path.write_bytes(raw[:offset] + bytes(6))
    else:
        plain = struct.pack("<HHII", 259, 3, 1, 1)
        jpeg2000 = struct.pack("<HHII", 259, 3, 1, 34712)
        path.write_bytes(raw[:offset] + raw[offset:].replace(plain, jpeg2000))
    with pytest.raises(Failure, match="cannot decode") as err:
        request_for(path)
    assert err.value.code == 2


def test_invalid_bigtiff_strip_offset_is_an_input_error(tmp_path):
    path = tmp_path / "scan.tiff"
    Image.new("L", (8, 8)).save(path, big_tiff=True)
    with TiffImageFile(path) as scan:
        tags = scan.tag_v2
        strip = struct.pack("<HHQQ", 273, tags.tagtype[273], 1, tags[273][0])
    invalid = struct.pack("<HHQQ", 273, 16, 1, 2**50)
    path.write_bytes(path.read_bytes().replace(strip, invalid))
    with pytest.raises(Failure) as err:
        load(path)
    assert err.value.code == 2


def test_image_exceeding_pillow_decode_limit_is_refused(inputs, monkeypatch):
    assert Image.MAX_IMAGE_PIXELS is not None
    assert 2 * Image.MAX_IMAGE_PIXELS < 20_000**2
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 30)
    with pytest.raises(Failure, match="too large") as err:
        request_for(inputs / "photo")
    assert err.value.code == 2


@pytest.mark.parametrize(
    ("offset", "second_disposition", "onset"),
    [
        pytest.param(2, "default", 1.0, id="delayed-video-second-default"),
        pytest.param(0, "0", 0.5, id="audio-only-no-default"),
    ],
)
def test_audio_track_selection_and_offset(tmp_path, offset, second_disposition, onset):
    path = tmp_path / "lecture"
    video = []
    if offset:
        video = [
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=5:d=5",
            "-map",
            "2:v",
            "-c:v",
            "ffv1",
        ]
    ffmpeg(
        "-itsoffset",
        str(offset),
        "-i",
        tone(tmp_path / "first.wav", 0.5),
        "-itsoffset",
        str(offset),
        "-i",
        tone(tmp_path / "second.wav", 1.0),
        *video,
        "-map",
        "0:a",
        "-map",
        "1:a",
        "-c:a",
        "flac",
        "-disposition:a:0",
        "0",
        "-disposition:a:1",
        second_disposition,
        "-f",
        "matroska",
        path,
    )
    request, flac_audio = load(path, "es")
    assert (request.kind, request.lang) == ("speech", "es")
    assert (request.offset, request.duration) == (offset, 3.0)
    pcm = decode_flac(flac_audio)
    assert len(pcm) == 3 * 16000 * 2
    assert len(flac_audio) < len(pcm)
    assert onsets(flac_audio) == [pytest.approx(onset, abs=0.005)]


def test_encoded_limit_still_applies_to_incompressible_audio(tmp_path, monkeypatch):
    pcm = random.Random(1).randbytes(32000)
    monkeypatch.setattr(media, "MAX_MEDIA", len(pcm))
    with pytest.raises(Failure, match="exceeds") as err:
        speech_flac(tmp_path, pcm)
    assert err.value.code == 2


def test_speech_flac_is_lossless_smaller_and_strips_metadata(tmp_path):
    wav = tone(tmp_path / "speech.wav", 1.0)
    mp3 = tmp_path / "tagged.mp3"
    ffmpeg(
        "-i",
        wav,
        "-metadata",
        "title=SECRET_TITLE",
        "-metadata",
        "artist=SECRET_ARTIST",
        mp3,
    )
    mono_mp3 = tmp_path / "mono.mp3"
    ffmpeg("-i", wav, "-ac", "1", "-ar", "44100", mono_mp3)
    joined = tmp_path / "joined.mp3"
    joined.write_bytes(mp3.read_bytes() + mono_mp3.read_bytes() + mp3.read_bytes())
    for source in (wav, mp3, joined):
        mono = ["-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
        expected = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(source),
                "-af",
                "aresample=async=1",
                *mono,
            ]
        )
        _, data = load(source)
        assert decode_flac(data) == expected
        assert len(data) * 2 < len(expected)
        assert b"SECRET_TITLE" not in data and b"SECRET_ARTIST" not in data


def test_zero_sample_audio_track_is_refused(tmp_path):
    empty = tmp_path / "empty.wav"
    with wave.open(str(empty), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"")
    with pytest.raises(Failure, match="no samples") as err:
        load(empty)
    assert err.value.code == 2


def test_audio_limit_is_inclusive_and_checked_before_transfer(tmp_path, monkeypatch):
    path = tone(tmp_path / "clip", 1.0, rate=16000, channels=1)
    with wave.open(str(path), "rb") as wav:
        expected = wav.readframes(wav.getnframes())
    monkeypatch.setattr(media, "CHUNK", 4096)
    with prepare(path, DIGEST, None, None, None) as source:
        monkeypatch.setattr(media, "MAX_MEDIA", len(expected))
        encoded = payload(source)
        assert len(encoded) < len(expected)
        assert decode_flac(encoded) == expected
        monkeypatch.setattr(media, "MAX_MEDIA", len(expected) - 1)
        with pytest.raises(Failure, match="exceeds") as err, source.payload(1):
            pytest.fail("oversized audio became available for transfer")
        assert err.value.code == 2
    assert list(tmp_path.iterdir()) == [path]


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
    _, data = load(gap)
    found = onsets(data)
    assert found == [pytest.approx(0.5, abs=0.005), pytest.approx(6.0, abs=0.005)]


@pytest.mark.parametrize(("codec", "container"), [("libopus", "ogg"), ("aac", "ipod")])
def test_voice_notes_decode_to_16_khz_mono(tmp_path, codec, container):
    note = tmp_path / "note"
    wav = tone(tmp_path / "t.wav", 1.0, 44100, 1)
    ffmpeg("-i", wav, "-c:a", codec, "-f", container, note)
    request, data = load(note)
    assert (request.kind, request.lang, request.offset) == ("speech", "auto", 0.0)
    assert onsets(data) == [pytest.approx(1.0, abs=0.01)]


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
            request_for(tmp_path / name, pages)
        assert failure.value.code == 2


@pytest.fixture(scope="module")
def playlist_media(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("playlist")
    tone(root / "clip.wav", 1.0)
    ffmpeg(
        "-i",
        root / "clip.wav",
        "-c:a",
        "aac",
        "-f",
        "mpegts",
        root / "clip.ts",
    )
    return root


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
def test_ffmpeg_does_not_follow_playlists(playlist_media, name, text):
    playlist = playlist_media / name
    playlist.write_text(text)
    unguarded = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", playlist],
        capture_output=True,
        check=True,
    )
    streams = json.loads(unguarded.stdout)["streams"]
    assert [s["codec_type"] for s in streams] == ["audio"]
    with pytest.raises(Failure) as refused:
        request_for(playlist)
    assert refused.value.code == 2
    with pytest.raises(
        Failure, match="cannot decode the audio track"
    ) as decode_refused:
        media.encode_flac(
            playlist, streams[0]["index"], playlist.parent / (name + ".flac")
        )
    assert decode_refused.value.code == 2


def test_path_that_looks_like_a_url_is_read_as_a_local_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    filename = "-option-like.wav" if sys.platform == "win32" else "http:example"
    tone(tmp_path / filename, 1.0)
    _, data = load(Path(filename))
    assert onsets(data) == [pytest.approx(1.0, abs=0.005)]


def test_png_with_embedded_pdf_magic_is_detected_as_image(tmp_path):
    from PIL.PngImagePlugin import PngInfo

    meta = PngInfo()
    meta.add_text("Comment", "%PDF-1.7 embedded in metadata")
    path = tmp_path / "photo_with_pdf_text"
    Image.new("RGB", (16, 16), RED).save(path, format="PNG", pnginfo=meta)
    assert b"%PDF-" in path.read_bytes()[:1024]
    req, data = load(path)
    assert req.kind == "image"
    assert near(decoded(data), (8, 8), RED)


def test_cmyk_palette_la_and_float_tiff_images(tmp_path):
    cmyk = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (20, 20), (0, 255, 255, 0)).save(cmyk, format="JPEG")
    _, data = load(cmyk)
    cmyk_out = decoded(data)
    assert cmyk_out.size == (20, 20) and near(cmyk_out, (10, 10), RED)

    pal = tmp_path / "pal.png"
    im_p = Image.new("P", (10, 10), 0)
    im_p.putpalette([0, 0, 0, 255, 0, 0] + [0] * (254 * 3))
    im_p.paste(1, (5, 0, 10, 10))
    im_p.save(pal, format="PNG", transparency=0)
    _, data = load(pal)
    flat_p = decoded(data)
    assert flat_p.getpixel((2, 5)) == (255, 255, 255)
    assert flat_p.getpixel((7, 5)) == (255, 0, 0)

    la = tmp_path / "la.png"
    im_la = Image.new("LA", (10, 10), (0, 0))
    im_la.paste((100, 255), (5, 0, 10, 10))
    im_la.save(la, format="PNG")
    flat_la = decoded(load(la)[1])
    assert flat_la.getpixel((2, 5)) == (255, 255, 255)
    assert flat_la.getpixel((7, 5)) == (100, 100, 100)

    ftiff = tmp_path / "float.tiff"
    Image.new("F", (10, 10), 0.5).save(ftiff, format="TIFF")
    flat_f = decoded(load(ftiff)[1])
    assert near(flat_f, (5, 5), (127, 127, 127))


@pytest.mark.parametrize("damage", ["truncated", "bad-compression-method"])
def test_damaged_png_opens_but_fails_during_pixel_decode(tmp_path, damage):
    good_png = tmp_path / "good.png"
    Image.new("RGB", (64, 64), RED).save(good_png, format="PNG")
    raw_png = good_png.read_bytes()
    damaged = tmp_path / "damaged.png"
    if damage == "truncated":
        damaged.write_bytes(raw_png[: len(raw_png) // 2])
    else:
        broken_text = b"\0\0\0\x03zTXtx\0\x01" + bytes(4)
        damaged.write_bytes(raw_png[:-12] + broken_text + raw_png[-12:])
    with (
        prepare(damaged, DIGEST, None, None, None) as source,
        pytest.raises(Failure) as err,
    ):
        payload(source)
    assert err.value.code == 2


def test_select_and_fit_extreme_boundaries():
    from transcribe.media import fit, select

    for spec, count in [
        (None, 0),
        (None, 100_001),
        ("1-100001", 200_000),
        ("1-60000,60001-100001", 200_000),
    ]:
        with pytest.raises(Failure) as err:
            select(spec, count)
        assert err.value.code == 2
    assert len(select("1-100000", 100_000)) == 100_000

    for w, h in [(0, 10), (-1, 10), (float("nan"), 10), (float("inf"), 10)]:
        with pytest.raises(Failure) as err:
            fit(w, h)
        assert err.value.code == 2


def test_probe_na_cover_art_webm_and_missing_ffprobe(tmp_path, monkeypatch):
    from transcribe.media import Probe

    parsed = Probe.model_validate_json(
        '{"format": {"start_time": "N/A", "duration": "N/A"}, '
        '"streams": [{"index": 0, "codec_type": "audio", "start_time": "N/A", "duration": "N/A"}]}'
    )
    assert parsed.format.duration is None and parsed.streams[0].start_time is None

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
    req_mp3, data = load(mp3)
    assert req_mp3.kind == "speech"
    assert onsets(data) == [pytest.approx(1.0, abs=0.05)]

    webm = tmp_path / "meet.webm"
    ffmpeg("-i", wav, "-c:a", "libopus", "-f", "webm", webm)
    _, data = load(webm)
    assert onsets(data) == [pytest.approx(1.0, abs=0.02)]

    monkeypatch.setenv("PATH", "")
    with pytest.raises(Failure, match="not installed") as err:
        request_for(webm)
    assert err.value.code == 1

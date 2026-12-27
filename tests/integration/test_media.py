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

from transcribe import media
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


def decode_flac(data: bytes) -> bytes:
    assert data.startswith(b"fLaC")
    done = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-err_detect",
            "+crccheck+explode",
            "-f",
            "flac",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=data,
        capture_output=True,
        check=True,
    )
    return done.stdout


def onsets(audio: bytes) -> list[float]:
    samples = array("h", decode_flac(audio))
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
    Image.new("L", (9000, 4000), 200).save(
        tmp_path / "panorama", "PNG", compress_level=1
    )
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
    flac_audio = payload(lecture, request, 1)
    assert flac_audio.startswith(b"fLaC")
    pcm = decode_flac(flac_audio)
    assert len(pcm) == 3 * 16000 * 2
    assert len(flac_audio) < len(pcm)
    assert onsets(flac_audio) == [pytest.approx(1.0, abs=0.005)]


def test_speech_limit_applies_to_decoded_samples(tmp_path, monkeypatch):
    path = tone(tmp_path / "clip.wav", 1.0, rate=16000, channels=1)
    request = prepare(path, DIGEST, None, None, None)
    size = 3 * 16000 * 2
    monkeypatch.setattr(media, "MAX_MEDIA", size, raising=False)
    assert len(payload(path, request, 1)) < size
    monkeypatch.setattr(media, "MAX_MEDIA", size - 2)
    with pytest.raises(Failure, match="exceeds") as err:
        payload(path, request, 1)
    assert err.value.code == 2


def test_speech_flac_is_lossless_smaller_and_strips_metadata(tmp_path):
    rate, channels, seconds = 48000, 2, 6
    samples = array("h", [0] * (rate * channels * seconds))
    for i in range(rate * seconds):
        t = i / rate
        if int(t * 2) % 2 == 0:
            env = 0.5 * (1 - math.cos(2 * math.pi * ((t * 2) % 1)))
            level = int(
                env
                * (
                    5000
                    * math.sin(
                        2 * math.pi * (150 + 40 * math.sin(2 * math.pi * 3 * t)) * t
                    )
                    + 2500 * math.sin(2 * math.pi * 450 * t)
                    + 1200 * math.sin(2 * math.pi * 1200 * t)
                )
            )
            samples[i * channels] = level
            samples[i * channels + 1] = level
    wav = tmp_path / "speech.wav"
    with wave.open(str(wav), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())

    mp3 = tmp_path / "tagged.mp3"
    ffmpeg(
        "-i",
        wav,
        "-metadata",
        "title=SECRET_TITLE",
        "-metadata",
        "artist=SECRET_ARTIST",
        "-c:a",
        "libmp3lame",
        mp3,
    )

    for source in (wav, mp3):
        raw_pcm = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                f"file:{source}",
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
            ],
            capture_output=True,
            check=True,
        ).stdout
        req = prepare(source, DIGEST, None, None, None)
        flac_audio = payload(source, req, 1)
        assert flac_audio.startswith(b"fLaC")
        assert decode_flac(flac_audio) == raw_pcm
        assert len(flac_audio) * 2 < len(raw_pcm)
        if source == mp3:
            assert b"SECRET_TITLE" not in flac_audio
            assert b"SECRET_ARTIST" not in flac_audio


def test_zero_sample_audio_track_and_empty_flac_checks_are_refused(tmp_path):
    from transcribe.media import has_flac_frames

    assert not has_flac_frames(b"")
    assert not has_flac_frames(b"fLaC")
    assert not has_flac_frames(b"fLaC\x00\x00\x00\x22" + b"\x00" * 10)

    empty = tmp_path / "empty.wav"
    with wave.open(str(empty), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"")
    req = prepare(empty, DIGEST, None, None, None)
    with pytest.raises(Failure, match="no samples") as err:
        payload(empty, req, 1)
    assert err.value.code == 2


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
    assert [s["codec_type"] for s in json.loads(unguarded.stdout)["streams"]] == [
        "audio"
    ]
    with pytest.raises(Failure) as refused:
        prepare(playlist, DIGEST, None, None, None)
    assert refused.value.code == 2
    forged = Request(protocol=1, digest=DIGEST, kind="speech", pages=(1,))
    with pytest.raises(Failure):
        payload(playlist, forged, 1)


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

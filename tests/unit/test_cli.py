import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from transcribe import cli, media
from transcribe.cli import (
    exchange,
    helper_command,
    main,
    send_file_to_host,
    send_to_host,
    snapshot,
)
from transcribe.config import Settings
from transcribe.model import Failure, Request
from transcribe.wire import (
    MAGIC,
    MAX_MEDIA,
    Hello,
    receive,
    receive_hello,
    send,
    send_hello,
)


def replies(*events: dict[object, object], with_hello: bool = True) -> io.BytesIO:
    incoming = io.BytesIO()
    if with_hello:
        send_hello(
            incoming,
            Hello(version="0.1.3", cache_root="/tmp/c", config_path="/tmp/cfg"),
        )
    for event in events:
        send(incoming, json.dumps(event).encode())
    incoming.seek(0)
    return incoming


class ChunkedReader(io.BytesIO):
    """Simulates an unbuffered pipe returning at most `step` bytes per read()."""

    def __init__(self, data: bytes, step: int = 1):
        super().__init__(data)
        self.step = step

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            return super().read()
        return super().read(min(size, self.step))


def test_payload_only_when_requested_and_ack_after_output(tmp_path, capsysbinary):
    path = tmp_path / "photo"
    Image.new("RGBA", (12, 20), "red").save(path, format="PNG")
    req = Request(protocol=1, digest="1" * 64, kind="image", pages=(1,))
    incoming = replies(
        {"kind": "need", "page": 1},
        {"page": 1, "result": {"width": 12, "height": 20, "html": "<p>á</p>"}},
    )
    output = io.BytesIO()
    exchange(req, path, False, incoming, output)
    output.seek(0)
    assert json.loads(receive(output))["kind"] == "image"
    with Image.open(io.BytesIO(receive(output))) as img:
        assert img.size == (12, 20) and img.getpixel((0, 0)) == (255, 0, 0)
    assert receive(output) == b"" and output.read() == b""
    captured = capsysbinary.readouterr()
    assert captured.out == "á\n".encode()
    assert b"preparing" in captured.err


def test_chunked_unbuffered_reads_reassemble_large_frames():
    payload = bytes(range(256)) * 512  # 128 KiB
    buf = io.BytesIO()
    send_hello(buf, Hello(version="0.1.3", cache_root="/c", config_path="/cfg"))
    send(buf, payload)
    reader = ChunkedReader(buf.getvalue(), step=7)
    hello = receive_hello(reader)
    assert hello.protocol == 1 and hello.version == "0.1.3"
    assert receive(reader) == payload


@pytest.mark.parametrize(
    "raw,snippet",
    [
        (
            "There is no distribution with the supplied name.\r\n".encode("utf-16-le"),
            "no distribution",
        ),
        (b"Welcome to Ubuntu 24.04\n", "Welcome to Ubuntu"),
        (b"", "closed before handshake"),
        (MAGIC + b"\x00\x00\x00\x16" + b'{"kind":"hello","p":2}', "protocol mismatch"),
    ],
)
def test_non_protocol_launcher_output_is_exit_75(raw: bytes, snippet: str):
    with pytest.raises(Failure, match=snippet) as err:
        receive_hello(io.BytesIO(raw))
    assert err.value.code == 75


@pytest.mark.parametrize(
    "event",
    [
        {"kind": "need", "page": 2},
        {"page": 2, "result": {"html": "wrong", "width": 1, "height": 1}},
        {"code": 75, "message": "unavailable"},
        {
            "page": 1,
            "result": {
                "language": "es",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hola", "words": []}],
            },
        },
    ],
)
def test_unselected_or_mismatched_result_never_leaves_client(
    tmp_path, event, capsysbinary
):
    req = Request(protocol=1, digest="2" * 64, kind="pdf", pages=(1,))
    outgoing = io.BytesIO()
    with pytest.raises(Failure) as err:
        exchange(req, tmp_path / "absent", True, replies(event), outgoing)
    assert err.value.code == event.get("code", 1)
    outgoing.seek(0)
    assert json.loads(receive(outgoing))["pages"] == [1]
    assert outgoing.read() == b"" and capsysbinary.readouterr().out == b""


def test_duplicate_need_for_same_page_is_rejected(tmp_path):
    path = tmp_path / "photo"
    Image.new("RGB", (8, 8), "blue").save(path, format="PNG")
    req = Request(protocol=1, digest="2" * 64, kind="image", pages=(1,))
    incoming = replies({"kind": "need", "page": 1}, {"kind": "need", "page": 1})
    with pytest.raises(Failure, match="unexpected request"):
        exchange(req, path, False, incoming, io.BytesIO())


def test_send_to_host_surfaces_queued_error_over_broken_pipe():
    class BrokenWriter(io.BytesIO):
        def write(self, b):
            raise BrokenPipeError

    queued = io.BytesIO()
    send(queued, json.dumps({"message": "policy denied", "code": 77}).encode())
    queued.seek(0)
    with pytest.raises(Failure, match="policy denied") as err:
        send_to_host(BrokenWriter(), b"abc", queued)
    assert err.value.code == 77

    with pytest.raises(Failure, match="closed its input") as err:
        send_to_host(BrokenWriter(), b"abc", io.BytesIO())
    assert err.value.code == 75


def test_client_handles_silence_without_contaminating_stdout(tmp_path, capsysbinary):
    req = Request(protocol=1, digest="3" * 64, kind="speech", pages=(1,))
    incoming = replies(
        {
            "page": 1,
            "result": {
                "language": None,
                "warnings": ["no speech detected"],
                "segments": [],
            },
        }
    )
    exchange(req, tmp_path / "absent", True, incoming, io.BytesIO())
    captured = capsysbinary.readouterr()
    assert captured.out == b"" and b"no speech detected" in captured.err


def test_snapshot_multichunk_and_empty(tmp_path):
    big = b"xyz12345" * (200_000)  # 1.6 MB (> 1 MiB chunk size)
    dest = tmp_path / "snap"
    digest = snapshot(io.BytesIO(big), dest)
    assert digest == hashlib.sha256(big).hexdigest()
    assert dest.read_bytes() == big
    with pytest.raises(Failure, match="empty") as err:
        snapshot(io.BytesIO(b""), tmp_path / "empty")
    assert err.value.code == 2


def test_helper_command_per_platform():
    local = Settings(host="local")
    assert helper_command(local, "linux") == [
        sys.executable,
        "-I",
        "-m",
        "transcribe.host",
    ]
    remote = Settings(host="wsl", wsl_distribution="Ubuntu-24.04")
    assert helper_command(remote, "win32") == [
        "wsl.exe",
        "--distribution",
        "Ubuntu-24.04",
        "--cd",
        "~",
        "--exec",
        ".local/bin/transcribe-host",
    ]
    mac_cmd = helper_command(remote, "darwin")
    assert mac_cmd[:4] == ["ssh", "-T", "-o", "BatchMode=yes"]
    assert mac_cmd[-2:] == ["wsl", "~/.local/bin/transcribe-host"]


@pytest.mark.parametrize("name", [".", "missing", "empty", "https://example.com/a.pdf"])
def test_reject_before_host(tmp_path, name, monkeypatch, capsys):
    cfg_dir = tmp_path / "cfg" / "transcribe"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.toml").write_text('host = "wsl"\n', encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.chdir(tmp_path)
    Path("empty").touch()
    monkeypatch.setattr(sys, "argv", ["transcribe", name])
    assert main() == 2
    captured = capsys.readouterr()
    assert not captured.out and captured.err


def test_cli_flags_version_and_mutual_exclusion(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["transcribe", "--version"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 0 and "transcribe" in capsys.readouterr().out

    monkeypatch.setattr(
        sys, "argv", ["transcribe", "--pages", "1", "--lang", "es", "x"]
    )
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 2

    monkeypatch.setattr(sys, "argv", ["transcribe", "--pag", "1", "x"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 2


def test_pdfium_document_reused_and_closed_across_multipage_exchange(
    tmp_path, monkeypatch, capsysbinary
):
    pdf_path = tmp_path / "three.pdf"
    sheets = [Image.new("RGB", (32, 24), color) for color in ("red", "white", "blue")]
    sheets[0].save(pdf_path, "PDF", save_all=True, append_images=sheets[1:])
    opened = []
    real_open = media.open_pdf

    def tracked_open(path: Path, *, forms: bool = False):
        doc = real_open(path, forms=forms)
        opened.append((doc, forms))
        return doc

    monkeypatch.setattr(media, "open_pdf", tracked_open)
    req = Request(protocol=1, digest="4" * 64, kind="pdf", pages=(1, 2, 3))
    incoming = replies(
        {"kind": "need", "page": 1},
        {"kind": "need", "page": 2},
        {"kind": "need", "page": 3},
        {"page": 1, "result": {"width": 32, "height": 24, "html": "<p>one</p>"}},
        {
            "page": 2,
            "result": {
                "width": 32,
                "height": 24,
                "html": '<div data-label="Image"><img alt="Blank"/>Blank</div>',
            },
        },
        {"page": 3, "result": {"width": 32, "height": 24, "html": "<p>three</p>"}},
    )
    outgoing = io.BytesIO()
    exchange(req, pdf_path, False, incoming, outgoing)
    assert len(opened) == 1
    assert opened[0][1] is True
    assert opened[0][0].raw is None

    outgoing.seek(0)
    assert json.loads(receive(outgoing))["pages"] == [1, 2, 3]
    for expected in ((255, 0, 0), (255, 255, 255), (0, 0, 255)):
        with Image.open(io.BytesIO(receive(outgoing))) as rendered:
            pixel = rendered.getpixel((10, 10))
            assert isinstance(pixel, tuple)
            assert all(abs(a - b) <= 8 for a, b in zip(pixel, expected))
    for _ in range(3):
        assert receive(outgoing) == b""
    assert outgoing.read() == b""
    out_text = capsysbinary.readouterr().out.decode()
    assert "one" in out_text and "three" in out_text and "Blank" not in out_text

    # Deterministic close even when exchange fails mid-document
    failing = replies(
        {"kind": "need", "page": 1},
        {"code": 75, "message": "temporary error"},
    )
    with pytest.raises(Failure, match="temporary error") as err:
        exchange(req, pdf_path, False, failing, io.BytesIO())
    assert err.value.code == 75
    assert len(opened) == 2
    assert opened[1][0].raw is None


def test_snapshot_cow_success_and_fallback_preserve_toctou(tmp_path, monkeypatch):
    original = b"toctou-payload-" * 200
    expected = hashlib.sha256(original).hexdigest()
    src = tmp_path / "source.bin"

    # 1. Fallback path (no CoW)
    src.write_bytes(original)
    monkeypatch.setattr(cli, "_try_clonefile", lambda _fd, _p: False)
    monkeypatch.setattr(cli, "_try_ficlone", lambda _s, _d: False)
    snap_fallback = tmp_path / "snap-fallback"
    with src.open("rb") as handle:
        digest = snapshot(handle, snap_fallback)
    src.write_bytes(b"mutated-after-fallback")
    assert digest == expected and snap_fallback.read_bytes() == original

    # 2. Simulated Linux FICLONE CoW success (mutates source before hashing clone)
    src.write_bytes(original)

    def fake_ficlone(_src_fd: int, dst_fd: int) -> bool:
        os.write(dst_fd, original)
        src.write_bytes(b"mutated-after-ficlone")
        return True

    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(cli, "_try_ficlone", fake_ficlone)
    snap_ficlone = tmp_path / "snap-ficlone"
    with src.open("rb") as handle:
        digest = snapshot(handle, snap_ficlone)
    assert digest == expected and snap_ficlone.read_bytes() == original

    empty_src = tmp_path / "empty.bin"
    empty_src.write_bytes(b"")
    monkeypatch.setattr(cli, "_try_ficlone", lambda _s, _d: True)
    with empty_src.open("rb") as handle, pytest.raises(Failure, match="empty") as err:
        snapshot(handle, tmp_path / "snap-ficlone-empty")
    assert err.value.code == 2

    # 3. Simulated macOS clonefile CoW success (mutates source before hashing clone)
    src.write_bytes(original)

    def fake_clonefile(_src_fd: int, dest: Path) -> bool:
        dest.write_bytes(original)
        src.write_bytes(b"mutated-after-clonefile")
        return True

    monkeypatch.setattr(cli, "_try_clonefile", fake_clonefile)
    snap_clone = tmp_path / "snap-clonefile"
    with src.open("rb") as handle:
        digest = snapshot(handle, snap_clone)
    assert digest == expected and snap_clone.read_bytes() == original

    def fake_empty_clone(_src_fd: int, dest: Path) -> bool:
        dest.write_bytes(b"")
        return True

    monkeypatch.setattr(cli, "_try_clonefile", fake_empty_clone)
    with empty_src.open("rb") as handle, pytest.raises(Failure, match="empty") as err:
        snapshot(handle, tmp_path / "snap-clonefile-empty")
    assert err.value.code == 2


def test_send_file_to_host_streams_frame_and_surfaces_errors(tmp_path):
    raw = b"abcdef01" * 200_000  # 1.6 MB (> 1 MiB stream chunk)
    payload_file = tmp_path / "audio.pcm"
    payload_file.write_bytes(raw)
    out = io.BytesIO()
    send_file_to_host(out, payload_file, len(raw))
    out.seek(0)
    assert receive(out) == raw and out.read() == b""

    class BrokenWriter(io.BytesIO):
        def write(self, b):
            raise BrokenPipeError

    queued = io.BytesIO()
    send(queued, json.dumps({"message": "policy denied", "code": 77}).encode())
    queued.seek(0)
    with pytest.raises(Failure, match="policy denied") as err:
        send_file_to_host(BrokenWriter(), payload_file, len(raw), queued)
    assert err.value.code == 77

    for bad_size in (0, MAX_MEDIA + 1):
        with pytest.raises(Failure, match="exceeds 1 GiB") as err:
            send_file_to_host(io.BytesIO(), payload_file, bad_size)
        assert err.value.code == 2


def test_lazy_imports_skip_pdfium_bs4_and_markdownify():
    check = (
        "import sys, transcribe.cli\n"
        "mods = ('transcribe.media', 'transcribe.render', 'pypdfium2', 'PIL', 'bs4', 'markdownify')\n"
        "for mod in mods:\n"
        "    assert mod not in sys.modules, f'eagerly imported {mod}'\n"
        "import transcribe.media\n"
        "assert 'pypdfium2' not in sys.modules, 'media eagerly imported pypdfium2'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", check],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_exchange_streams_speech_via_temp_file_with_track_index(
    tmp_path, monkeypatch, capsysbinary
):
    seen: list[tuple[int | None, Path]] = []

    def fake_pcm_file(
        _path: Path,
        dest: Path,
        *,
        track_index: int | None = None,
        limit: int = MAX_MEDIA,
    ) -> int:
        assert limit == MAX_MEDIA
        seen.append((track_index, dest))
        dest.write_bytes(b"\x01\x02" * 64)
        return 128

    monkeypatch.setattr(media, "pcm_file", fake_pcm_file)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    req = Request(protocol=1, digest="5" * 64, kind="speech", pages=(1,), duration=2.0)
    incoming = replies(
        {"kind": "need", "page": 1},
        {
            "page": 1,
            "result": {
                "language": "en",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hello", "words": []}],
            },
        },
    )
    outgoing = io.BytesIO()
    exchange(
        req,
        tmp_path / "audio.mkv",
        False,
        incoming,
        outgoing,
        track_index=2,
        work_dir=work_dir,
    )
    assert len(seen) == 1 and seen[0][0] == 2
    assert seen[0][1].is_relative_to(work_dir)
    assert not seen[0][1].exists()
    outgoing.seek(0)
    assert json.loads(receive(outgoing))["kind"] == "speech"
    assert receive(outgoing) == b"\x01\x02" * 64
    assert receive(outgoing) == b"" and outgoing.read() == b""
    assert capsysbinary.readouterr().out == b"[00:00:00] hello\n"

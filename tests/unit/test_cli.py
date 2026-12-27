import hashlib
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from transcribe.cli import exchange, helper_command, main, send_to_host, snapshot
from transcribe.config import Settings
from transcribe.model import Failure, Request
from transcribe.wire import (
    MAGIC,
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


def test_exchange_with_source_memoizes_is_white_on_picture_only_pdf(
    tmp_path, capsysbinary, monkeypatch
):
    import pypdfium2 as pdfium

    from transcribe import media

    pdf_path = tmp_path / "two.pdf"
    pages = [Image.new("RGB", (32, 32), "red"), Image.new("RGB", (32, 32), "white")]
    pages[0].save(pdf_path, "PDF", save_all=True, append_images=pages[1:])

    render_calls = 0
    orig_render = pdfium.PdfPage.render

    def counting_render(self, *args, **kwargs):
        nonlocal render_calls
        render_calls += 1
        return orig_render(self, *args, **kwargs)

    monkeypatch.setattr(pdfium.PdfPage, "render", counting_render)

    pic = '<div data-label="Image"><img alt="Blank"/>A blank white page</div>'
    incoming = replies(
        {"kind": "need", "page": 1},
        {"page": 1, "result": {"width": 32, "height": 32, "html": pic}},
        {"kind": "need", "page": 2},
        {"page": 2, "result": {"width": 32, "height": 32, "html": pic}},
    )
    output = io.BytesIO()
    with media.open_source(pdf_path) as src:
        req = src.prepare("4" * 64, None, None, None)
        exchange(req, pdf_path, False, incoming, output, source=src)
    assert render_calls == 2  # rendered once per page in payload(), zero re-renders!
    text = capsysbinary.readouterr().out.decode()
    left, right = text.split("## Page 2")
    assert "blank white page" in left and not right.strip()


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

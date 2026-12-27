import argparse
import hashlib
import io
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest
from PIL import Image

from tests.wire_helpers import hello_frame
from transcribe.cli import (
    exchange,
    helper_command,
    main,
    send_to_host,
    snapshot,
    transcribe,
)
from transcribe.config import Settings
from transcribe.media import Media, prepare
from transcribe.model import Failure, Request
from transcribe.wire import Hello, receive, receive_hello, send, send_hello


def replies(*events: dict[object, object]) -> io.BytesIO:
    incoming = io.BytesIO()
    incoming.write(hello_frame())
    for event in events:
        send(incoming, json.dumps(event).encode())
    incoming.seek(0)
    return incoming


class ChunkedReader(io.BytesIO):
    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            return super().read()
        return super().read(min(size, 3))


def test_payload_only_when_requested_and_ack_after_output(tmp_path, capsysbinary):
    path = tmp_path / "photo"
    Image.new("RGBA", (12, 20), "red").save(path, format="PNG")
    req = Request(protocol=1, digest="1" * 64, kind="image", pages=(1,))
    incoming = replies(
        {"kind": "need", "page": 1},
        {"page": 1, "result": {"width": 12, "height": 20, "html": "<p>á</p>"}},
    )
    output = io.BytesIO()
    exchange(Media(req, path), False, incoming, output)
    output.seek(0)
    request = json.loads(receive(output))
    assert request["kind"] == "image"
    assert "audio_format" not in request
    with Image.open(io.BytesIO(receive(output))) as img:
        assert img.size == (12, 20) and img.getpixel((0, 0)) == (255, 0, 0)
    assert receive(output) == b"" and output.read() == b""
    captured = capsysbinary.readouterr()
    assert captured.out == "á\n".encode()
    assert b"preparing" in captured.err


def test_failed_stdout_flush_leaves_page_unacknowledged(tmp_path, monkeypatch):
    req = Request(protocol=1, digest="1" * 64, kind="image", pages=(1,))
    incoming = replies({"page": 1, "result": {"width": 1, "height": 1, "html": "ok"}})
    outgoing = io.BytesIO()

    def broken_pipe():
        raise BrokenPipeError

    with monkeypatch.context() as patch:
        patch.setattr(sys.stdout.buffer, "flush", broken_pipe)
        with pytest.raises(BrokenPipeError):
            exchange(Media(req, tmp_path / "absent"), False, incoming, outgoing)
    outgoing.seek(0)
    assert json.loads(receive(outgoing))["pages"] == [1]
    assert outgoing.read() == b""


def test_picture_only_pdf_checks_cached_and_requested_pages(tmp_path, capsysbinary):
    path = tmp_path / "book"
    blank = Image.new("RGB", (32, 24), "white")
    blue = Image.new("RGB", blank.size, "blue")
    blank.save(path, "PDF", save_all=True, append_images=[blue])
    result = {
        "width": 32,
        "height": 24,
        "html": '<div data-label="Image"><img alt="Sketch"/></div>',
    }
    incoming = replies(
        {"kind": "need", "page": 2},
        {"page": 1, "result": result},
        {"page": 2, "result": result},
    )
    output = io.BytesIO()
    with prepare(path, "1" * 64, None, None, None) as source:
        exchange(source, True, incoming, output)
    records = [json.loads(line) for line in capsysbinary.readouterr().out.splitlines()]
    assert [record["text"] for record in records] == ["", "> [Picture: Sketch]"]
    output.seek(0)
    assert json.loads(receive(output))["pages"] == [1, 2]
    with Image.open(io.BytesIO(receive(output))) as page:
        pixel = page.getpixel((10, 10))
        assert isinstance(pixel, tuple) and pixel[0] < 15 and pixel[2] > 240
    assert receive(output) == receive(output) == output.read() == b""


@pytest.mark.parametrize("buffered", [False, True])
def test_short_reads_reassemble_greeting_and_large_frame(buffered):
    payload = bytes(range(256)) * 512  # 128 KiB
    buf = io.BytesIO()
    send_hello(buf, Hello(version="0.1.4", cache_root="/c", config_path="/cfg"))
    greeting = buf.getvalue()
    assert greeting[:4] == b"TR01"
    assert int.from_bytes(greeting[4:8], "big") == len(greeting) - 8
    send(buf, payload)
    buf.seek(0)
    reader = io.BufferedReader(buf, 2) if buffered else ChunkedReader(buf.getvalue())
    hello = receive_hello(reader)
    assert hello.protocol == 1 and hello.version == "0.1.4"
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
        (b'TR01\x00\x00\x00\x16{"kind":"hello","p":2}', "protocol mismatch"),
        (hello_frame(protocol=2), "protocol mismatch"),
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
        exchange(Media(req, tmp_path / "absent"), True, replies(event), outgoing)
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
        exchange(Media(req, path), False, incoming, io.BytesIO())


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


def test_exited_helper_preserves_queued_error_on_pipe_close(tmp_path, monkeypatch):
    path = tmp_path / "input.png"
    Image.new("RGB", (8, 8), "blue").save(path)
    cfg = tmp_path / "transcribe"
    cfg.mkdir()
    (cfg / "config.toml").write_text('host = "wsl"\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    args = argparse.Namespace(file=str(path), pages=None, lang=None, jsonl=False)
    data = replies({"code": 77, "message": "policy denied"}).getvalue()
    with subprocess.Popen(
        [sys.executable, "-c", f"import sys; sys.stdout.buffer.write({data!r})"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as helper:
        assert helper.wait(timeout=10) == 0
        monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: helper)
        with pytest.raises(Failure, match="policy denied") as err:
            transcribe(args)
        assert err.value.code == 77


def test_client_handles_silence_without_contaminating_stdout(tmp_path, capsysbinary):
    req = Request(
        protocol=1, digest="3" * 64, kind="speech", audio_format="flac", pages=(1,)
    )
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
    outgoing = io.BytesIO()
    exchange(Media(req, tmp_path / "absent"), True, incoming, outgoing)
    outgoing.seek(0)
    assert json.loads(receive(outgoing))["audio_format"] == "flac"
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
    def unexpected_launch(*args, **kwargs):
        pytest.fail("invalid input launched a subprocess")

    monkeypatch.setattr(subprocess, "Popen", unexpected_launch)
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
    assert exited.value.code == 0
    assert capsys.readouterr().out == f"transcribe {version('transcribe-filter')}\n"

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

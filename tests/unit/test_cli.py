import hashlib
import io
import json
import struct
import sys
import zlib
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from transcribe.cli import exchange, helper_command, main, send_to_host, snapshot
from transcribe.config import Settings
from transcribe.model import Failure, Request
from transcribe.wire import (
    MAGIC,
    MAX_MEDIA,
    V2_CREDIT_WINDOW,
    ClientAck,
    ClientMedia,
    Hello,
    decode_message,
    encode_v2_json,
    receive,
    receive_hello,
    receive_v2_client_frame,
    send,
    send_hello,
    send_v2_ack,
    send_v2_media,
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


def test_v2_compression_and_bounded_decompression():
    big_done = json.dumps(
        {
            "page": 1,
            "result": {
                "html": "<p>" + ("hello world " * 200) + "</p>",
                "width": 10,
                "height": 10,
            },
        }
    ).encode()
    encoded = encode_v2_json(big_done)
    assert encoded.startswith(b"Z") and len(encoded) < len(big_done)
    decoded = decode_message(encoded, protocol=2)
    assert getattr(decoded, "page", None) == 1

    # Small / incompressible JSON stays uncompressed
    small = b'{"kind":"need","page":1}'
    assert encode_v2_json(small) == small

    # Protocol v1 must reject compressed frames
    with pytest.raises(ValidationError):
        decode_message(encoded, protocol=1)

    # Decompression bomb exceeding limit is rejected without full expansion
    bomb = b"Z" + zlib.compress(b"A" * 200_000, level=9)
    with pytest.raises(Failure, match="exceeds size limit"):
        decode_message(bomb, protocol=2, limit=4096)

    # Corrupt, truncated, and trailing-garbage zlib streams fail with exit 75
    valid_z = zlib.compress(big_done, level=1)
    for bad in (b"Znot-zlib", b"Z" + valid_z[:-4], b"Z" + valid_z + b"junk"):
        with pytest.raises(Failure, match="corrupt compressed frame") as err:
            decode_message(bad, protocol=2)
        assert err.value.code == 75


def test_v2_client_frame_roundtrip_and_rejections():
    buf = io.BytesIO()
    send_v2_ack(buf, 4)
    send_v2_media(buf, 7, b"png-bytes")
    large = b"x" * 70_000
    send_v2_media(buf, 9, large)
    buf.seek(0)
    assert receive_v2_client_frame(buf) == ClientAck(4)
    assert receive_v2_client_frame(buf) == ClientMedia(7, b"png-bytes")
    assert receive_v2_client_frame(buf) == ClientMedia(9, large)

    with pytest.raises(Failure, match="acknowledgement"):
        send_v2_ack(io.BytesIO(), 0)
    with pytest.raises(Failure, match="acknowledgement"):
        send_v2_ack(io.BytesIO(), V2_CREDIT_WINDOW + 1)
    with pytest.raises(Failure, match="invalid media page"):
        send_v2_media(io.BytesIO(), 0, b"x")
    with pytest.raises(Failure, match="empty"):
        send_v2_media(io.BytesIO(), 1, b"")

    for bad_raw, pattern in (
        (struct.pack(">I", 0), "invalid client frame"),
        (struct.pack(">I", MAX_MEDIA + 6), "exceeds size limit"),
        (struct.pack(">IBI", 5, ord("X"), 1), "invalid client frame"),
        (struct.pack(">IBI", 5, ord("A"), 0), "invalid acknowledgement"),
        (
            struct.pack(">IBI", 5, ord("A"), V2_CREDIT_WINDOW + 1),
            "invalid acknowledgement",
        ),
        (struct.pack(">IBI", 6, ord("A"), 1) + b"!", "invalid acknowledgement"),
        (struct.pack(">IBI", 5, ord("M"), 0), "invalid media page"),
    ):
        with pytest.raises(Failure, match=pattern):
            receive_v2_client_frame(io.BytesIO(bad_raw))


def test_v2_client_detects_rogue_host_exceeding_credit_window(tmp_path, monkeypatch):
    pages = tuple(range(1, V2_CREDIT_WINDOW + 5))
    req = Request(protocol=2, digest="4" * 64, kind="pdf", pages=pages)
    incoming = io.BytesIO()
    send_hello(
        incoming,
        Hello(protocol=2, version="0.1.4", cache_root="/c", config_path="/cfg"),
    )
    for page in pages:
        send(
            incoming,
            json.dumps(
                {
                    "page": page,
                    "result": {"html": f"<p>{page}</p>", "width": 8, "height": 8},
                }
            ).encode(),
        )
    incoming.seek(0)

    # Block stdout so the writer thread never drains the queue
    import threading

    gate = threading.Event()
    entered = threading.Event()

    class StalledStdout:
        def __init__(self) -> None:
            self.buffer = self

        def write(self, data: bytes) -> int:
            entered.set()
            gate.wait(timeout=5)
            return len(data)

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stdout", StalledStdout())
    try:
        with pytest.raises(Failure, match="exceeded credit window"):
            exchange(req, tmp_path / "absent", False, incoming, io.BytesIO())
    finally:
        gate.set()


def test_v2_send_to_host_drains_queued_frames_to_surface_exit_77():
    class BrokenWriter(io.BytesIO):
        def write(self, b):
            raise BrokenPipeError

    queued = io.BytesIO()
    done_raw = json.dumps(
        {
            "page": 1,
            "result": {"html": "<p>" + ("x" * 1000) + "</p>", "width": 8, "height": 8},
        }
    ).encode()
    send(queued, encode_v2_json(done_raw))
    send(queued, json.dumps({"kind": "need", "page": 2}).encode())
    send(queued, json.dumps({"message": "policy denied", "code": 77}).encode())
    queued.seek(0)
    with pytest.raises(Failure, match="policy denied") as err:
        send_to_host(BrokenWriter(), b"abc", queued, protocol=2)
    assert err.value.code == 77


def test_v2_exchange_surfaces_host_error_promptly_when_stdout_stalled(
    tmp_path, monkeypatch
):
    import os
    import threading
    import time

    pages = tuple(range(1, V2_CREDIT_WINDOW + 4))
    req = Request(protocol=2, digest="5" * 64, kind="pdf", pages=pages)
    incoming = io.BytesIO()
    send_hello(
        incoming,
        Hello(protocol=2, version="0.1.4", cache_root="/c", config_path="/cfg"),
    )
    for page in range(1, V2_CREDIT_WINDOW + 1):
        send(
            incoming,
            json.dumps(
                {
                    "page": page,
                    "result": {
                        "html": f"<p>{'a' * 2048} {page}</p>",
                        "width": 8,
                        "height": 8,
                    },
                }
            ).encode(),
        )
    send(
        incoming,
        json.dumps(
            {"message": f"unit {V2_CREDIT_WINDOW + 1}: boom", "code": 77}
        ).encode(),
    )
    incoming.seek(0)

    gate = threading.Event()
    unhandled: list[threading.ExceptHookArgs] = []
    old_hook = threading.excepthook

    class StalledStdout:
        def __init__(self) -> None:
            self.buffer = self

        def write(self, data: bytes) -> int:
            gate.wait(timeout=10)
            raise BrokenPipeError("late downstream close")

        def flush(self) -> None:
            pass

    r_fd, w_fd = os.pipe()
    writer_f = os.fdopen(w_fd, "wb")
    monkeypatch.setattr(sys, "stdout", StalledStdout())
    monkeypatch.setattr(threading, "excepthook", unhandled.append)
    t0 = time.monotonic()
    try:
        with pytest.raises(Failure, match="boom") as err:
            exchange(req, tmp_path / "absent", False, incoming, writer_f)
        elapsed = time.monotonic() - t0
    finally:
        # Closing real FD writer before stalled stdout breaks must not leak ValueError
        writer_f.close()
        os.close(r_fd)
        gate.set()
        time.sleep(0.05)
        threading.excepthook = old_hook
    assert err.value.code == 77
    assert elapsed < 2.0, f"exchange stalled {elapsed:.2f}s waiting on stalled stdout"
    assert unhandled == []

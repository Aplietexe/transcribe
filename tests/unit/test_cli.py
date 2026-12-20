import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from transcribe.cli import exchange, main
from transcribe.model import Failure, Request
from transcribe.wire import receive, send


def replies(*events):
    incoming = io.BytesIO()
    for event in events:
        send(incoming, json.dumps(event).encode())
    incoming.seek(0)
    return incoming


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


@pytest.mark.parametrize(
    "event",
    [
        {"kind": "need", "page": 2},
        {"page": 2, "result": {"html": "wrong", "width": 1, "height": 1}},
        {"code": 75, "message": "unavailable"},
    ],
)
def test_unselected_page_never_leaves_client(tmp_path, event, capsysbinary):
    req = Request(protocol=1, digest="2" * 64, kind="pdf", pages=(1,))
    outgoing = io.BytesIO()
    with pytest.raises(Failure) as err:
        exchange(req, tmp_path / "absent", True, replies(event), outgoing)
    assert err.value.code == event.get("code", 1)
    outgoing.seek(0)
    assert json.loads(receive(outgoing))["pages"] == [1]
    assert outgoing.read() == b"" and capsysbinary.readouterr().out == b""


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


@pytest.mark.parametrize("name", [".", "missing", "empty", "https://example.com/a.pdf"])
def test_reject_before_host(tmp_path, name, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    Path("empty").touch()
    monkeypatch.setattr(sys, "argv", ["transcribe", name])
    assert main() == 2
    captured = capsys.readouterr()
    assert not captured.out and captured.err

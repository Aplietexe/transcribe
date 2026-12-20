import asyncio
import io
import json
import struct

import pytest

from transcribe.host import serve
from transcribe.model import Request
from transcribe.wire import receive, send


@pytest.fixture
def private(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    return tmp_path


def test_replay_only_the_selected_pages_without_config(private):
    req = Request(protocol=1, kind="pdf", digest="9" * 64, pages=(3, 7))
    frames = io.BytesIO()
    output = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    for page in req.pages:
        key = req.key(page)
        folder = private / "transcribe" / key[:2]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (key + ".json")).write_text(
            json.dumps(
                {"key": key, "result": {"html": f"á {page}", "width": 12, "height": 20}}
            )
        )
        send(frames, b"")
    frames.seek(0)
    asyncio.run(serve(frames, output))
    output.seek(0)
    for page in req.pages:
        body = json.loads(receive(output))
        assert body["page"] == page
        assert body["result"]["html"] == f"á {page}"
    assert output.read() == b""


@pytest.mark.parametrize(
    "packet,code",
    [
        (struct.pack(">I", 8192), 75),
        (struct.pack(">I", 2**31), 1),
        (b"\x00\x00\x00\x02{}", 1),
    ],
)
def test_corrupt_frames(private, packet, code):
    out = io.BytesIO()
    asyncio.run(serve(io.BytesIO(packet), out))
    out.seek(0)
    assert json.loads(receive(out))["code"] == code
    assert not list(private.rglob("*.json"))


def test_unavailable_route_never_requests_media(private):
    req = Request(protocol=1, kind="speech", lang="en", digest="f" * 64, pages=(1,))
    frames = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    frames.seek(0)
    out = io.BytesIO()
    asyncio.run(serve(frames, out))
    out.seek(0)
    assert json.loads(receive(out))["code"] == 77
    assert out.read() == b""

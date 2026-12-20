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


def test_cold_handshake_and_verified_reuse(private, monkeypatch):
    from datetime import UTC, datetime
    from decimal import Decimal

    from transcribe.provider import ModalAccount

    folder = private / "transcribe"
    folder.mkdir()
    (folder / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    media = b"unique synthetic payload"
    calls = []

    class Peer:
        async def remaining(self):
            return Decimal(9)

        async def submit(self, request, data):
            assert data == media
            calls.append(data)
            return "fc-test"

        async def fetch(self, handle):
            assert handle == "fc-test"
            return {"width": 40, "height": 50, "html": "<p>marker</p>"}

    async def connect(route, lifetime):
        assert route.name == "owner"
        return Peer()

    monkeypatch.setattr(ModalAccount, "connect", connect)
    req = Request(protocol=1, kind="image", digest="d" * 64, pages=(1,))
    for first in (True, False):
        frames = io.BytesIO()
        out = io.BytesIO()
        send(frames, req.model_dump_json().encode())
        if first:
            send(frames, media)
        else:
            (folder / "config.toml").unlink()
        send(frames, b"")
        frames.seek(0)
        asyncio.run(serve(frames, out))
        out.seek(0)
        if first:
            assert json.loads(receive(out)) == {"kind": "need", "page": 1}
        done = json.loads(receive(out))
        assert done["result"]["html"] == "<p>marker</p>"
        assert out.read() == b""
        assert calls == [media]


@pytest.mark.parametrize("damage", ["truncated", "wrongkey"])
def test_damaged_cache_cannot_trigger_replacement_upload(private, damage):
    req = Request(protocol=1, kind="image", digest="b" * 64, pages=(1,))
    key = req.key(1)
    folder = private / "transcribe" / key[:2]
    folder.mkdir(parents=True)
    path = folder / (key + ".json")
    bad = (
        b"{"
        if damage == "truncated"
        else json.dumps({"key": "a" * 64, "workspace": "w"}).encode()
    )
    path.write_bytes(bad)
    frames = io.BytesIO()
    out = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    frames.seek(0)
    asyncio.run(serve(frames, out))
    out.seek(0)
    response = json.loads(receive(out))
    assert response["code"] == 1 and key in response["message"]
    assert path.read_bytes() == bad

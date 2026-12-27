import argparse
import asyncio
import gc
import hashlib
import io
import json
import os
import stat
import struct
import subprocess
import sys
import tracemalloc
from collections.abc import Buffer
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from decimal import Decimal
from typing import IO, cast

import pytest
from PIL import Image

from tests.fakes.modal_grpc import FakeModalServer
from transcribe.cli import transcribe
from transcribe.host import serve
from transcribe.model import APP, OCR, OCR_SETTINGS, Failure, Request
from transcribe.wire import (
    MAX_MEDIA,
    Hello,
    read_exact,
    receive,
    receive_hello,
    send,
    send_hello,
)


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
    hello = receive_hello(output)
    assert hello.protocol == 1
    assert hello.cache_root == str(private / "transcribe")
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
        (b"\x00\x00", 75),
    ],
)
def test_corrupt_frames(private, packet, code):
    out = io.BytesIO()
    asyncio.run(serve(io.BytesIO(packet), out))
    out.seek(0)
    receive_hello(out)
    assert json.loads(receive(out))["code"] == code
    assert not list(private.rglob("*.json"))


def test_unavailable_route_and_empty_scope_never_request_media(private):
    for scope, expected_code in [(None, 77), ((), 77)]:
        req = Request(
            protocol=1,
            kind="speech",
            lang="en",
            digest="f" * 64,
            pages=(1,),
            scope=scope,
        )
        frames = io.BytesIO()
        send(frames, req.model_dump_json().encode())
        frames.seek(0)
        out = io.BytesIO()
        asyncio.run(serve(frames, out))
        out.seek(0)
        receive_hello(out)
        assert json.loads(receive(out))["code"] == expected_code
        assert out.read() == b""


def test_cold_handshake_and_verified_reuse(private):
    folder = private / "transcribe"
    folder.mkdir()
    (folder / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    media = b"unique synthetic payload"
    digest = hashlib.sha256(media).hexdigest()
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
            return {
                "width": 40,
                "height": 50,
                "html": "<p>marker</p>",
                "provenance": {
                    "app": APP,
                    "settings": OCR_SETTINGS,
                    "revision": OCR,
                    "sha256": digest,
                },
            }

    async def connect(route, lifetime: AsyncExitStack):
        assert route.name == "owner"
        return Peer()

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
        asyncio.run(serve(frames, out, connect_factory=connect))
        out.seek(0)
        receive_hello(out)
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
        else json.dumps(
            {"key": "a" * 64, "result": {"html": "wrong", "width": 1, "height": 1}}
        ).encode()
    )
    path.write_bytes(bad)
    frames = io.BytesIO()
    out = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    frames.seek(0)
    asyncio.run(serve(frames, out))
    out.seek(0)
    receive_hello(out)
    response = json.loads(receive(out))
    assert response["code"] == 1 and key in response["message"]
    assert path.read_bytes() == bad


def test_unmapped_helper_exceptions_and_teardown_warning(private, capsys):
    folder = private / "transcribe"
    folder.mkdir()
    (folder / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    req = Request(protocol=1, kind="image", digest="e" * 64, pages=(1,))

    async def exploding_connect(route, lifetime):
        raise RuntimeError("unexpected internal bug")

    frames = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    frames.seek(0)
    out = io.BytesIO()
    asyncio.run(serve(frames, out, connect_factory=exploding_connect))
    out.seek(0)
    receive_hello(out)
    err = json.loads(receive(out))
    assert err["code"] == 1 and "RuntimeError" in err["message"]

    # Teardown error after complete output must not emit an Error frame
    media = b"teardown-ok"
    digest = hashlib.sha256(media).hexdigest()

    class GoodPeer:
        async def remaining(self):
            return Decimal(10)

        async def submit(self, request, data):
            return "fc-td"

        async def fetch(self, handle):
            return {
                "width": 10,
                "height": 10,
                "html": "<p>done</p>",
                "provenance": {
                    "app": APP,
                    "settings": OCR_SETTINGS,
                    "revision": OCR,
                    "sha256": digest,
                },
            }

    async def flaky_close():
        raise RuntimeError("socket already closed")

    async def connect_with_bad_close(route, lifetime: AsyncExitStack):
        lifetime.push_async_callback(flaky_close)
        return GoodPeer()

    frames2 = io.BytesIO()
    send(frames2, req.model_dump_json().encode())
    send(frames2, media)
    send(frames2, b"")
    frames2.seek(0)
    out2 = io.BytesIO()
    asyncio.run(serve(frames2, out2, connect_factory=connect_with_bad_close))
    out2.seek(0)
    receive_hello(out2)
    assert json.loads(receive(out2)) == {"kind": "need", "page": 1}
    assert json.loads(receive(out2))["result"]["html"] == "<p>done</p>"
    assert out2.read() == b""
    assert "teardown warning" in capsys.readouterr().err


@pytest.mark.parametrize("teardown_raises", [False, True])
def test_serve_cancellation_completes_teardown_without_error_frame(
    private, capsys, teardown_raises
):
    folder = private / "transcribe"
    folder.mkdir()
    (folder / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    req = Request(protocol=1, kind="image", digest="7" * 64, pages=(1,))
    frames = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    send(frames, b"cancel-me")
    frames.seek(0)
    out = io.BytesIO()

    async def scenario() -> bool:
        in_fetch = asyncio.Event()
        closed = False

        class BlockingPeer:
            async def remaining(self):
                return Decimal(10)

            async def submit(self, request, data):
                return "fc-cancel"

            async def fetch(self, handle):
                in_fetch.set()
                await asyncio.sleep(60)
                return {}

        async def close_cb() -> None:
            nonlocal closed
            await asyncio.sleep(0)
            closed = True
            if teardown_raises:
                raise RuntimeError("close during cancel")

        async def connect(route, lifetime: AsyncExitStack):
            lifetime.push_async_callback(close_cb)
            return BlockingPeer()

        task = asyncio.create_task(serve(frames, out, connect_factory=connect))
        await in_fetch.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return closed

    assert asyncio.run(scenario()) is True
    out.seek(0)
    receive_hello(out)
    assert json.loads(receive(out)) == {"kind": "need", "page": 1}
    assert out.read() == b""
    err_text = capsys.readouterr().err
    if teardown_raises:
        assert "teardown warning" in err_text
    else:
        assert err_text == ""


def test_serve_reraises_non_exception_base_exception(private):
    class RemoteCancellation(BaseException):
        pass

    folder = private / "transcribe"
    folder.mkdir()
    (folder / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    req = Request(protocol=1, kind="image", digest="8" * 64, pages=(1,))
    frames = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    frames.seek(0)
    out = io.BytesIO()

    async def interrupt_connect(route, lifetime):
        raise RemoteCancellation("input cancelled")

    with pytest.raises(RemoteCancellation, match="input cancelled"):
        asyncio.run(serve(frames, out, connect_factory=interrupt_connect))
    out.seek(0)
    receive_hello(out)
    assert out.read() == b""


def test_empty_media_and_invalid_ack_rejected_by_channel(private):
    folder = private / "transcribe"
    folder.mkdir()
    (folder / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    req = Request(protocol=1, kind="image", digest="c" * 64, pages=(1,))

    class Peer:
        async def remaining(self):
            return Decimal(10)

        async def submit(self, request, data):
            return "fc-1"

        async def fetch(self, handle):
            return {}

    async def connect(route, lifetime):
        return Peer()

    # Empty media frame -> code 2
    frames = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    send(frames, b"")
    frames.seek(0)
    out = io.BytesIO()
    asyncio.run(serve(frames, out, connect_factory=connect))
    out.seek(0)
    receive_hello(out)
    assert json.loads(receive(out)) == {"kind": "need", "page": 1}
    assert json.loads(receive(out))["code"] == 2

    # Non-empty ack after cache hit -> code 1
    key = req.key(1)
    shard = private / "transcribe" / key[:2]
    shard.mkdir(parents=True, exist_ok=True)
    (shard / (key + ".json")).write_text(
        json.dumps(
            {"key": key, "result": {"html": "<p>ok</p>", "width": 5, "height": 5}}
        )
    )
    frames2 = io.BytesIO()
    send(frames2, req.model_dump_json().encode())
    send(frames2, b"bad-ack")
    frames2.seek(0)
    out2 = io.BytesIO()
    asyncio.run(serve(frames2, out2))
    out2.seek(0)
    receive_hello(out2)
    assert json.loads(receive(out2))["page"] == 1
    assert json.loads(receive(out2))["code"] == 1


def test_real_os_pipe_unbuffered_env_scrub_permissions_and_snapshot_toctou(
    tmp_path, monkeypatch, capsysbinary
):
    """End-to-end real OS-pipe duplex cold miss with PYTHONUNBUFFERED=1,
    ambient MODAL_* poison, 0o077 umask check, and real loopback gRPC server."""
    home = tmp_path / "home"
    home.mkdir()
    cfg_dir = home / ".config/transcribe"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    # Create a large (>128 KiB) noisy PNG to force multi-buffer pipe transfers AND blob upload
    img_path = tmp_path / "noisy.png"
    raw_rgb = os.urandom(320 * 320 * 3)
    Image.frombytes("RGB", (320, 320), raw_rgb).save(img_path, format="PNG")
    assert img_path.stat().st_size > 128 * 1024

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(home)
        env = dict(
            os.environ,
            HOME=str(home),
            XDG_CONFIG_HOME=str(home / ".config"),
            XDG_CACHE_HOME=str(home / ".cache"),
            PYTHONUNBUFFERED="1",
            MODAL_TOKEN_ID="ak-poison",
            MODAL_TOKEN_SECRET="as-poison",
            MODAL_PROFILE="evil-profile",
        )
        # Launch real transcribe.host without -I so PYTHONUNBUFFERED=1 truly takes effect!
        proc = subprocess.Popen(
            [sys.executable, "-m", "transcribe.host"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert proc.stdin and proc.stdout
        hello = receive_hello(proc.stdout)
        assert hello.cache_root == str(home / ".cache/transcribe")
        img_bytes = img_path.read_bytes()
        req = Request(
            protocol=1,
            digest=hashlib.sha256(img_bytes).hexdigest(),
            kind="image",
            pages=(1,),
        )
        send(proc.stdin, req.model_dump_json().encode())
        assert json.loads(receive(proc.stdout)) == {"kind": "need", "page": 1}
        send(proc.stdin, img_bytes)
        done = json.loads(receive(proc.stdout))
        send(proc.stdin, b"")
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0, proc.stderr.read() if proc.stderr else b""
        assert "page " in done["result"]["html"]
        assert len(srv.service.accepted) == 1
        assert srv.service.accepted[0].workspace == "owner"

        # Verify cache file and directory permissions are private (0o700 / 0o600)
        key = req.key(1)
        cache_file = home / ".cache/transcribe" / key[:2] / f"{key}.json"
        assert stat.S_IMODE(cache_file.stat().st_mode) & 0o077 == 0
        assert stat.S_IMODE(cache_file.parent.stat().st_mode) & 0o077 == 0

        # Now run cli.transcribe() against the cached file and prove full cache hit
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))
        args = argparse.Namespace(
            file=str(img_path), pages=None, lang=None, jsonl=False
        )
        transcribe(args)
        out = capsysbinary.readouterr().out.decode()
        assert "page " in out and len(srv.service.accepted) == 1


def test_cli_transcribe_lifecycle_stand_in_helpers(tmp_path, monkeypatch, capsys):
    photo = tmp_path / "p.png"
    Image.new("RGB", (8, 8), "red").save(photo, format="PNG")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    # 1. Helper prints non-protocol banner and exits -> exit 75 with snippet
    banner_script = tmp_path / "banner.py"
    banner_script.write_text(
        'import sys; sys.stdout.buffer.write("No distro\\r\\n".encode("utf-16-le")); sys.exit(255)\n'
    )
    args = argparse.Namespace(file=str(photo), pages=None, lang=None, jsonl=False)
    with pytest.raises(Exception, match="No distro") as err:
        transcribe(args, command=[sys.executable, str(banner_script)])
    assert getattr(err.value, "code", None) == 75

    # 2. Helper exits non-zero AFTER completing output -> warns on stderr, does not fail!
    nonzero_script = tmp_path / "nonzero.py"
    nonzero_script.write_text(
        "import json, sys\n"
        "from transcribe.wire import Hello, receive, send, send_hello\n"
        'send_hello(sys.stdout.buffer, Hello(version="0.1.3", cache_root="/c", config_path="/cfg"))\n'
        "receive(sys.stdin.buffer)\n"
        'send(sys.stdout.buffer, json.dumps({"page": 1, "result": {"html": "<p>ok</p>", "width": 8, "height": 8}}).encode())\n'
        "receive(sys.stdin.buffer, 0)\n"
        "sys.exit(3)\n"
    )
    transcribe(args, command=[sys.executable, str(nonzero_script)])
    assert "warning: WSL helper exited 3" in capsys.readouterr().err

    # 3. Source file mutated mid-run after snapshot() -> peer still gets original pixels!
    mutator = tmp_path / "mutate.py"
    mutator.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "from transcribe.wire import Hello, receive, send, send_hello\n"
        'send_hello(sys.stdout.buffer, Hello(version="0.1.3", cache_root="/c", config_path="/cfg"))\n'
        "receive(sys.stdin.buffer)\n"
        f'Image.new("RGB", (8, 8), "blue").save(Path({str(photo)!r}), format="PNG")\n'
        'send(sys.stdout.buffer, json.dumps({"kind": "need", "page": 1}).encode())\n'
        "data = receive(sys.stdin.buffer)\n"
        "import io\n"
        "px = Image.open(io.BytesIO(data)).convert('RGB').getpixel((4, 4))\n"
        'send(sys.stdout.buffer, json.dumps({"page": 1, "result": {"html": f"<p>{px}</p>", "width": 8, "height": 8}}).encode())\n'
        "receive(sys.stdin.buffer, 0)\n"
    )
    transcribe(args, command=[sys.executable, str(mutator)])
    assert "(255, 0, 0)" in capsys.readouterr().out


@pytest.mark.parametrize("buffering", [0, 65536])
def test_read_exact_huge_header_dropped_connection_low_memory(buffering: int):
    r_fd, w_fd = os.pipe()
    with os.fdopen(w_fd, "wb", buffering=0) as wf:
        wf.write(struct.pack(">I", 500_000_000) + b"z" * 4096)
    gc.collect()
    tracemalloc.start()
    try:
        with (
            os.fdopen(r_fd, "rb", buffering=buffering) as rf,
            pytest.raises(Failure, match="interrupted transfer") as err,
        ):
            receive(rf, limit=MAX_MEDIA)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert err.value.code == 75
    assert peak < 4 * 1024 * 1024, f"unexpected huge pre-allocation: {peak} bytes"


def test_read_exact_chunked_readinto_read_fallback_and_send_coalescing():
    payload = bytes(range(256)) * 800  # 200 KiB (> initial 64 KiB read chunk)

    class ShortReadintoStream:
        def __init__(self, data: bytes, step: int = 7) -> None:
            self._data = data
            self._pos = 0
            self._step = step

        def readinto(self, buf: memoryview) -> int:
            if self._pos >= len(self._data):
                return 0
            n = min(len(buf), self._step, len(self._data) - self._pos)
            buf[:n] = self._data[self._pos : self._pos + n]
            self._pos += n
            return n

    class ReadOnlyStream:
        def __init__(self, data: bytes, step: int = 1000) -> None:
            self._data = data
            self._pos = 0
            self._step = step

        def read(self, size: int = -1) -> bytes:
            if self._pos >= len(self._data):
                return b""
            n = len(self._data) - self._pos if size < 0 else min(size, self._step)
            chunk = self._data[self._pos : self._pos + n]
            self._pos += len(chunk)
            return chunk

    assert read_exact(cast(IO[bytes], ShortReadintoStream(b"")), 0) == b""
    assert (
        read_exact(
            cast(IO[bytes], ShortReadintoStream(payload, step=113)),
            len(payload),
        )
        == payload
    )
    assert (
        read_exact(
            cast(IO[bytes], ReadOnlyStream(payload, step=1024)),
            len(payload),
        )
        == payload
    )
    assert read_exact(cast(IO[bytes], ReadOnlyStream(b"abc")), 10) == b"abc"

    class CountingPartialWriter(io.BytesIO):
        def __init__(self, max_write: int | None = None) -> None:
            super().__init__()
            self.writes = 0
            self._max_write = max_write

        def write(self, b: Buffer) -> int:
            self.writes += 1
            view = memoryview(b)
            if self._max_write is not None and len(view) > self._max_write:
                view = view[: self._max_write]
            return super().write(view)

    # Small frames coalesce header+payload into 1 write(); send_hello uses 1 write()
    small = CountingPartialWriter()
    send(small, b'{"kind":"need","page":1}')
    assert small.writes == 1
    small.seek(0)
    assert receive(small) == b'{"kind":"need","page":1}'

    hello_buf = CountingPartialWriter()
    send_hello(hello_buf, Hello(version="0.1.4", cache_root="/c", config_path="/cfg"))
    assert hello_buf.writes == 1
    hello_buf.seek(0)
    assert receive_hello(hello_buf).version == "0.1.4"

    # Large frames (> 64 KiB) keep header and payload separate without copying payload
    large = CountingPartialWriter()
    send(large, payload)
    assert large.writes == 2
    large.seek(0)
    assert receive(large) == payload

    # Partial writes on unbuffered streams loop until full frame is delivered
    partial = CountingPartialWriter(max_write=13)
    send(partial, b"partial-write-check")
    partial.seek(0)
    assert receive(partial) == b"partial-write-check"

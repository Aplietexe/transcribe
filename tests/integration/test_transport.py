import argparse
import asyncio
import hashlib
import io
import json
import os
import stat
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from PIL import Image

from tests.fakes.modal_grpc import FakeModalServer
from transcribe import cli as cli_mod
from transcribe import media as media_mod
from transcribe.billing import Router
from transcribe.cache import Cache
from transcribe.cli import exchange, transcribe
from transcribe.config import Workspace
from transcribe.host import serve
from transcribe.model import APP, OCR, OCR_SETTINGS, Failure, Request
from transcribe.wire import (
    V2_CREDIT_WINDOW,
    Hello,
    receive,
    receive_hello,
    send,
    send_hello,
    send_v2_ack,
    send_v2_media,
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
    assert hello.protocol == 2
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


def _make_os_duplex():
    c2h_r, c2h_w = os.pipe()
    h2c_r, h2c_w = os.pipe()
    return (
        os.fdopen(c2h_r, "rb"),
        os.fdopen(c2h_w, "wb"),
        os.fdopen(h2c_r, "rb"),
        os.fdopen(h2c_w, "wb"),
    )


def _write_cached_pages(root, req: Request, pages: tuple[int, ...], pad: int = 1024):
    for page in pages:
        key = req.key(page)
        folder = root / "transcribe" / key[:2]
        folder.mkdir(parents=True, exist_ok=True)
        body = f"page-{page} " + ("alpha beta gamma delta " * (pad // 24 + 1))
        (folder / f"{key}.json").write_text(
            json.dumps(
                {
                    "key": key,
                    "result": {
                        "html": f"<p>{body}</p>",
                        "width": 200,
                        "height": 300,
                        "warnings": [],
                    },
                }
            )
        )


def test_v2_pipelined_cache_hits_and_cold_out_of_order(
    private, tmp_path, monkeypatch, capsysbinary
):
    # 1. Multi-page (> V2_CREDIT_WINDOW) cache hits over real OS pipes (exercises credit ACKs + zlib)
    total = V2_CREDIT_WINDOW + 12
    hit_req = Request(
        protocol=2,
        kind="pdf",
        digest="1" * 64,
        pages=tuple(range(1, total + 1)),
    )
    _write_cached_pages(private, hit_req, hit_req.pages, pad=1024)
    c2h_r, c2h_w, h2c_r, h2c_w = _make_os_duplex()

    def run_host_hit():
        try:
            asyncio.run(serve(c2h_r, h2c_w))
        finally:
            c2h_r.close()
            h2c_w.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(run_host_hit)
        try:
            exchange(hit_req, tmp_path / "unused.pdf", False, h2c_r, c2h_w)
        finally:
            c2h_w.close()
            h2c_r.close()
        fut.result(timeout=15)
    out = capsysbinary.readouterr().out.decode("utf-8")
    headers = [line for line in out.splitlines() if line.startswith("## Page ")]
    assert headers == [f"## Page {p}" for p in range(1, total + 1)]

    # 2. Cold 8-page PDF with out-of-order completion and concurrent Need pipelining
    cfg_dir = private / "transcribe"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    cold_req = Request(
        protocol=2,
        kind="pdf",
        digest="2" * 64,
        pages=tuple(range(1, 9)),
    )
    monkeypatch.setattr(
        media_mod,
        "payload",
        lambda _path, _req, page: f"cold-bytes-{page}".encode(),
    )
    submitted_pages: list[int] = []
    peak_inflight = 0
    inflight = 0

    class ReorderingPeer:
        def __init__(self) -> None:
            self.calls: dict[str, bytes] = {}
            self.four_submitted = asyncio.Event()

        async def remaining(self) -> Decimal:
            return Decimal(25)

        async def submit(self, _req: Request, data: bytes) -> str:
            nonlocal inflight, peak_inflight
            page = int(data.decode().split("-")[-1])
            submitted_pages.append(page)
            cid = f"fc-{page}"
            self.calls[cid] = data
            inflight += 1
            peak_inflight = max(peak_inflight, inflight)
            if len(submitted_pages) >= 4:
                self.four_submitted.set()
            return cid

        async def fetch(self, handle: str) -> dict[str, object]:
            nonlocal inflight
            data = self.calls[handle]
            page = int(data.decode().split("-")[-1])
            # Complete pages in reverse order within each 4-page window!
            if page in (1, 2, 3, 4):
                await asyncio.wait_for(self.four_submitted.wait(), timeout=10)
            await asyncio.sleep((4 - ((page - 1) % 4)) * 0.015)
            inflight -= 1
            return {
                "html": f"<p>cold-page-{page}</p>",
                "width": 100,
                "height": 120,
                "warnings": [],
                "provenance": {
                    "app": APP,
                    "settings": OCR_SETTINGS,
                    "revision": OCR,
                    "sha256": hashlib.sha256(data).hexdigest(),
                },
            }

    peer = ReorderingPeer()

    async def connect(_route: Workspace, _lifetime: AsyncExitStack):
        return peer

    c2h_r, c2h_w, h2c_r, h2c_w = _make_os_duplex()

    def run_host_cold():
        try:
            asyncio.run(serve(c2h_r, h2c_w, connect_factory=connect))
        finally:
            c2h_r.close()
            h2c_w.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(run_host_cold)
        try:
            exchange(cold_req, tmp_path / "unused.pdf", True, h2c_r, c2h_w)
        finally:
            c2h_w.close()
            h2c_r.close()
        fut.result(timeout=15)
    assert peak_inflight == 4
    records = [
        json.loads(line)
        for line in capsysbinary.readouterr().out.decode("utf-8").splitlines()
    ]
    assert [r["page"] for r in records] == list(range(1, 9))
    assert [r["text"] for r in records] == [f"cold-page-{p}" for p in range(1, 9)]


def test_v1_backward_compatibility_both_directions(
    private, tmp_path, monkeypatch, capsysbinary
):
    # Direction A: v2 host (advertising protocol=2) with v1 client (Request(protocol=1))
    cfg_dir = private / "transcribe"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    req_v1 = Request(protocol=1, kind="pdf", digest="3" * 64, pages=(1, 2, 3))
    _write_cached_pages(private, req_v1, (1, 3), pad=600)
    monkeypatch.setattr(
        media_mod,
        "payload",
        lambda _path, _req, page: f"v1-cold-{page}".encode(),
    )

    class SinglePagePeer:
        def __init__(self) -> None:
            self.calls: dict[str, bytes] = {}

        async def remaining(self) -> Decimal:
            return Decimal(25)

        async def submit(self, _req: Request, data: bytes) -> str:
            self.calls["fc-2"] = data
            return "fc-2"

        async def fetch(self, handle: str) -> dict[str, object]:
            data = self.calls[handle]
            return {
                "html": "<p>v1-cold-result-2</p>",
                "width": 50,
                "height": 60,
                "warnings": [],
                "provenance": {
                    "app": APP,
                    "settings": OCR_SETTINGS,
                    "revision": OCR,
                    "sha256": hashlib.sha256(data).hexdigest(),
                },
            }

    peer = SinglePagePeer()

    async def connect(_route: Workspace, _lifetime: AsyncExitStack):
        return peer

    c2h_r, c2h_w, h2c_r, h2c_w = _make_os_duplex()

    def run_host():
        try:
            asyncio.run(serve(c2h_r, h2c_w, connect_factory=connect))
        finally:
            c2h_r.close()
            h2c_w.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(run_host)
        try:
            exchange(req_v1, tmp_path / "unused.pdf", True, h2c_r, c2h_w)
        finally:
            c2h_w.close()
            h2c_r.close()
        fut.result(timeout=15)
    recs = [
        json.loads(line)
        for line in capsysbinary.readouterr().out.decode("utf-8").splitlines()
    ]
    assert [r["page"] for r in recs] == [1, 2, 3]
    assert recs[1]["text"] == "v1-cold-result-2"

    # Direction B: v2 client (Request(protocol=2)) with strict v1 host (Hello(protocol=1))
    req_v2 = Request(protocol=2, kind="image", digest="4" * 64, pages=(1,))
    c2h_r, c2h_w, h2c_r, h2c_w = _make_os_duplex()
    observed: dict[str, object] = {}

    def run_strict_v1_host():
        try:
            send_hello(
                h2c_w,
                Hello(protocol=1, version="0.1.4", cache_root="/c", config_path="/cfg"),
            )
            got_req = json.loads(receive(c2h_r))
            observed["protocol"] = got_req["protocol"]
            send(h2c_w, json.dumps({"kind": "need", "page": 1}).encode())
            observed["media"] = receive(c2h_r)
            send(
                h2c_w,
                json.dumps(
                    {
                        "page": 1,
                        "result": {
                            "html": "<p>from-v1-host</p>",
                            "width": 16,
                            "height": 16,
                        },
                    }
                ).encode(),
            )
            observed["ack"] = receive(c2h_r, 0)
        finally:
            c2h_r.close()
            h2c_w.close()

    t = threading.Thread(target=run_strict_v1_host)
    t.start()
    try:
        exchange(req_v2, tmp_path / "unused.png", False, h2c_r, c2h_w)
    finally:
        c2h_w.close()
        h2c_r.close()
        t.join(timeout=15)
    assert observed == {"protocol": 1, "media": b"v1-cold-1", "ack": b""}
    assert capsysbinary.readouterr().out == b"from-v1-host\n"


def test_v2_backpressure_respects_window_and_releases_flocks_for_sibling(
    private, tmp_path, monkeypatch
):
    cfg_dir = private / "transcribe"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    total = V2_CREDIT_WINDOW + 8
    req = Request(
        protocol=2,
        kind="pdf",
        digest="5" * 64,
        pages=tuple(range(1, total + 1)),
    )
    # Pages 1..V2_CREDIT_WINDOW are cached; pages beyond the credit window are cold!
    _write_cached_pages(private, req, tuple(range(1, V2_CREDIT_WINDOW + 1)), pad=600)
    monkeypatch.setattr(
        media_mod,
        "payload",
        lambda _path, _req, page: f"bp-page-{page}".encode(),
    )

    submitted_a: list[int] = []
    four_cold_done = threading.Event()
    completed_cold: set[int] = set()

    class TrackedPeer:
        def __init__(self, log: list[int], track_first_window: bool = False) -> None:
            self.calls: dict[str, bytes] = {}
            self.log = log
            self.track_first_window = track_first_window

        async def remaining(self) -> Decimal:
            return Decimal(25)

        async def submit(self, request: Request, data: bytes) -> str:
            _ = request
            page = int(data.decode().split("-")[-1])
            self.log.append(page)
            cid = f"fc-{len(self.log)}-{page}"
            self.calls[cid] = data
            return cid

        async def fetch(self, call_id: str) -> dict[str, object]:
            data = self.calls[call_id]
            page = int(data.decode().split("-")[-1])
            res = {
                "html": f"<p>bp-done-{page}</p>",
                "width": 50,
                "height": 60,
                "warnings": [],
                "provenance": {
                    "app": APP,
                    "settings": OCR_SETTINGS,
                    "revision": OCR,
                    "sha256": hashlib.sha256(data).hexdigest(),
                },
            }
            if self.track_first_window:
                completed_cold.add(page)
                if len(completed_cold) == 4:
                    four_cold_done.set()
            return res

    peer_a = TrackedPeer(submitted_a, track_first_window=True)

    async def connect_a(_route: Workspace, _lifetime: AsyncExitStack):
        return peer_a

    # Gate Client A's stdout on the very first write so no credits return to Host
    first_write = threading.Event()
    release_stdout = threading.Event()
    captured_a = bytearray()

    class GatedStdout:
        def __init__(self) -> None:
            self.buffer = self

        def write(self, data: bytes) -> int:
            if not first_write.is_set():
                first_write.set()
                release_stdout.wait(timeout=15)
            captured_a.extend(data)
            return len(data)

        def flush(self) -> None:
            pass

    c2h_r, c2h_w, h2c_r, h2c_w = _make_os_duplex()

    def run_host():
        try:
            asyncio.run(serve(c2h_r, h2c_w, connect_factory=connect_a))
        finally:
            c2h_r.close()
            h2c_w.close()

    def run_client():
        try:
            exchange(req, tmp_path / "unused.pdf", False, h2c_r, c2h_w)
        finally:
            c2h_w.close()
            h2c_r.close()

    monkeypatch.setattr(sys, "stdout", GatedStdout())
    with ThreadPoolExecutor(max_workers=2) as pool:
        hf = pool.submit(run_host)
        cf = pool.submit(run_client)
        try:
            assert first_write.wait(timeout=10), (
                "client never reached first stdout write"
            )
            # Even while Client A's stdout is completely stalled on page 1:
            # - Client A's reader loop still answers Need for the 4 in-flight cold pages (33..36)
            # - Host completes 33..36, releases their flocks, and stops before starting 37..40!
            assert four_cold_done.wait(timeout=10), (
                f"in-flight cold pages stuck while stdout stalled: {completed_cold}"
            )
            time.sleep(0.05)
            assert sorted(submitted_a) == list(
                range(V2_CREDIT_WINDOW + 1, V2_CREDIT_WINDOW + 5)
            )

            # Sibling Caller B requesting pages 33..38 must NOT be blocked by any flock!
            submitted_b: list[int] = []
            peer_b = TrackedPeer(submitted_b)
            ws = Workspace(
                profile="primary",
                name="owner",
                verified_on=datetime.now(UTC).date(),
                grant=30,
                spend_limit=0,
            )

            async def sibling_call():
                cache_b = Cache(
                    private / "transcribe",
                    Router([ws], lambda _w: asyncio.sleep(0, peer_b)),
                )

                async def media_b(p: int) -> bytes:
                    return f"bp-page-{p}".encode()

                out = []
                for p in range(V2_CREDIT_WINDOW + 1, V2_CREDIT_WINDOW + 7):
                    out.append(await cache_b.recognize(req, p, media_b))
                return out

            sibling_results = asyncio.run(asyncio.wait_for(sibling_call(), timeout=10))
            assert len(sibling_results) == 6
            # Pages 33..36 were already published by A (0 duplicate submits!), 37..38 submitted by B
            assert sorted(submitted_b) == [V2_CREDIT_WINDOW + 5, V2_CREDIT_WINDOW + 6]
        finally:
            release_stdout.set()
        cf.result(timeout=15)
        hf.result(timeout=15)
    text = captured_a.decode("utf-8")
    headers = [line for line in text.splitlines() if line.startswith("## Page ")]
    assert headers == [f"## Page {p}" for p in range(1, total + 1)]


def test_v2_dropped_connection_mid_pipeline_exits_cleanly(
    private, tmp_path, capsysbinary
):
    # 1. Host drops connection after page 1 -> client raises Failure(..., 75) and flushes page 1
    req = Request(protocol=2, kind="pdf", digest="6" * 64, pages=(1, 2, 3))
    c2h_r, c2h_w, h2c_r, h2c_w = _make_os_duplex()

    def dropping_host():
        try:
            send_hello(
                h2c_w,
                Hello(protocol=2, version="0.1.4", cache_root="/c", config_path="/cfg"),
            )
            receive(c2h_r)
            send(
                h2c_w,
                json.dumps(
                    {
                        "page": 1,
                        "result": {
                            "html": "<p>prefix-1</p>",
                            "width": 10,
                            "height": 10,
                        },
                    }
                ).encode(),
            )
        finally:
            c2h_r.close()
            h2c_w.close()

    t = threading.Thread(target=dropping_host)
    t.start()
    try:
        with pytest.raises(Failure) as err:
            exchange(req, tmp_path / "unused.pdf", False, h2c_r, c2h_w)
        assert err.value.code == 75
    finally:
        c2h_w.close()
        h2c_r.close()
        t.join(timeout=10)
    assert b"## Page 1\n\nprefix-1\n" == capsysbinary.readouterr().out

    # 2. Client drops abruptly after page 1 of a 200-page cached v2 stream -> host exits promptly
    big_req = Request(
        protocol=2,
        kind="pdf",
        digest="7" * 64,
        pages=tuple(range(1, 201)),
    )
    _write_cached_pages(private, big_req, big_req.pages, pad=1024)
    env = dict(
        os.environ,
        XDG_CONFIG_HOME=str(private),
        XDG_CACHE_HOME=str(private),
        HOME=str(private),
    )
    proc = subprocess.Popen(
        [sys.executable, "-I", "-m", "transcribe.host"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    try:
        hello = receive_hello(proc.stdout)
        assert hello.protocol == 2
        send(proc.stdin, big_req.model_dump_json().encode())
        _first = receive(proc.stdout)
        t0 = time.monotonic()
        proc.stdout.close()
        proc.stdin.close()
        rc = proc.wait(timeout=10)
        elapsed = time.monotonic() - t0
        stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    assert elapsed < 5.0
    assert rc in (0, 1)
    assert "BrokenPipeError" not in stderr_text and "Traceback" not in stderr_text


@pytest.mark.parametrize("protocol", [1, 2])
def test_host_event_loop_stays_unblocked_during_slow_pipe_write(private, protocol):
    req = Request(
        protocol=protocol, kind="image", digest=f"{protocol}" * 64, pages=(1,)
    )
    key = req.key(1)
    folder = private / "transcribe" / key[:2]
    folder.mkdir(parents=True, exist_ok=True)
    # Incompressible hex payload (~384 KiB) exceeds the 64 KiB OS pipe buffer even with zlib
    chunks = [hashlib.sha512(f"blk-{i}".encode()).hexdigest() for i in range(3072)]
    big_html = "<p>" + "".join(chunks) + "</p>"
    (folder / f"{key}.json").write_text(
        json.dumps(
            {
                "key": key,
                "result": {"html": big_html, "width": 100, "height": 100},
            }
        )
    )
    c2h_r, c2h_w, h2c_r, h2c_w = _make_os_duplex()
    # Read at ~1 MiB/s (~0.38s total) so host.writer blocks across multiple pipe fills
    bps = 1024 * 1024

    def slow_reader():
        try:
            receive_hello(h2c_r)
            send(c2h_w, req.model_dump_json().encode())
            hdr = b""
            while len(hdr) < 4:
                chunk = h2c_r.read(4 - len(hdr))
                if not chunk:
                    return
                hdr += chunk
            rem = struct.unpack(">I", hdr)[0]
            start = time.monotonic()
            got = 0
            while rem > 0:
                chunk = h2c_r.read(min(8192, rem))
                if not chunk:
                    return
                rem -= len(chunk)
                got += len(chunk)
                wait = (start + got / bps) - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            if protocol == 1:
                send(c2h_w, b"")
        finally:
            c2h_w.close()
            h2c_r.close()

    async def run_measured() -> tuple[int, float]:
        stop = asyncio.Event()
        ticks = 0
        max_lag_ms = 0.0

        async def heartbeat():
            nonlocal ticks, max_lag_ms
            while not stop.is_set():
                t0 = time.perf_counter()
                await asyncio.sleep(0.01)
                lag = max(0.0, (time.perf_counter() - t0) - 0.01) * 1000.0
                ticks += 1
                max_lag_ms = max(max_lag_ms, lag)

        hb = asyncio.create_task(heartbeat())
        try:
            await serve(c2h_r, h2c_w)
        finally:
            stop.set()
            await hb
            c2h_r.close()
            h2c_w.close()
        return ticks, max_lag_ms

    rt = threading.Thread(target=slow_reader)
    rt.start()
    try:
        ticks, max_lag_ms = asyncio.run(run_measured())
    finally:
        rt.join(timeout=15)
    assert ticks >= 15, f"event loop froze during slow write (ticks={ticks})"
    assert max_lag_ms < 200.0, f"event loop stalled {max_lag_ms:.1f}ms during write"


def test_v2_channel_rejects_malformed_client_frames_and_empty_media(private):
    folder = private / "transcribe"
    folder.mkdir()
    (folder / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    req = Request(protocol=2, kind="image", digest="8" * 64, pages=(1,))

    class Peer:
        async def remaining(self):
            return Decimal(10)

        async def submit(self, _req, _data):
            return "fc-1"

        async def fetch(self, _handle):
            return {}

    async def connect(_route, _lifetime):
        return Peer()

    # 1. Empty v2 media frame -> code 2
    frames = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    frames.write(struct.pack(">IBI", 5, ord("M"), 1))
    frames.seek(0)
    out = io.BytesIO()
    asyncio.run(serve(frames, out, connect_factory=connect))
    out.seek(0)
    receive_hello(out)
    assert json.loads(receive(out)) == {"kind": "need", "page": 1}
    assert json.loads(receive(out))["code"] == 2

    # 2. Unsolicited media page -> code 1
    frames2 = io.BytesIO()
    send(frames2, req.model_dump_json().encode())
    send_v2_media(frames2, 99, b"wrong-page")
    frames2.seek(0)
    out2 = io.BytesIO()
    asyncio.run(serve(frames2, out2, connect_factory=connect))
    out2.seek(0)
    receive_hello(out2)
    assert json.loads(receive(out2)) == {"kind": "need", "page": 1}
    assert json.loads(receive(out2))["code"] == 1

    # 3. Invalid ACK count (> V2_CREDIT_WINDOW) on cached multi-page v2 request -> code 1
    big_req = Request(
        protocol=2,
        kind="pdf",
        digest="9" * 64,
        pages=tuple(range(1, V2_CREDIT_WINDOW + 3)),
    )
    _write_cached_pages(private, big_req, big_req.pages, pad=64)
    frames3 = io.BytesIO()
    send(frames3, big_req.model_dump_json().encode())
    frames3.write(struct.pack(">IBI", 5, ord("A"), V2_CREDIT_WINDOW + 1))
    frames3.seek(0)
    out3 = io.BytesIO()
    asyncio.run(serve(frames3, out3))
    out3.seek(0)
    receive_hello(out3)
    saw_error = False
    while out3.tell() < len(out3.getvalue()):
        msg = cli_mod.decode_message(receive(out3), protocol=2)
        if getattr(msg, "code", None) == 1:
            saw_error = True
            break
    assert saw_error

    # 4. Excessive ACK credits (> total_pages) while waiting for media -> code 1
    frames4 = io.BytesIO()
    send(frames4, req.model_dump_json().encode())
    send_v2_ack(frames4, 2)
    frames4.seek(0)
    out4 = io.BytesIO()
    asyncio.run(serve(frames4, out4, connect_factory=connect))
    out4.seek(0)
    receive_hello(out4)
    assert json.loads(receive(out4)) == {"kind": "need", "page": 1}
    assert json.loads(receive(out4))["code"] == 1


def test_v2_broken_pipe_cancels_slow_fetch_within_credit_window(
    private, tmp_path, monkeypatch
):
    cfg_dir = private / "transcribe"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.toml").write_text(
        '[[workspace]]\nname="owner"\nprofile="primary"\ngrant=30\nspend_limit=0\n'
        f"verified_on={datetime.now(UTC).date()}\n"
    )
    req = Request(protocol=2, kind="pdf", digest="a" * 64, pages=(1, 2, 3, 4))
    _write_cached_pages(private, req, (1, 2), pad=256)
    monkeypatch.setattr(
        media_mod,
        "payload",
        lambda _path, _req, page: f"slow-page-{page}".encode(),
    )
    fetch_cancelled = threading.Event()

    class SlowFetchPeer:
        def __init__(self) -> None:
            self.calls: dict[str, bytes] = {}

        async def remaining(self) -> Decimal:
            return Decimal(25)

        async def submit(self, request: Request, data: bytes) -> str:
            _ = request
            page = int(data.decode().split("-")[-1])
            cid = f"fc-{page}"
            self.calls[cid] = data
            return cid

        async def fetch(self, call_id: str) -> dict[str, object]:
            _ = call_id
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                fetch_cancelled.set()
                raise
            return {}

    peer = SlowFetchPeer()

    async def connect(_route: Workspace, _lifetime: AsyncExitStack):
        return peer

    class BrokenAfterFirstStdout:
        def __init__(self) -> None:
            self.buffer = self
            self.writes = 0

        def write(self, data: bytes) -> int:
            self.writes += 1
            if self.writes >= 2:
                raise BrokenPipeError("downstream head closed")
            return len(data)

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stdout", BrokenAfterFirstStdout())
    c2h_r, c2h_w, h2c_r, h2c_w = _make_os_duplex()

    def run_host():
        try:
            asyncio.run(serve(c2h_r, h2c_w, connect_factory=connect))
        finally:
            c2h_r.close()
            h2c_w.close()

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        hf = pool.submit(run_host)
        try:
            with pytest.raises(BrokenPipeError):
                exchange(req, tmp_path / "unused.pdf", False, h2c_r, c2h_w)
        finally:
            c2h_w.close()
            h2c_r.close()
        hf.result(timeout=10)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5, f"BrokenPipeError hung {elapsed:.2f}s waiting on slow fetch"
    assert fetch_cancelled.is_set()

import argparse
import asyncio
import hashlib
import io
import json
import os
import signal
import stat
import struct
import subprocess
import sys
import threading
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from decimal import Decimal
from typing import Any

import pytest
from PIL import Image

from tests.fakes.modal_grpc import FakeModalServer
from tests.wire_helpers import (
    hello_frame,
    host_wire_session,
    seed_raw_cache,
    write_workspace_config,
)
from transcribe.billing import Account
from transcribe.cli import main, transcribe
from transcribe.config import Workspace
from transcribe.host import serve
from transcribe.model import APP, OCR, OCR_SETTINGS, Failure, Request
from transcribe.wire import Hello, receive, receive_hello, send


@pytest.fixture
def private(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    return tmp_path


class _StubPeer:
    def __init__(self, html: str = "<p>ok</p>") -> None:
        self.html = html
        self.uploads: list[bytes] = []
        self._digests: dict[str, str] = {}

    async def remaining(self) -> Decimal:
        return Decimal(10)

    async def submit(self, request: Request, data: bytes) -> str:
        self.uploads.append(data)
        handle = f"fc-{len(self.uploads)}"
        self._digests[handle] = hashlib.sha256(data).hexdigest()
        return handle

    async def fetch(self, call_id: str) -> dict[str, Any]:
        return {
            "width": 40,
            "height": 50,
            "html": self.html,
            "provenance": {
                "app": APP,
                "settings": OCR_SETTINGS,
                "revision": OCR,
                "sha256": self._digests[call_id],
            },
        }


def _run_serve(
    req: Request,
    *extra: bytes,
    connect_factory: Callable[[Workspace, AsyncExitStack], Awaitable[Account]]
    | None = None,
) -> tuple[Hello, list[dict[str, Any]]]:
    frames = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    for chunk in extra:
        send(frames, chunk)
    frames.seek(0)
    out = io.BytesIO()
    asyncio.run(serve(frames, out, connect_factory=connect_factory))
    end = out.tell()
    out.seek(0)
    hello = receive_hello(out)
    replies: list[dict[str, Any]] = []
    while out.tell() < end:
        replies.append(json.loads(receive(out)))
    return hello, replies


def test_replay_only_the_selected_pages_without_config(private):
    req = Request(protocol=1, kind="pdf", digest="9" * 64, pages=(3, 7))
    for page in req.pages:
        seed_raw_cache(
            private / "transcribe",
            req,
            page,
            {"html": f"á {page}", "width": 12, "height": 20},
        )
    hello, replies = _run_serve(req, *(b"" for _ in req.pages))
    assert hello.protocol == 1
    assert hello.cache_root == str(private / "transcribe")
    for page, body in zip(req.pages, replies, strict=True):
        assert body["page"] == page
        assert body["result"]["html"] == f"á {page}"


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
    unconfigured = Request(
        protocol=1,
        kind="speech",
        audio_format="flac",
        lang="en",
        digest="f" * 64,
        pages=(1,),
        scope=None,
    )
    _, replies = _run_serve(unconfigured)
    assert len(replies) == 1
    assert replies[0]["code"] == 77
    assert "no authorized workspace" in replies[0]["message"]

    write_workspace_config(private)
    forbidden = Request(
        protocol=1,
        kind="speech",
        audio_format="flac",
        lang="en",
        digest="f" * 64,
        pages=(1,),
        scope=(),
    )
    seed_raw_cache(
        private / "transcribe",
        forbidden,
        1,
        {"language": "en", "segments": []},
    )

    async def forbid_connect(route: Workspace, lifetime: AsyncExitStack) -> Account:
        raise AssertionError("must not connect")

    _, replies = _run_serve(forbidden, connect_factory=forbid_connect)
    assert len(replies) == 1
    assert replies[0]["code"] == 77
    assert "forbids" in replies[0]["message"]


def test_cold_handshake_and_verified_reuse(private):
    cfg = write_workspace_config(private)
    media = b"unique synthetic payload"
    peer = _StubPeer("<p>marker</p>")

    async def connect(route: Workspace, lifetime: AsyncExitStack) -> Account:
        assert route.name == "owner"
        return peer

    req = Request(protocol=1, kind="image", digest="d" * 64, pages=(1,))
    _, cold = _run_serve(req, media, b"", connect_factory=connect)
    assert len(cold) == 2
    assert cold[0] == {"kind": "need", "page": 1}
    assert cold[1]["result"]["html"] == "<p>marker</p>"
    assert peer.uploads == [media]

    cfg.unlink()
    _, warm = _run_serve(req, b"", connect_factory=connect)
    assert len(warm) == 1
    assert warm[0]["result"]["html"] == "<p>marker</p>"
    assert peer.uploads == [media]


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
    _, replies = _run_serve(req)
    assert len(replies) == 1
    assert replies[0]["code"] == 1 and key in replies[0]["message"]
    assert path.read_bytes() == bad


def test_unmapped_helper_exceptions_and_teardown_warning(private, capsys):
    write_workspace_config(private)
    req = Request(protocol=1, kind="image", digest="e" * 64, pages=(1,))

    async def exploding_connect(route: Workspace, lifetime: AsyncExitStack) -> Account:
        raise RuntimeError("unexpected internal bug")

    _, replies = _run_serve(req, connect_factory=exploding_connect)
    assert len(replies) == 1
    assert replies[0]["code"] == 1 and "RuntimeError" in replies[0]["message"]

    # Teardown error after complete output must not emit an Error frame
    async def flaky_close() -> None:
        raise RuntimeError("socket already closed")

    async def connect_with_bad_close(
        route: Workspace, lifetime: AsyncExitStack
    ) -> Account:
        lifetime.push_async_callback(flaky_close)
        return _StubPeer("<p>done</p>")

    _, replies2 = _run_serve(
        req, b"teardown-ok", b"", connect_factory=connect_with_bad_close
    )
    assert len(replies2) == 2
    assert replies2[0] == {"kind": "need", "page": 1}
    assert replies2[1]["result"]["html"] == "<p>done</p>"
    assert "teardown warning" in capsys.readouterr().err


@pytest.mark.parametrize("code", [75, 77])
def test_teardown_cannot_replace_workspace_refusal(private, capsys, code):
    write_workspace_config(private)
    req = Request(protocol=1, kind="image", digest="4" * 64, pages=(1,))

    def bad_close():
        raise RuntimeError("close failed")

    async def refuse(route: Workspace, lifetime: AsyncExitStack) -> Account:
        lifetime.callback(bad_close)
        raise Failure("workspace unavailable", code)

    _, replies = _run_serve(req, connect_factory=refuse)
    (error,) = replies
    assert error["code"] == code
    assert "unit 1" in error["message"]
    assert "teardown warning" in capsys.readouterr().err


@pytest.mark.parametrize(
    "shutdown", ["interrupt", "disconnect", "disconnect_then_term"]
)
def test_host_shutdown_recovers_accepted_call(tmp_path, shutdown):
    write_workspace_config(tmp_path / ".config")
    env = {"HOME": str(tmp_path)}
    cmd = [sys.executable, "-m", "transcribe.host"]
    # After disconnect the second media request hits EPIPE while page 1 is saving.
    pages = (1, 2) if shutdown == "disconnect_then_term" else (1,)
    req = Request(protocol=1, kind="pdf", digest="6" * 64, pages=pages)
    accepted = threading.Event()
    release = threading.Event()

    def hold_reply(_record):
        accepted.set()
        assert release.wait(15)

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        srv.service.on_submit = hold_reply
        with subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            try:
                assert proc.stdin is not None and proc.stdout is not None
                receive_hello(proc.stdout)
                send(proc.stdin, req.model_dump_json().encode())
                assert json.loads(receive(proc.stdout)) == {"kind": "need", "page": 1}
                if shutdown != "interrupt":
                    proc.stdout.close()
                send(proc.stdin, b"accepted")
                assert accepted.wait(10)
                if shutdown != "disconnect":
                    sig = signal.SIGINT if shutdown == "interrupt" else signal.SIGTERM
                    for _ in range(2):
                        proc.send_signal(sig)
                        with pytest.raises(subprocess.TimeoutExpired):
                            proc.wait(timeout=0.15)
                release.set()
                out, err = proc.communicate(timeout=10)
                assert proc.returncode == 1
                assert not out and not err
            finally:
                release.set()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)

        (call,) = srv.service.accepted
        assert call.data == b"accepted"
        key = req.key(1)
        path = tmp_path / ".cache/transcribe" / key[:2] / f"{key}.json"
        entry = json.loads(path.read_bytes())
        if shutdown == "disconnect":
            assert "result" in entry
        else:
            assert entry["call"] == call.call_id
            assert call.fetches == 0
        with host_wire_session(cmd, env) as (stdin, stdout):
            receive_hello(stdout)
            retry = req.model_copy(update={"pages": (1,)})
            send(stdin, retry.model_dump_json().encode())
            assert call.sha256[:8] in json.loads(receive(stdout))["result"]["html"]
            send(stdin, b"")
        assert call.fetches == 1
        assert srv.service.submit_attempts == len(srv.service.accepted) == 1


@pytest.mark.parametrize("teardown_raises", [False, True])
def test_serve_cancellation_completes_teardown_without_error_frame(
    private, capsys, teardown_raises
):
    write_workspace_config(private)
    req = Request(protocol=1, kind="image", digest="7" * 64, pages=(1,))
    frames = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    send(frames, b"cancel-me")
    frames.seek(0)
    out = io.BytesIO()

    async def scenario() -> bool:
        in_fetch = asyncio.Event()
        closed = False

        class BlockingPeer(_StubPeer):
            async def fetch(self, call_id: str) -> dict[str, Any]:
                in_fetch.set()
                await asyncio.Event().wait()
                pytest.fail("fetch should be cancelled")

        async def close_cb() -> None:
            nonlocal closed
            await asyncio.sleep(0)
            closed = True
            if teardown_raises:
                raise RuntimeError("close during cancel")

        async def connect(route: Workspace, lifetime: AsyncExitStack) -> Account:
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

    write_workspace_config(private)
    req = Request(protocol=1, kind="image", digest="8" * 64, pages=(1,))
    frames = io.BytesIO()
    send(frames, req.model_dump_json().encode())
    frames.seek(0)
    out = io.BytesIO()

    async def interrupt_connect(route: Workspace, lifetime: AsyncExitStack) -> Account:
        raise RemoteCancellation("input cancelled")

    with pytest.raises(RemoteCancellation, match="input cancelled"):
        asyncio.run(serve(frames, out, connect_factory=interrupt_connect))
    out.seek(0)
    receive_hello(out)
    assert out.read() == b""


def test_empty_media_and_invalid_ack_rejected_by_channel(private):
    write_workspace_config(private)
    req = Request(protocol=1, kind="image", digest="c" * 64, pages=(1,))

    async def connect(route: Workspace, lifetime: AsyncExitStack) -> Account:
        return _StubPeer()

    # Empty media frame -> code 2
    _, replies = _run_serve(req, b"", connect_factory=connect)
    assert len(replies) == 2
    assert replies[0] == {"kind": "need", "page": 1}
    assert replies[1]["code"] == 2

    # Non-empty ack after cache hit -> code 1
    seed_raw_cache(
        private / "transcribe",
        req,
        1,
        {"html": "<p>ok</p>", "width": 5, "height": 5},
    )
    _, replies2 = _run_serve(req, b"bad-ack")
    assert len(replies2) == 2
    assert replies2[0]["page"] == 1
    assert replies2[1]["code"] == 1


def test_real_os_pipe_unbuffered_env_scrub_permissions_and_cache_hit(
    tmp_path, monkeypatch, capsysbinary
):
    home = tmp_path / "home"
    home.mkdir()
    write_workspace_config(home / ".config")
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
        img_bytes = img_path.read_bytes()
        req = Request(
            protocol=1,
            digest=hashlib.sha256(img_bytes).hexdigest(),
            kind="image",
            pages=(1,),
        )
        with host_wire_session(
            [sys.executable, "-m", "transcribe.host"], env, umask=0o022
        ) as (stdin, stdout):
            hello = receive_hello(stdout)
            assert hello.cache_root == str(home / ".cache/transcribe")
            send(stdin, req.model_dump_json().encode())
            assert json.loads(receive(stdout)) == {"kind": "need", "page": 1}
            send(stdin, img_bytes)
            done = json.loads(receive(stdout))
            send(stdin, b"")
        assert "page " in done["result"]["html"]
        assert len(srv.service.accepted) == 1
        assert srv.service.accepted[0].workspace == "owner"
        assert srv.service.accepted[0].sha256 == req.digest

        key = req.key(1)
        cache_file = home / ".cache/transcribe" / key[:2] / f"{key}.json"
        for path in (
            cache_file,
            cache_file.with_suffix(".lock"),
            cache_file.parent,
            home / ".cache",
        ):
            assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0

        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))
        args = argparse.Namespace(
            file=str(img_path), pages=None, lang=None, jsonl=False
        )
        transcribe(args)
        out = capsysbinary.readouterr().out.decode()
        assert "page " in out and len(srv.service.accepted) == 1


@pytest.mark.parametrize(
    "bad_config", ["[broken", 'loglevel = "bad"', "log_pattern = 5"]
)
def test_malformed_modal_config_keeps_policy_frame_clean(tmp_path, bad_config):
    write_workspace_config(tmp_path / ".config")
    req = Request(protocol=1, kind="image", digest="3" * 64, pages=(1,))
    with FakeModalServer(tmp_path) as srv:
        toml = srv.write_modal_toml(tmp_path)
        toml.write_text(
            toml.read_text().replace("[primary]", f"[primary]\n{bad_config}")
        )
        with host_wire_session(
            [sys.executable, "-m", "transcribe.host"], {"HOME": str(tmp_path)}
        ) as (stdin, stdout):
            receive_hello(stdout)
            send(stdin, req.model_dump_json().encode())
            assert json.loads(receive(stdout))["code"] == 77
        assert not srv.service.lookups and not srv.service.billing_reads
        assert not srv.service.accepted


@pytest.mark.parametrize("shutdown", ["disconnect", "interrupt"])
def test_host_shutdown_while_waiting_for_request(tmp_path, shutdown):
    with subprocess.Popen(
        [sys.executable, "-m", "transcribe.host"],
        env={"HOME": str(tmp_path)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        assert proc.stdout is not None
        receive_hello(proc.stdout)
        if shutdown == "interrupt":
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=5)
            assert proc.stdout.read() == b""
        else:
            proc.stdout.close()
        _, err = proc.communicate(timeout=10)
        assert proc.returncode == 1
        assert err == b""


@pytest.mark.parametrize(
    "packet,banner",
    [
        ("No distribución\r\n".encode() + hello_frame(), "No distribución"),
        ("No distribución\r\n".encode("utf-16-le") + hello_frame(), "No distribución"),
        (b"T!", "T!"),
    ],
)
def test_cli_rejects_banner_while_host_waits_for_request(
    private, monkeypatch, capsysbinary, packet, banner
):
    photo = private / "p.png"
    Image.new("RGB", (8, 8), "red").save(photo)
    observed = private / "request"
    helper = (
        "import os, select, sys\n"
        "from pathlib import Path\n"
        f"os.write(1, {packet!r})\n"
        "ready, _, _ = select.select([0], [], [], 3)\n"
        "Path(sys.argv[1]).write_bytes(os.read(0, 1) if ready else b'timed out')\n"
    )
    command = [sys.executable, "-c", helper, str(observed)]
    monkeypatch.setattr("transcribe.cli.helper_command", lambda cfg: command)
    monkeypatch.setattr(sys, "argv", ["transcribe", str(photo)])
    assert main() == 75
    assert observed.read_bytes() == b""
    captured = capsysbinary.readouterr()
    assert captured.out == b""
    assert captured.err.decode().strip().endswith(banner)


def test_cli_transcribe_lifecycle_stand_in_helpers(tmp_path, monkeypatch, capsys):
    photo = tmp_path / "p.png"
    Image.new("RGB", (8, 8), "red").save(photo, format="PNG")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    banner_script = tmp_path / "banner.py"
    banner_script.write_text(
        'import sys; sys.stdout.buffer.write("No distro\\r\\n".encode("utf-16-le")); sys.exit(255)\n'
    )
    args = argparse.Namespace(file=str(photo), pages=None, lang=None, jsonl=False)
    with pytest.raises(Failure, match="No distro") as err:
        transcribe(args, command=[sys.executable, str(banner_script)])
    assert err.value.code == 75

    nonzero_script = tmp_path / "nonzero.py"
    nonzero_script.write_text(
        "import json, os, sys\n"
        "from transcribe.wire import receive, send\n"
        f"os.write(1, {hello_frame()!r})\n"
        "receive(sys.stdin.buffer)\n"
        'send(sys.stdout.buffer, json.dumps({"page": 1, "result": {"html": "<p>ok</p>", "width": 8, "height": 8}}).encode())\n'
        "receive(sys.stdin.buffer, 0)\n"
        "sys.exit(3)\n"
    )
    transcribe(args, command=[sys.executable, str(nonzero_script)])
    assert "warning: WSL helper exited 3" in capsys.readouterr().err

    # Change the source after the snapshot but before the helper requests pixels.
    mutator = tmp_path / "mutate.py"
    mutator.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "from transcribe.wire import receive, send\n"
        f"os.write(1, {hello_frame()!r})\n"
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

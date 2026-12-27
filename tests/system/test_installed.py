"""Offline installed-wheel system tests (client-only + full host with loopback Modal gRPC)."""

import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import threading
import wave
import zipfile
from array import array
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

import pytest
from grpclib.const import Status
from PIL import Image

from tests.fakes.modal_grpc import CallRecord, FakeModalServer, default_handler
from tests.wire_helpers import (
    host_wire_session,
    seed_raw_cache,
    write_workspace_config,
)
from transcribe.model import Kind, Request
from transcribe.wire import receive, receive_hello, send

pytestmark = pytest.mark.timeout(240)


def _built_wheel() -> Path:
    wheel = (
        Path("dist")
        / f"transcribe_filter-{version('transcribe-filter')}-py3-none-any.whl"
    )
    assert wheel.is_file(), "Run uv build --wheel first"
    return wheel.resolve()


@pytest.fixture(scope="session")
def installed_envs(tmp_path_factory):
    """Build two isolated offline venvs from the wheel: client-only (no modal) and host (with modal)."""
    wheel = _built_wheel()

    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
    assert not any(
        n.startswith(("tests/", "probes/", ".audit/", "workers/", "skill/"))
        for n in names
    ), f"unexpected files in wheel: {names}"

    constraints = tmp_path_factory.mktemp("constraints") / "constraints.txt"
    subprocess.run(
        [
            "uv",
            "export",
            "--offline",
            "--locked",
            "--no-dev",
            "--extra",
            "host",
            "--no-emit-project",
            "--no-hashes",
            "-o",
            str(constraints),
        ],
        check=True,
    )

    def install_venv(name: str, spec: str) -> Path:
        prefix = tmp_path_factory.mktemp(name)
        subprocess.run(
            ["uv", "venv", "--no-project", "--python", sys.executable, str(prefix)],
            check=True,
        )
        py = prefix / "bin/python"
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--offline",
                "-c",
                str(constraints),
                "--python",
                str(py),
                spec,
            ],
            check=True,
        )
        mod = subprocess.check_output(
            [py, "-I", "-c", "import transcribe; print(transcribe.__file__)"],
            text=True,
            cwd=prefix,
        )
        assert Path(mod.strip()).is_relative_to(prefix)
        return prefix

    client = install_venv("client-install", str(wheel))
    host = install_venv("host-install", f"{wheel}[host]")
    subprocess.run([host / "bin/python", "-I", "-c", "import modal"], check=True)
    missing = subprocess.run(
        [client / "bin/python", "-I", "-c", "import modal"],
        capture_output=True,
        check=False,
    )
    assert missing.returncode != 0
    assert b"ModuleNotFoundError: No module named 'modal'" in missing.stderr
    return {
        "client": client / "bin/transcribe",
        "host_cli": host / "bin/transcribe",
        "host_bin": host / "bin/transcribe-host",
    }


@pytest.fixture
def invoke(installed_envs, tmp_path):
    def call(*args, data=None, binary=None, extra_env=None, stdout=subprocess.PIPE):
        env = {
            "HOME": str(tmp_path),
            "PATH": os.environ["PATH"],
            "LANG": "C.UTF-8",
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [binary or installed_envs["client"], *args],
            input=data,
            stdout=stdout,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env=env,
            timeout=90,
            check=False,
        )

    return call


def _file_request(path: Path, kind: Kind, pages: tuple[int, ...] = (1,)) -> Request:
    return Request(
        protocol=1,
        digest=hashlib.sha256(path.read_bytes()).hexdigest(),
        kind=kind,
        audio_format="flac" if kind == "speech" else None,
        pages=pages,
    )


def _make_pdf(path: Path) -> Path:
    images = [Image.new("RGB", (100, 90), color) for color in ("red", "white", "green")]
    images[0].save(path, format="PDF", save_all=True, append_images=images[1:])
    return path


def _pdf_marker(call: CallRecord) -> tuple[int, str]:
    with Image.open(io.BytesIO(call.data)) as image:
        pixel = image.convert("RGB").getpixel((image.width // 2, image.height // 2))
    # Pillow embeds JPEGs in the PDF, so allow small channel rounding errors.
    colors = [(255, 0, 0), (255, 255, 255), (0, 128, 0)]
    for page, color in enumerate(colors, 1):
        if pixel == pytest.approx(color, abs=3):
            return page, f"page {call.sha256[:8]} rgb={pixel}"
    raise AssertionError(f"unexpected PDF page color {pixel}")


def _check_pages(stdout: bytes, pages: list[int], markers: dict[int, str]):
    records = [json.loads(line) for line in stdout.splitlines()]
    assert [r["page"] for r in records] == pages
    for record, page in zip(records, pages, strict=True):
        assert record["text"] == markers[page]
        assert markers[page] in record["html"]
    return records


def _make_wav(path: Path, seconds: int = 2, *, silent: bool = False) -> Path:
    samples = array("h", [0] * (16000 * seconds))
    if not silent:
        for i in range(4000, 8000):
            samples[i] = 8000 if (i % 40) < 20 else -8000
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(samples.tobytes())
    return path


@pytest.fixture
def book(tmp_path):
    pdf = _make_pdf(tmp_path / "á course")
    req = _file_request(pdf, "pdf", (1, 2, 3))
    cache_root = tmp_path / ".cache/transcribe"
    for page, text in enumerate(("primera edición", "", "third"), 1):
        raw = f"<div data-label='Text'><p>{text}</p></div>"
        seed_raw_cache(
            cache_root,
            req,
            page,
            {"html": raw, "width": 420, "height": 380, "warnings": []},
        )
    return pdf


def test_pipes_and_format_change_without_modal_installed(invoke, book):
    out = invoke("--pages", "3,1-2,2", book, extra_env={"LANG": "C"})
    assert out.returncode == 0, out.stderr
    headers = subprocess.check_output(["rg", "^## Page"], input=out.stdout)
    assert headers.splitlines() == [b"## Page 1", b"## Page 2", b"## Page 3"]
    assert "primera edición" in out.stdout.decode()
    records = invoke("--jsonl", "--pages", "1,3", "-", data=book.read_bytes())
    assert records.returncode == 0, records.stderr
    pages = subprocess.check_output(["jq", "-c", ".page"], input=records.stdout)
    assert pages.splitlines() == [b"1", b"3"]
    assert len(records.stdout.splitlines()) == 2


def test_version_flag_and_host_entry_point_direct(installed_envs, invoke, tmp_path):
    expected = version("transcribe-filter")
    assert expected != "0.0.0"
    ver = invoke("--version")
    assert ver.returncode == 0
    assert ver.stdout.strip() == f"transcribe {expected}".encode()

    with host_wire_session(
        [installed_envs["host_bin"]],
        {"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
        timeout=15,
    ) as (stdin, stdout):
        hello = receive_hello(stdout)
        assert hello.protocol == 1
        assert hello.version == expected
        assert hello.cache_root == str(tmp_path / ".cache/transcribe")
        req = Request(protocol=1, digest="a" * 64, kind="image", pages=(1,))
        seed_raw_cache(
            tmp_path / ".cache/transcribe",
            req,
            1,
            {"html": "<p>cached</p>", "width": 8, "height": 8},
        )
        send(stdin, req.model_dump_json().encode())
        done = json.loads(receive(stdout))
        assert done["result"]["html"] == "<p>cached</p>"
        send(stdin, b"")


def test_cold_pdf_image_and_delayed_video_journeys_via_loopback_modal(
    installed_envs, invoke, tmp_path
):
    host_cli = installed_envs["host_cli"]
    cfg_path = write_workspace_config(tmp_path / ".config")
    pdf = _make_pdf(tmp_path / "cold.pdf")
    photo = tmp_path / "photo.png"
    Image.new("RGB", (32, 24), "blue").save(photo, format="PNG")

    wav = _make_wav(tmp_path / "voice.wav")
    mkv = tmp_path / "delayed.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=5:d=4",
            "-itsoffset",
            "2",
            "-i",
            str(wav),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "ffv1",
            "-c:a",
            "flac",
            str(mkv),
        ],
        check=True,
    )

    with FakeModalServer(tmp_path) as srv:
        modal_toml = srv.write_modal_toml(tmp_path)

        md = invoke(pdf, binary=host_cli)
        assert md.returncode == 0, md.stderr
        assert srv.service.submit_attempts == len(srv.service.accepted) == 3
        markers = dict(_pdf_marker(call) for call in srv.service.accepted)
        assert markers.keys() == {1, 2, 3}
        assert md.stdout.decode() == "\n".join(
            f"## Page {page}\n\n{markers[page]}\n" for page in (1, 2, 3)
        )
        cache_files = list((tmp_path / ".cache/transcribe").rglob("*.json"))
        assert len(cache_files) == 3
        assert all(stat.S_IMODE(f.stat().st_mode) & 0o077 == 0 for f in cache_files)

        renamed = pdf.rename(tmp_path / "renamed.pdf")
        cfg_path.unlink()
        modal_toml.unlink()
        lookups_before = len(srv.service.lookups)
        billing_before = len(srv.service.billing_reads)
        renamed_replay = invoke("--jsonl", "--pages", "1,3", renamed, binary=host_cli)
        assert renamed_replay.returncode == 0, renamed_replay.stderr
        stdin_replay = invoke(
            "--jsonl", "--pages", "1,3", "-", data=renamed.read_bytes(), binary=host_cli
        )
        assert stdin_replay.returncode == 0, stdin_replay.stderr
        assert stdin_replay.stdout == renamed_replay.stdout
        _check_pages(renamed_replay.stdout, [1, 3], markers)
        assert srv.service.submit_attempts == len(srv.service.accepted) == 3
        assert len(srv.service.lookups) == lookups_before
        assert len(srv.service.billing_reads) == billing_before

        write_workspace_config(tmp_path / ".config")
        srv.write_modal_toml(tmp_path)
        im_res = invoke(photo, binary=host_cli)
        assert im_res.returncode == 0, im_res.stderr
        assert b"## Page" not in im_res.stdout and b"page " in im_res.stdout

        vid_res = invoke("--jsonl", "--lang", "es", mkv, binary=host_cli)
        assert vid_res.returncode == 0, vid_res.stderr
        rec = json.loads(vid_res.stdout)
        assert rec["language"] == "es"
        assert rec["start"] == pytest.approx(2.0, abs=0.01)
        assert rec["words"][0]["start"] == pytest.approx(2.0, abs=0.01)
        assert len(srv.service.accepted) == 5
        assert srv.service.accepted[4].data.startswith(b"fLaC")
        assert len(srv.service.accepted[4].data) < 2 * 16000 * 2

        silent_wav = _make_wav(tmp_path / "silent.wav", seconds=1, silent=True)

        def silent_handler(call):
            reply = default_handler(call)
            reply.update(language=None, segments=[], warnings=["no speech detected"])
            if stale_settings:
                reply["provenance"]["settings"] = (
                    "pcm16/16k/mono/whisperx3.8.6/large-v3/fp16/16/align-en-7a889657-es-272a92b1"
                )
            return reply

        stale_settings = True
        srv.service.handler = silent_handler
        stale = invoke(silent_wav, binary=host_cli)
        assert stale.returncode == 75 and stale.stdout == b""
        assert b"redeploy" in stale.stderr
        key = _file_request(silent_wav, "speech").key(1)
        entry = tmp_path / ".cache/transcribe" / key[:2] / f"{key}.json"
        failed = json.loads(entry.read_bytes())
        assert failed["code"] == 75 and "result" not in failed

        stale_settings = False
        sil = invoke(silent_wav, binary=host_cli)
        assert len(srv.service.accepted) == 7
        assert sil.returncode == 0 and sil.stdout == b""
        assert b"no speech detected" in sil.stderr


@pytest.mark.parametrize(
    ("status", "error", "message"),
    [
        (0, "No space left on device", b"disk space"),
        (1, "No space left on device", b"disk space"),
        (0, "Disk quota exceeded", b"cannot write temporary FLAC"),
    ],
)
def test_write_failure_never_submits_partial_audio(
    installed_envs, invoke, tmp_path, status, error, message
):
    write_workspace_config(tmp_path / ".config")
    wav = _make_wav(tmp_path / "voice.wav")
    encoder = tmp_path / "ffmpeg"
    encoder.write_text(
        '#!/bin/sh\nPATH=${PATH#*:} ffmpeg "$@" || exit $?\n'
        f'echo "Error writing trailer: {error}" >&2\nexit {status}\n'
    )
    encoder.chmod(0o755)
    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        result = invoke(
            wav,
            binary=installed_envs["host_cli"],
            extra_env={"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        )
        assert result.returncode == 1 and result.stdout == b""
        assert message in result.stderr
        assert not srv.service.accepted


def test_concurrent_installed_clients_deduplicate_overlapping_page(
    installed_envs, invoke, tmp_path
):
    host_cli = installed_envs["host_cli"]
    write_workspace_config(tmp_path / ".config")
    pdf = _make_pdf(tmp_path / "overlap.pdf")

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        gate_hit = threading.Event()
        page3_submitted = threading.Event()
        release = threading.Event()

        def on_submit(rec):
            page, _ = _pdf_marker(rec)
            if page == 2:
                srv.service.fetch_gate_events[rec.call_id] = release
                gate_hit.set()
            elif page == 3:
                page3_submitted.set()

        srv.service.on_submit = on_submit
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                first = pool.submit(
                    invoke, "--jsonl", "--pages", "1-2", pdf, binary=host_cli
                )
                assert gate_hit.wait(timeout=20), "page 2 was never submitted"
                second = pool.submit(
                    invoke, "--jsonl", "--pages", "2-3", pdf, binary=host_cli
                )
                assert page3_submitted.wait(timeout=20), (
                    "page 3 did not progress while page 2 was held"
                )
            finally:
                release.set()
            p1, p2 = first.result(), second.result()

        assert p1.returncode == 0, p1.stderr
        assert p2.returncode == 0, p2.stderr
        assert srv.service.submit_attempts == len(srv.service.accepted) == 3
        markers = dict(_pdf_marker(call) for call in srv.service.accepted)
        assert markers.keys() == {1, 2, 3}
        recs1 = _check_pages(p1.stdout, [1, 2], markers)
        recs2 = _check_pages(p2.stdout, [2, 3], markers)
        assert recs1[1] == recs2[0]
        assert b"waiting for another caller's result" in p2.stderr


def test_installed_spend_policy_and_provenance(installed_envs, invoke, tmp_path):
    host_cli = installed_envs["host_cli"]
    restricted = tmp_path / "private-course"
    restricted.mkdir()
    forbidden = tmp_path / "forbidden-course"
    forbidden.mkdir()
    write_workspace_config(
        tmp_path / ".config",
        workspaces=(("primary", "owner"), ("alt", "alt")),
        rules=(
            f'[[rule]]\npath = "{restricted}"\nallow = ["alt"]\n\n'
            f'[[rule]]\npath = "{forbidden}"\nallow = []\n'
        ),
    )
    img = restricted / "page.png"
    Image.new("RGB", (20, 20), "green").save(img, format="PNG")
    denied_img = forbidden / "secret.png"
    Image.new("RGB", (20, 20), "black").save(denied_img, format="PNG")

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)

        denied = invoke(denied_img, binary=host_cli)
        assert denied.returncode == 77 and denied.stdout == b""
        assert b"policy" in denied.stderr
        assert len(srv.service.lookups) == 0
        assert len(srv.service.billing_reads) == 0
        assert len(srv.service.accepted) == 0

        ok = invoke(img, binary=host_cli)
        assert ok.returncode == 0, ok.stderr
        assert [c.workspace for c in srv.service.accepted] == ["alt"]

        img2 = tmp_path / "p2.png"
        Image.new("RGB", (20, 20), "yellow").save(img2, format="PNG")
        srv.set_credit("owner", Decimal("0.10"))
        srv.set_credit("alt", Decimal("0.10"))
        low = invoke(img2, binary=host_cli)
        assert low.returncode == 75 and low.stdout == b""
        assert len(srv.service.accepted) == 1
        srv.set_credit("owner", Decimal("25.00"))
        srv.set_credit("alt", Decimal("25.00"))

        def stale_handler(call):
            reply = default_handler(call)
            reply["html"] = "<p>stale</p>"
            reply["provenance"]["settings"] = "outdated-settings"
            return reply

        srv.service.handler = stale_handler
        accepted_before = len(srv.service.accepted)
        mismatch = invoke(img2, binary=host_cli)
        assert mismatch.returncode == 75 and mismatch.stdout == b""
        assert b"redeploy" in mismatch.stderr
        assert len(srv.service.accepted) == accepted_before + 1
        key2 = _file_request(img2, "image").key(1)
        entry2_raw = (
            tmp_path / ".cache/transcribe" / key2[:2] / f"{key2}.json"
        ).read_text(encoding="utf-8")
        assert "stale" not in entry2_raw
        entry2 = json.loads(entry2_raw)
        assert entry2["code"] == 75 and "attempt" in entry2 and "result" not in entry2
        srv.service.handler = default_handler
        fixed = invoke(img2, binary=host_cli)
        assert fixed.returncode == 0, fixed.stderr
        assert b"page " in fixed.stdout
        assert len(srv.service.accepted) == accepted_before + 2


@pytest.mark.parametrize("accepted", [True, False], ids=["accepted", "rejected"])
def test_lost_reply_blocks_until_confirmed_rejection(
    installed_envs, invoke, tmp_path, accepted
):
    host_cli = installed_envs["host_cli"]
    write_workspace_config(
        tmp_path / ".config", workspaces=(("primary", "owner"), ("alt", "alt"))
    )
    image = tmp_path / "purple.png"
    Image.new("RGB", (20, 20), "purple").save(image)
    key = _file_request(image, "image").key(1)
    receipt = tmp_path / ".cache/transcribe" / key[:2] / f"{key}.json"
    lock = receipt.with_suffix(".lock")
    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        owner = srv.service.workspaces["owner"]
        if accepted:
            owner.accept_then_drop = True
        else:
            owner.submit_error = (Status.UNAVAILABLE, "lost before acceptance")
        lost = invoke(image, binary=host_cli)
        assert lost.returncode == 1 and lost.stdout == b""
        assert b"uncertain" in lost.stderr and b"owner" in lost.stderr
        attempts = srv.service.submit_attempts
        assert attempts > 0 and len(srv.service.accepted) == int(accepted)
        pending = json.loads(receipt.read_bytes())
        assert pending["key"] == key and pending["workspace"] == "owner"
        assert pending["call"] is None and "result" not in pending
        inode = lock.stat().st_ino

        owner.accept_then_drop = False
        owner.submit_error = None
        blocked = invoke(image, binary=host_cli)
        assert blocked.returncode == 1 and blocked.stdout == b""
        assert b"unresolved" in blocked.stderr and b"owner" in blocked.stderr
        assert json.loads(receipt.read_bytes()) == pending
        assert lock.stat().st_ino == inode
        assert srv.service.submit_attempts == attempts
        assert len(srv.service.accepted) == int(accepted)

        if not accepted:
            receipt.rename(tmp_path / "rejected.json")
            recovered = invoke(image, binary=host_cli)
            assert recovered.returncode == 0, recovered.stderr
            assert b"rgb=(128, 0, 128)" in recovered.stdout
            assert lock.stat().st_ino == inode
            assert len(srv.service.accepted) == 1


@pytest.fixture
def v013_image(tmp_path):
    # Frozen input and key from 0.1.3 (f4abad9), independent of today's encoder and key.
    image = tmp_path / "red.png"
    image.write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000002000000020802000000fdd49a73"
            "0000001649444154789c63fccfc0c0c0c0c0c4c0c0c0c0c000000d1d01036ac29be9"
            "0000000049454e44ae426082"
        )
    )
    key = "3dae93ad891e92433e3a3f6bda479d78688a6eeda66431b1aa65a80542976f2d"
    path = tmp_path / ".cache/transcribe/3d" / f"{key}.json"
    path.parent.mkdir(parents=True)
    return image, path


def test_v013_complete_without_credentials(invoke, v013_image):
    image, path = v013_image
    result = {"html": "<p>archived</p>", "width": 2, "height": 2, "warnings": []}
    path.write_text(json.dumps({"key": path.stem, "result": result}))
    hit = invoke(image)
    assert hit.returncode == 0, hit.stderr
    assert hit.stdout == b"archived\n"


@pytest.mark.parametrize("case", ["no-id", "old-worker", "current-worker"])
def test_v013_pending_recovery(installed_envs, invoke, tmp_path, v013_image, case):
    image, path = v013_image
    call_id = None if case == "no-id" else "fc-013"
    pending = {"key": path.stem, "workspace": "alt", "call": call_id}
    path.write_text(json.dumps(pending))
    write_workspace_config(
        tmp_path / ".config", workspaces=(("primary", "owner"), ("alt", "alt"))
    )
    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        data = image.read_bytes()
        layout = {"html": "<p>old worker</p>", "width": 2, "height": 2, "warnings": []}
        call = CallRecord(
            call_id="fc-013",
            workspace="alt",
            app_name="transcribe-v1",
            worker="OCR",
            lang="auto",
            data=data,
            sha256=hashlib.sha256(data).hexdigest(),
            blob_backed=False,
            reply=layout if case == "old-worker" else None,
        )
        srv.service.calls[call.call_id] = call
        resumed = invoke(image, binary=installed_envs["host_cli"])
        assert srv.service.submit_attempts == 0 and not srv.service.accepted
        entry = json.loads(path.read_bytes())
        if call_id is None:
            assert resumed.returncode == 1 and resumed.stdout == b""
            assert b"unresolved" in resumed.stderr
            assert entry == pending and call.fetches == 0
            return

        assert set(srv.service.lookups) == {"alt"} and call.fetches > 0
        if case == "old-worker":
            assert resumed.returncode == 75 and resumed.stdout == b""
            assert b"provenance" in resumed.stderr
            assert entry["code"] == 75 and "result" not in entry
        else:
            assert resumed.returncode == 0, resumed.stderr
            assert resumed.stdout == b"page be21aef1 rgb=(255, 0, 0)\n"
            assert isinstance(call.reply, dict)
            assert entry["result"]["html"] == call.reply["html"]


def test_resume_saved_call_after_workspace_preference_changes(
    installed_envs, invoke, tmp_path, v013_image
):
    image, path = v013_image
    host_cli = installed_envs["host_cli"]
    config = tmp_path / ".config"
    write_workspace_config(config, workspaces=(("alt", "alt"),))

    def interrupt_fetch(call):
        call.fetch_error = (Status.UNAVAILABLE, "temporary network drop")

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        srv.service.on_submit = interrupt_fetch
        interrupted = invoke(image, binary=host_cli)
        assert interrupted.returncode == 1 and interrupted.stdout == b""
        (call,) = srv.service.accepted
        assert call.workspace == "alt" and call.fetches > 0
        pending = json.loads(path.read_bytes())
        assert pending["workspace"] == call.workspace
        assert pending["call"] == call.call_id
        assert pending["payload"] == call.sha256

        write_workspace_config(
            config, workspaces=(("primary", "owner"), ("alt", "alt"))
        )
        fetches = call.fetches
        call.fetch_error = None
        resumed = invoke(image, binary=host_cli)
        assert resumed.returncode == 0, resumed.stderr
        assert resumed.stdout == f"page {call.sha256[:8]} rgb=(255, 0, 0)\n".encode()
        assert call.fetches > fetches
        assert srv.service.submit_attempts == len(srv.service.accepted) == 1
        assert set(srv.service.lookups) == {"alt"}
        assert isinstance(call.reply, dict)
        assert json.loads(path.read_bytes())["result"]["html"] == call.reply["html"]


def test_simulated_remote_ssh_host_and_banner_error(installed_envs, invoke, tmp_path):
    """Test host = 'wsl' with a PATH ssh shim forwarding to installed transcribe-host."""
    shim_dir = tmp_path / "shims"
    shim_dir.mkdir()
    ssh_shim = shim_dir / "ssh"
    ssh_shim.write_text(f'#!/bin/sh\nexec "{installed_envs["host_bin"]}"\n')
    ssh_shim.chmod(0o755)
    (tmp_path / ".config/transcribe").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".config/transcribe/config.toml").write_text('host = "wsl"\n')

    photo = tmp_path / "remote.png"
    Image.new("RGB", (12, 12), "red").save(photo, format="PNG")
    req = _file_request(photo, "image")
    seed_raw_cache(
        tmp_path / ".cache/transcribe",
        req,
        1,
        {"html": "<p>remote hit</p>", "width": 12, "height": 12},
    )
    env = {"PATH": f"{shim_dir}:{os.environ['PATH']}"}
    res = invoke(photo, extra_env=env)
    assert res.returncode == 0 and res.stdout == b"remote hit\n"

    ssh_shim.write_text("#!/bin/sh\necho 'MOTD banner noise'\nexit 255\n")
    bad = invoke(photo, extra_env=env)
    assert bad.returncode == 75 and bad.stdout == b"" and b"MOTD banner" in bad.stderr


def test_partial_and_missing_grant(invoke, book, tmp_path):
    req = _file_request(book, "pdf", (2,))
    (
        tmp_path / ".cache" / "transcribe" / req.key(2)[:2] / (req.key(2) + ".json")
    ).unlink()
    pending = tmp_path / "notes.md.tmp"
    with pending.open("wb") as stdout:
        result = invoke(book, stdout=stdout)
    assert result.returncode == 77, result.stderr
    assert pending.read_bytes() == "## Page 1\n\nprimera edición\n".encode()
    assert b"unit 2" in result.stderr


def test_denied_even_on_hit_and_empty_xdg_config_home(invoke, book, tmp_path):
    folder = tmp_path / ".config" / "transcribe"
    folder.mkdir(parents=True)
    (folder / "config.toml").write_text('[[rule]]\npath = "~"\nallow = []\n')
    result = invoke(book)
    assert result.returncode == 77 and result.stdout == b""
    assert b"policy" in result.stderr

    empty_xdg = invoke(book, extra_env={"XDG_CONFIG_HOME": ""})
    assert empty_xdg.returncode == 77 and empty_xdg.stdout == b""


@pytest.mark.parametrize("args", [["--lang", "es"], ["--pages", "0"], ["--pages", "4"]])
def test_bad_options(invoke, book, args):
    result = invoke(*args, book)
    assert result.returncode == 2 and not result.stdout and result.stderr


def test_broken_pipe(book, invoke):
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        result = invoke(book, stdout=write_fd)
    finally:
        os.close(write_fd)
    assert result.returncode != 0 and b"Traceback" not in result.stderr
    assert invoke(book).returncode == 0


def test_blank_picture_caption_checked_against_real_pixels(invoke, book, tmp_path):
    raw = '<div data-label="Image"><img alt="White page"/>A blank white page</div>'
    request = _file_request(book, "pdf", (1, 2))
    for page in request.pages:
        key = request.key(page)
        path = tmp_path / ".cache" / "transcribe" / key[:2] / (key + ".json")
        row = json.loads(path.read_bytes())
        row["result"]["html"] = raw
        path.write_text(json.dumps(row))
    text = invoke("--pages", "1-2", book)
    assert text.returncode == 0, text.stderr
    left, right = text.stdout.decode().split("## Page 2")
    assert "blank white page" in left and not right.strip()
    structured = invoke("--pages", "2", "--jsonl", book)
    record = json.loads(structured.stdout)
    assert record["text"] == "" and record["html"] == raw

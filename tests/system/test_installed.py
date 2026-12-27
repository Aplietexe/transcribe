"""Offline installed-wheel system tests (client-only + full host with loopback Modal gRPC)."""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import wave
import zipfile
from array import array
from contextlib import suppress
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

import pytest
from PIL import Image

from tests.fakes.modal_grpc import FakeModalServer
from tests.wire_helpers import (
    host_wire_session,
    seed_raw_cache,
    write_workspace_config,
)
from transcribe import media
from transcribe.model import APP, ASR, OCR, SPEECH_SETTINGS, Kind, Request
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

    # Audit wheel archive: never ship tests/, probes/, .audit/, workers/, or skill/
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

    def _install_venv(name: str, spec: str, check_import: str) -> tuple[Path, Path]:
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
            [py, "-I", "-c", f"import {check_import}; print(transcribe.__file__)"],
            text=True,
            cwd=prefix,
        )
        assert Path(mod.strip()).is_relative_to(prefix)
        return prefix, py

    # 1. Client-only venv (matches macOS/Windows installation without modal)
    client_prefix, client_py = _install_venv("client-install", str(wheel), "transcribe")
    # Prove modal is genuinely absent from the client-only venv
    has_modal = subprocess.run(
        [client_py, "-I", "-c", "import modal"], capture_output=True, check=False
    )
    assert has_modal.returncode != 0

    # 2. Host venv (matches WSL installation with modal==1.7.1)
    host_prefix, _ = _install_venv(
        "host-install", f"{wheel}[host]", "transcribe, modal"
    )

    return {
        "client": client_prefix / "bin/transcribe",
        "host_cli": host_prefix / "bin/transcribe",
        "host_bin": host_prefix / "bin/transcribe-host",
    }


@pytest.fixture(scope="session")
def executable(installed_envs):
    return installed_envs["client"]


@pytest.fixture
def invoke(executable, tmp_path):
    def call(*args, data=None, binary=None, extra_env=None, stdout=None):
        env = {
            "HOME": str(tmp_path),
            "PATH": os.environ["PATH"],
            "LANG": "C.UTF-8",
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [binary or executable, *args],
            input=data,
            stdout=subprocess.PIPE if stdout is None else stdout,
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
        pages=pages,
    )


def _provenance(sha256: str, *, settings: str, revision: str) -> dict[str, str]:
    return {
        "app": APP,
        "settings": settings,
        "revision": revision,
        "sha256": sha256,
    }


def _make_pdf(path: Path) -> Path:
    images = [Image.new("RGB", (100, 90), color) for color in ("red", "white", "green")]
    images[0].save(path, format="PDF", save_all=True, append_images=images[1:])
    return path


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
    # Runs under client-only venv (no modal!) and without PYTHONUTF8=1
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

    # Invoke installed transcribe-host console script directly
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
            {"html": "<p>v013</p>", "width": 8, "height": 8},
        )
        send(stdin, req.model_dump_json().encode())
        done = json.loads(receive(stdout))
        assert done["result"]["html"] == "<p>v013</p>"
        send(stdin, b"")


def test_cold_pdf_image_and_delayed_video_journeys_via_loopback_modal(
    installed_envs, invoke, tmp_path
):
    """Full cold-miss end-to-end journey through the UNMODIFIED installed wheel and
    UNMODIFIED Modal 1.7.1 SDK talking to our local loopback gRPC server."""
    host_cli = installed_envs["host_cli"]
    cfg_path = write_workspace_config(tmp_path / ".config")
    pdf = _make_pdf(tmp_path / "cold.pdf")
    photo = tmp_path / "photo.png"
    Image.new("RGB", (32, 24), "blue").save(photo, format="PNG")

    # Build a delayed-audio MKV (+2.0s offset)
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

        # 1. Cold 3-page PDF -> Markdown
        md = invoke(pdf, binary=host_cli)
        assert md.returncode == 0, md.stderr
        assert len(srv.service.accepted) == 3
        headers = subprocess.check_output(["rg", "^## Page"], input=md.stdout)
        assert headers.splitlines() == [b"## Page 1", b"## Page 2", b"## Page 3"]
        # Verify private permissions on created cache entries
        cache_files = list((tmp_path / ".cache/transcribe").rglob("*.json"))
        assert len(cache_files) == 3
        assert all(stat.S_IMODE(f.stat().st_mode) & 0o077 == 0 for f in cache_files)

        # 2. Rename PDF + stdin + JSONL with ZERO credentials -> 0 new Modal calls, lookups, or billing reads!
        renamed = tmp_path / "renamed.pdf"
        shutil.copy2(pdf, renamed)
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
        assert len(srv.service.accepted) == 3
        assert len(srv.service.lookups) == lookups_before
        assert len(srv.service.billing_reads) == billing_before
        jq_pages = subprocess.check_output(
            ["jq", "-c", ".page"], input=renamed_replay.stdout
        )
        assert jq_pages.splitlines() == [b"1", b"3"]

        # 3. Cold image + cold delayed-offset video (+2.0s shifted timestamps!)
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

        # 4. Silent recording returns exit 0, empty stdout, warning on stderr
        silent_wav = _make_wav(tmp_path / "silent.wav", seconds=1, silent=True)

        def silent_handler(call):
            return {
                "language": None,
                "segments": [],
                "warnings": ["no speech detected"],
                "provenance": _provenance(
                    call.sha256, settings=SPEECH_SETTINGS, revision=ASR
                ),
            }

        srv.service.handler = silent_handler
        sil = invoke(silent_wav, binary=host_cli)
        assert sil.returncode == 0 and sil.stdout == b""
        assert b"no speech detected" in sil.stderr


def test_concurrent_installed_clients_deduplicate_overlapping_page(
    installed_envs, tmp_path
):
    host_cli = installed_envs["host_cli"]
    write_workspace_config(tmp_path / ".config")
    pdf = _make_pdf(tmp_path / "overlap.pdf")
    page2_sha = hashlib.sha256(media.png(media.render_page(pdf, 2))).hexdigest()
    page3_sha = hashlib.sha256(media.png(media.render_page(pdf, 3))).hexdigest()

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        gate_hit = threading.Event()
        p2_contended = threading.Event()
        release = threading.Event()

        def on_submit(rec):
            if rec.sha256 == page2_sha:
                srv.service.fetch_gate_events[rec.call_id] = release
                gate_hit.set()
            elif rec.sha256 == page3_sha:
                p2_contended.set()

        srv.service.on_submit = on_submit
        env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"], "LANG": "C.UTF-8"}

        p1: subprocess.Popen[bytes] | None = None
        p2: subprocess.Popen[bytes] | None = None
        try:
            p1 = subprocess.Popen(
                [host_cli, "--jsonl", "--pages", "1-2", str(pdf)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            assert gate_hit.wait(timeout=20), "page 2 was never submitted"
            p2 = subprocess.Popen(
                [host_cli, "--jsonl", "--pages", "2-3", str(pdf)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            assert p2_contended.wait(timeout=30), (
                "p2 never contended and progressed to page 3"
            )
            release.set()
            out1, err1 = p1.communicate(timeout=45)
            out2, err2 = p2.communicate(timeout=45)
        finally:
            release.set()
            for proc in (p1, p2):
                if proc is None:
                    continue
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        with suppress(OSError):
                            stream.close()

        assert p1.returncode == 0, err1
        assert p2.returncode == 0, err2
        assert b"waiting for another caller's result" in err2
        assert len(srv.service.accepted) == 3
        recs1 = [json.loads(line) for line in out1.splitlines()]
        recs2 = [json.loads(line) for line in out2.splitlines()]
        assert [r["page"] for r in recs1] == [1, 2]
        assert [r["page"] for r in recs2] == [2, 3]
        assert recs1[1] == recs2[0]


def test_installed_spend_policy_provenance_and_lost_reply_recovery(
    installed_envs, invoke, tmp_path
):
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

        # 0. Forbidden folder (allow = []) -> exit 77 with zero Modal lookups, billing reads, or uploads
        denied = invoke(denied_img, binary=host_cli)
        assert denied.returncode == 77 and denied.stdout == b""
        assert b"policy" in denied.stderr
        assert len(srv.service.lookups) == 0
        assert len(srv.service.billing_reads) == 0
        assert len(srv.service.accepted) == 0

        # 1. Restricted folder routes exclusively to 'alt' workspace (even though 'owner' is first!)
        ok = invoke(img, binary=host_cli)
        assert ok.returncode == 0, ok.stderr
        assert [c.workspace for c in srv.service.accepted] == ["alt"]

        # 2. Depleted credit on both workspaces -> exit 75 with zero uploads
        img2 = tmp_path / "p2.png"
        Image.new("RGB", (20, 20), "yellow").save(img2, format="PNG")
        srv.set_credit("owner", Decimal("0.10"))
        srv.set_credit("alt", Decimal("0.10"))
        low = invoke(img2, binary=host_cli)
        assert low.returncode == 75 and low.stdout == b""
        assert len(srv.service.accepted) == 1
        srv.set_credit("owner", Decimal("25.00"))
        srv.set_credit("alt", Decimal("25.00"))

        # 3. Bad worker provenance -> exit 75, Failed(75) persisted (not Complete), then recovers
        orig_handler = srv.service.handler
        srv.service.handler = lambda call: {
            "html": "<p>stale</p>",
            "width": 20,
            "height": 20,
            "warnings": [],
            "provenance": _provenance(
                call.sha256, settings="outdated-settings", revision=OCR
            ),
        }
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
        srv.service.handler = orig_handler
        fixed = invoke(img2, binary=host_cli)
        assert fixed.returncode == 0, fixed.stderr
        assert b"page " in fixed.stdout
        assert len(srv.service.accepted) == accepted_before + 2

        # 4. Accept-then-drop-reply -> exit 1 "uncertain", rerun "unresolved" (0 extra calls),
        #    then README manual recovery (move .json out, keep .lock) -> succeeds!
        img3 = tmp_path / "p3.png"
        Image.new("RGB", (20, 20), "purple").save(img3, format="PNG")
        srv.service.workspaces["owner"].accept_then_drop = True
        before = len(srv.service.accepted)
        lost = invoke(img3, binary=host_cli)
        assert lost.returncode == 1 and b"uncertain" in lost.stderr
        assert len(srv.service.accepted) == before + 1

        srv.service.workspaces["owner"].accept_then_drop = False
        blocked = invoke(img3, binary=host_cli)
        assert blocked.returncode == 1 and b"unresolved" in blocked.stderr
        assert len(srv.service.accepted) == before + 1

        # README manual recovery step: move only the .json file out, keep .lock
        key3 = _file_request(img3, "image").key(1)
        json_file = tmp_path / ".cache/transcribe" / key3[:2] / f"{key3}.json"
        lock_file = json_file.with_suffix(".lock")
        assert json_file.is_file() and lock_file.is_file()
        json_file.unlink()
        recovered = invoke(img3, binary=host_cli)
        assert recovered.returncode == 0, recovered.stderr
        assert len(srv.service.accepted) == before + 2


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
    res = invoke(
        photo,
        binary=installed_envs["client"],
        extra_env={"PATH": f"{shim_dir}:{os.environ['PATH']}"},
    )
    assert res.returncode == 0 and res.stdout == b"remote hit\n"

    # Now make ssh emit a login banner -> client exits 75 with banner text!
    ssh_shim.write_text("#!/bin/sh\necho 'MOTD banner noise'\nexit 255\n")
    bad = invoke(
        photo,
        binary=installed_envs["client"],
        extra_env={"PATH": f"{shim_dir}:{os.environ['PATH']}"},
    )
    assert bad.returncode == 75 and bad.stdout == b"" and b"MOTD banner" in bad.stderr


def test_partial_and_missing_grant(invoke, book, tmp_path):
    req = _file_request(book, "pdf", (2,))
    (
        tmp_path / ".cache" / "transcribe" / req.key(2)[:2] / (req.key(2) + ".json")
    ).unlink()
    result = invoke(book)
    assert result.returncode == 77, result.stderr
    assert b"## Page 1" in result.stdout and b"## Page 3" not in result.stdout
    assert b"unit 2" in result.stderr


def test_denied_even_on_hit_and_empty_xdg_config_home(invoke, book, tmp_path):
    folder = tmp_path / ".config" / "transcribe"
    folder.mkdir(parents=True)
    (folder / "config.toml").write_text('[[rule]]\npath = "~"\nallow = []\n')
    result = invoke(book)
    assert result.returncode == 77 and result.stdout == b""
    assert b"policy" in result.stderr

    # Empty XDG_CONFIG_HOME="" must STILL enforce ~/.config/transcribe/config.toml!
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

"""Offline installed-wheel system tests (client-only + full host with loopback Modal gRPC)."""

import fcntl
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import wave
import zipfile
from array import array
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from PIL import Image

from tests.fakes.modal_grpc import FakeModalServer
from transcribe.model import APP, ASR, OCR, SPEECH_SETTINGS, Request
from transcribe.wire import receive, receive_hello, send

pytestmark = pytest.mark.timeout(240)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _built_wheel() -> Path:
    from importlib.metadata import version

    wheel = (
        REPO_ROOT
        / "dist"
        / f"transcribe_filter-{version('transcribe-filter')}-py3-none-any.whl"
    )
    assert wheel.is_file(), "Run uv build --wheel first"
    return wheel.resolve()


def _xdist_worker_id(config: pytest.Config) -> str:
    workerinput = getattr(config, "workerinput", None)
    if isinstance(workerinput, dict):
        worker_id = workerinput.get("workerid")
        if isinstance(worker_id, str):
            return worker_id
    return os.environ.get("PYTEST_XDIST_WORKER", "master")


def _audit_wheel_archive(wheel: Path) -> None:
    # Audit wheel RECORD contents: never ship tests/, probes/, or .audit/
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
    assert not any(
        n.startswith(("tests/", "probes/", ".audit/", "workers/")) for n in names
    ), f"unexpected files in wheel: {names}"


def _build_installed_env(prefix: Path, wheel: Path, *, include_host: bool) -> None:
    if prefix.exists():
        shutil.rmtree(prefix)
    env = os.environ.copy()
    env["UV_PROJECT_ENVIRONMENT"] = str(prefix)
    for var in (
        "VIRTUAL_ENV",
        "UV_ACTIVE",
        "UV_NO_SYNC",
        "UV_FROZEN",
        "UV_EXTRAS",
        "UV_ALL_EXTRAS",
    ):
        env.pop(var, None)

    sync_cmd = [
        "uv",
        "sync",
        "--offline",
        "--locked",
        "--project",
        str(REPO_ROOT),
        "--no-dev",
        "--no-install-project",
        "--python",
        sys.executable,
    ]
    if include_host:
        sync_cmd.extend(["--extra", "host"])
    subprocess.run(sync_cmd, check=True, env=env)

    py = prefix / "bin/python"
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--offline",
            "--no-deps",
            "--compile-bytecode",
            "--python",
            str(py),
            str(wheel),
        ],
        check=True,
        env=env,
    )
    subprocess.run(["uv", "pip", "check", "--python", str(py)], check=True, env=env)

    if include_host:
        host_mod = subprocess.check_output(
            [py, "-I", "-c", "import transcribe, modal; print(transcribe.__file__)"],
            text=True,
            cwd=prefix,
        )
        assert Path(host_mod.strip()).is_relative_to(prefix)
    else:
        mod = subprocess.check_output(
            [py, "-I", "-c", "import transcribe; print(transcribe.__file__)"],
            text=True,
            cwd=prefix,
        )
        assert Path(mod.strip()).is_relative_to(prefix)
        # Prove modal is genuinely absent from the client-only venv
        has_modal = subprocess.run(
            [py, "-I", "-c", "import modal"], capture_output=True, check=False
        )
        assert has_modal.returncode != 0


@pytest.fixture(scope="session")
def installed_envs(
    tmp_path_factory: pytest.TempPathFactory, pytestconfig: pytest.Config
) -> dict[str, Path]:
    """Build two isolated offline venvs from the wheel: client-only (no modal) and host (with modal).

    Under pytest-xdist, workers coordinate via flock on a shared directory under
    ``tmp_path_factory.getbasetemp().parent`` so the venvs are built once per run.
    """
    wheel = _built_wheel()
    wheel_digest = hashlib.sha256(wheel.read_bytes()).hexdigest()

    if _xdist_worker_id(pytestconfig) != "master":
        shared_root = tmp_path_factory.getbasetemp().parent / "installed_envs"
    else:
        shared_root = tmp_path_factory.mktemp("installed_envs")
    shared_root.mkdir(parents=True, exist_ok=True)

    client_prefix = shared_root / "client-install"
    host_prefix = shared_root / "host-install"
    lock_path = shared_root / ".build.lock"
    ready_path = shared_root / ".ready"

    with lock_path.open("ab") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            ready = (
                ready_path.is_file()
                and (client_prefix / "bin/transcribe").is_file()
                and (host_prefix / "bin/transcribe").is_file()
                and (host_prefix / "bin/transcribe-host").is_file()
                and ready_path.read_text(encoding="utf-8").strip() == wheel_digest
            )
            if not ready:
                ready_path.unlink(missing_ok=True)
                _audit_wheel_archive(wheel)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    client_fut = pool.submit(
                        _build_installed_env, client_prefix, wheel, include_host=False
                    )
                    host_fut = pool.submit(
                        _build_installed_env, host_prefix, wheel, include_host=True
                    )
                    client_fut.result()
                    host_fut.result()
                tmp_ready = shared_root / f".ready.{os.getpid()}.tmp"
                try:
                    tmp_ready.write_text(f"{wheel_digest}\n", encoding="utf-8")
                    os.replace(tmp_ready, ready_path)
                finally:
                    tmp_ready.unlink(missing_ok=True)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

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
    def call(*args, data=None, binary=None, extra_env=None, cwd=None):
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
            capture_output=True,
            cwd=cwd or tmp_path,
            env=env,
            timeout=90,
            check=False,
        )

    return call


def _write_host_config(
    home: Path, *, verified_on: str | None = None, rules: str = ""
) -> None:
    day = verified_on or str(datetime.now(UTC).date())
    cfg_dir = home / ".config/transcribe"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.toml").write_text(
        f'[[workspace]]\nprofile = "primary"\nname = "owner"\n'
        f"verified_on = {day}\ngrant = 30\nspend_limit = 0\n\n"
        f'[[workspace]]\nprofile = "alt"\nname = "alt"\n'
        f"verified_on = {day}\ngrant = 30\nspend_limit = 0\n\n" + rules
    )


def _make_pdf(path: Path, colors: tuple[str, ...] = ("red", "white", "green")) -> Path:
    images = [Image.new("RGB", (100, 90), color) for color in colors]
    images[0].save(path, format="PDF", save_all=True, append_images=images[1:])
    return path


def _make_wav(path: Path, seconds: int = 2) -> Path:
    samples = array("h", [0] * (16000 * seconds))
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
    req = Request(
        protocol=1,
        digest=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        kind="pdf",
        pages=(1, 2, 3),
    )
    for page, text in enumerate(("primera edición", "", "third"), 1):
        key = req.key(page)
        root = tmp_path / ".cache" / "transcribe" / key[:2]
        root.mkdir(parents=True, exist_ok=True)
        raw = f"<div data-label='Text'><p>{text}</p></div>"
        (root / (key + ".json")).write_text(
            json.dumps(
                {
                    "key": key,
                    "result": {
                        "html": raw,
                        "width": 420,
                        "height": 380,
                        "warnings": [],
                    },
                }
            )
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


def test_version_flag_and_host_entry_point_direct(installed_envs, tmp_path):
    ver = subprocess.run(
        [installed_envs["client"], "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver.returncode == 0 and "transcribe" in ver.stdout

    # Invoke installed transcribe-host console script directly
    proc = subprocess.Popen(
        [installed_envs["host_bin"]],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
    )
    assert proc.stdin and proc.stdout
    hello = receive_hello(proc.stdout)
    assert hello.protocol == 1
    assert hello.cache_root == str(tmp_path / ".cache/transcribe")
    req = Request(protocol=1, digest="a" * 64, kind="image", pages=(1,))
    key = req.key(1)
    shard = tmp_path / ".cache/transcribe" / key[:2]
    shard.mkdir(parents=True, exist_ok=True)
    (shard / f"{key}.json").write_text(
        json.dumps(
            {"key": key, "result": {"html": "<p>v013</p>", "width": 8, "height": 8}}
        )
    )
    send(proc.stdin, req.model_dump_json().encode())
    done = json.loads(receive(proc.stdout))
    assert done["result"]["html"] == "<p>v013</p>"
    send(proc.stdin, b"")
    proc.stdin.close()
    assert proc.wait(timeout=15) == 0


def test_cold_pdf_and_cache_reuse_via_loopback_modal(installed_envs, invoke, tmp_path):
    """Cold 3-page PDF through the unmodified wheel & Modal 1.7.1 SDK, then
    credential-free cache reuse across rename, stdin, and JSONL."""
    host_cli = installed_envs["host_cli"]
    _write_host_config(tmp_path)
    pdf = _make_pdf(tmp_path / "cold.pdf")

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)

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
        (tmp_path / ".config/transcribe/config.toml").unlink()
        lookups_before = len(srv.service.lookups)
        billing_before = len(srv.service.billing_reads)
        replay = invoke(
            "--jsonl", "--pages", "1,3", "-", data=renamed.read_bytes(), binary=host_cli
        )
        assert replay.returncode == 0, replay.stderr
        assert len(srv.service.accepted) == 3
        assert len(srv.service.lookups) == lookups_before
        assert len(srv.service.billing_reads) == billing_before
        jq_pages = subprocess.check_output(["jq", "-c", ".page"], input=replay.stdout)
        assert jq_pages.splitlines() == [b"1", b"3"]


def test_cold_image_journey_via_loopback_modal(installed_envs, invoke, tmp_path):
    """Cold image journey through the unmodified installed wheel & Modal 1.7.1 SDK."""
    host_cli = installed_envs["host_cli"]
    _write_host_config(tmp_path)
    photo = tmp_path / "photo.png"
    Image.new("RGB", (32, 24), "blue").save(photo, format="PNG")

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        im_res = invoke(photo, binary=host_cli)
        assert im_res.returncode == 0, im_res.stderr
        assert b"## Page" not in im_res.stdout and b"page " in im_res.stdout
        assert len(srv.service.accepted) == 1


def test_cold_delayed_video_journey_via_loopback_modal(
    installed_envs, invoke, tmp_path
):
    """Cold delayed-offset MKV (+2.0s) journey through the unmodified wheel & Modal SDK."""
    host_cli = installed_envs["host_cli"]
    _write_host_config(tmp_path)
    wav = _make_wav(tmp_path / "voice.wav", seconds=2)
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
        srv.write_modal_toml(tmp_path)
        vid_res = invoke("--jsonl", "--lang", "es", mkv, binary=host_cli)
        assert vid_res.returncode == 0, vid_res.stderr
        rec = json.loads(vid_res.stdout)
        assert rec["language"] == "es"
        assert rec["start"] == pytest.approx(2.0, abs=0.01)
        assert rec["words"][0]["start"] == pytest.approx(2.0, abs=0.01)
        assert len(srv.service.accepted) == 1


def test_cold_silent_audio_returns_empty_stdout_with_warning_via_loopback_modal(
    installed_envs, invoke, tmp_path
):
    """Silent recording returns exit 0, empty stdout, and warning on stderr."""
    host_cli = installed_envs["host_cli"]
    _write_host_config(tmp_path)
    silent_wav = tmp_path / "silent.wav"
    with wave.open(str(silent_wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(bytes(16000 * 2))

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)

        def silent_handler(call):
            return {
                "language": None,
                "segments": [],
                "warnings": ["no speech detected"],
                "provenance": {
                    "app": APP,
                    "settings": SPEECH_SETTINGS,
                    "revision": ASR,
                    "sha256": call.sha256,
                },
            }

        srv.service.handler = silent_handler
        sil = invoke(silent_wav, binary=host_cli)
        assert sil.returncode == 0 and sil.stdout == b""
        assert b"no speech detected" in sil.stderr
        assert len(srv.service.accepted) == 1


def test_concurrent_installed_clients_deduplicate_overlapping_page(
    installed_envs, tmp_path
):
    host_cli = installed_envs["host_cli"]
    _write_host_config(tmp_path)
    pdf = _make_pdf(tmp_path / "overlap.pdf")

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        gate_hit = threading.Event()
        release = threading.Event()

        def on_submit(rec):
            # Gate both calls from p1 so page 2 stays locked regardless of task order
            if rec.call_id in ("fc-1", "fc-2"):
                srv.service.fetch_gate_events[rec.call_id] = release
                if len(srv.service.accepted) >= 2:
                    gate_hit.set()

        srv.service.on_submit = on_submit
        env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"], "LANG": "C.UTF-8"}

        err2_path = tmp_path / "p2.stderr"
        with err2_path.open("wb") as err2_file:
            p1 = subprocess.Popen(
                [host_cli, "--jsonl", "--pages", "1-2", str(pdf)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            p2: subprocess.Popen[bytes] | None = None
            try:
                try:
                    assert gate_hit.wait(timeout=20), "page 2 was never submitted"
                    p2 = subprocess.Popen(
                        [host_cli, "--jsonl", "--pages", "2-3", str(pdf)],
                        stdout=subprocess.PIPE,
                        stderr=err2_file,
                        env=env,
                    )
                    deadline = time.monotonic() + 20.0
                    while time.monotonic() < deadline:
                        if b"waiting for another caller" in err2_path.read_bytes():
                            break
                        if p1.poll() is not None or p2.poll() is not None:
                            break
                        time.sleep(0.01)
                    else:
                        pytest.fail(
                            "second client never contended on page 2 lock; "
                            f"stderr={err2_path.read_text(errors='replace')!r}"
                        )
                finally:
                    release.set()
                out1, err1 = p1.communicate(timeout=45)
                out2, _ = p2.communicate(timeout=45)
            except BaseException:
                for proc in (p1, p2):
                    if proc is not None and proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=5)
                raise

        err2 = err2_path.read_bytes()
        assert p1.returncode == 0, err1
        assert p2.returncode == 0, err2
        assert b"waiting for another caller" in err2
        assert len(srv.service.accepted) == 3
        recs1 = [json.loads(line) for line in out1.splitlines()]
        recs2 = [json.loads(line) for line in out2.splitlines()]
        assert [r["page"] for r in recs1] == [1, 2]
        assert [r["page"] for r in recs2] == [2, 3]
        assert recs1[1] == recs2[0]


def test_installed_project_policy_denial_and_workspace_routing(
    installed_envs, invoke, tmp_path
):
    host_cli = installed_envs["host_cli"]
    restricted = tmp_path / "private-course"
    restricted.mkdir()
    forbidden = tmp_path / "forbidden-course"
    forbidden.mkdir()
    _write_host_config(
        tmp_path,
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

        # Forbidden folder (allow = []) -> exit 77 with zero Modal lookups, billing reads, or uploads
        denied = invoke(denied_img, binary=host_cli)
        assert denied.returncode == 77 and denied.stdout == b""
        assert b"policy" in denied.stderr
        assert len(srv.service.lookups) == 0
        assert len(srv.service.billing_reads) == 0
        assert len(srv.service.accepted) == 0

        # Restricted folder routes exclusively to 'alt' workspace (even though 'owner' is first!)
        ok = invoke(img, binary=host_cli)
        assert ok.returncode == 0, ok.stderr
        assert [c.workspace for c in srv.service.accepted] == ["alt"]


def test_installed_depleted_credit_refuses_upload(installed_envs, invoke, tmp_path):
    host_cli = installed_envs["host_cli"]
    _write_host_config(tmp_path)
    img = tmp_path / "p2.png"
    Image.new("RGB", (20, 20), "yellow").save(img, format="PNG")

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        srv.set_credit("owner", Decimal("0.10"))
        srv.set_credit("alt", Decimal("0.10"))
        low = invoke(img, binary=host_cli)
        assert low.returncode == 75 and low.stdout == b""
        assert len(srv.service.accepted) == 0


def test_installed_provenance_mismatch_rejected(installed_envs, invoke, tmp_path):
    host_cli = installed_envs["host_cli"]
    _write_host_config(tmp_path)
    img = tmp_path / "p2.png"
    Image.new("RGB", (20, 20), "yellow").save(img, format="PNG")

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        srv.service.handler = lambda call: {
            "html": "<p>stale</p>",
            "width": 20,
            "height": 20,
            "warnings": [],
            "provenance": {
                "app": APP,
                "settings": "outdated-settings",
                "revision": OCR,
                "sha256": call.sha256,
            },
        }
        mismatch = invoke(img, binary=host_cli)
        assert mismatch.returncode == 75 and b"redeploy" in mismatch.stderr
        req = Request(
            protocol=1,
            digest=hashlib.sha256(img.read_bytes()).hexdigest(),
            kind="image",
            pages=(1,),
        )
        key = req.key(1)
        cache_file = tmp_path / ".cache/transcribe" / key[:2] / f"{key}.json"
        assert "result" not in json.loads(cache_file.read_text(encoding="utf-8"))


def test_installed_lost_reply_blocks_unresolved_until_manual_recovery(
    installed_envs, invoke, tmp_path
):
    """Accept-then-drop-reply -> exit 1 'uncertain', rerun 'unresolved' (0 extra calls),
    then README manual recovery (move .json out, keep .lock) -> succeeds."""
    host_cli = installed_envs["host_cli"]
    _write_host_config(tmp_path)
    img3 = tmp_path / "p3.png"
    Image.new("RGB", (20, 20), "purple").save(img3, format="PNG")

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(tmp_path)
        srv.service.workspaces["owner"].accept_then_drop = True
        lost = invoke(img3, binary=host_cli)
        assert lost.returncode == 1 and b"uncertain" in lost.stderr
        assert len(srv.service.accepted) == 1

        srv.service.workspaces["owner"].accept_then_drop = False
        blocked = invoke(img3, binary=host_cli)
        assert blocked.returncode == 1 and b"unresolved" in blocked.stderr
        assert len(srv.service.accepted) == 1

        # README manual recovery step: move only the .json file out, keep .lock
        req3 = Request(
            protocol=1,
            digest=hashlib.sha256(img3.read_bytes()).hexdigest(),
            kind="image",
            pages=(1,),
        )
        key3 = req3.key(1)
        json_file = tmp_path / ".cache/transcribe" / key3[:2] / f"{key3}.json"
        lock_file = json_file.with_suffix(".lock")
        assert json_file.is_file() and lock_file.is_file()
        json_file.unlink()
        recovered = invoke(img3, binary=host_cli)
        assert recovered.returncode == 0, recovered.stderr
        assert len(srv.service.accepted) == 2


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
    req = Request(
        protocol=1,
        digest=hashlib.sha256(photo.read_bytes()).hexdigest(),
        kind="image",
        pages=(1,),
    )
    key = req.key(1)
    shard = tmp_path / ".cache/transcribe" / key[:2]
    shard.mkdir(parents=True, exist_ok=True)
    (shard / f"{key}.json").write_text(
        json.dumps(
            {
                "key": key,
                "result": {"html": "<p>remote hit</p>", "width": 12, "height": 12},
            }
        )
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


def test_partial_and_missing_grant_and_safe_atomic_replace(invoke, book, tmp_path):
    req = Request(
        protocol=1,
        digest=hashlib.sha256(book.read_bytes()).hexdigest(),
        kind="pdf",
        pages=(2,),
    )
    (
        tmp_path / ".cache" / "transcribe" / req.key(2)[:2] / (req.key(2) + ".json")
    ).unlink()
    result = invoke(book)
    assert result.returncode == 77, result.stderr
    assert b"## Page 1" in result.stdout and b"## Page 3" not in result.stdout
    assert b"unit 2" in result.stderr

    # README safe replace pattern preserves existing transcript on partial failure
    existing = tmp_path / "notes.md"
    existing.write_text("KEEP ME\n")
    tmp_out = tmp_path / "notes.md.tmp"
    with tmp_out.open("wb") as f:
        r = subprocess.run(
            [invoke.__closure__[0].cell_contents, book],
            stdout=f,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
            check=False,
        )
    if r.returncode == 0:
        tmp_out.replace(existing)
    else:
        tmp_out.unlink()
    assert existing.read_text() == "KEEP ME\n"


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


def test_broken_pipe(executable, book, tmp_path, invoke):
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        result = subprocess.run(
            [executable, book],
            stdout=write_fd,
            stderr=subprocess.PIPE,
            cwd=tmp_path,
            env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
            timeout=90,
            check=False,
        )
    finally:
        os.close(write_fd)
    assert result.returncode != 0 and b"Traceback" not in result.stderr
    assert invoke(book).returncode == 0


def test_blank_picture_caption_checked_against_real_pixels(invoke, book, tmp_path):
    raw = '<div data-label="Image"><img alt="White page"/>A blank white page</div>'
    request = Request(
        protocol=1,
        digest=hashlib.sha256(book.read_bytes()).hexdigest(),
        kind="pdf",
        pages=(1, 2),
    )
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

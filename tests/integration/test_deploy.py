"""Offline integration tests for scripts/deploy.py against the loopback Modal gRPC fake."""

import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from tests.fakes.modal_grpc import FakeModalServer
from transcribe.model import Failure

DEPLOY_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/deploy.py"


def _load_deploy() -> Any:
    spec = importlib.util.spec_from_file_location("transcribe_deploy", DEPLOY_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_config(
    home: Path,
    workspaces: list[tuple[str, str, str]],
) -> None:
    cfg = home / ".config/transcribe"
    cfg.mkdir(parents=True, exist_ok=True)
    blocks = [
        (
            f'[[workspace]]\nprofile = "{profile}"\nname = "{name}"\n'
            f"verified_on = {verified_on}\ngrant = 30\nspend_limit = 0\n"
        )
        for profile, name, verified_on in workspaces
    ]
    (cfg / "config.toml").write_text("\n".join(blocks), encoding="utf-8")


def _configure_fake_modal(
    srv: FakeModalServer, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modal.config

    srv.write_modal_toml(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    # deploy.main() strips MODAL_* env vars so modal reads server_url from $HOME/.modal.toml;
    # reset modal's cached user config so in-process tests use tmp_path's .modal.toml.
    monkeypatch.setattr(modal.config, "user_config_path", str(home / ".modal.toml"))
    monkeypatch.setattr(modal.config, "_user_config", modal.config._read_user_config())
    monkeypatch.setattr(modal.config, "_profile", "primary")


def test_deploy_check_and_deploy_commands(tmp_path, monkeypatch):
    deploy = _load_deploy()
    today = datetime.now(UTC).date()
    home = tmp_path / "home"
    home.mkdir()
    _write_config(home, [("primary", "owner", str(today))])

    ran: list[tuple[list[str], dict[str, str] | None]] = []
    ran_lock = threading.Lock()

    def fake_run(cmd, **kwargs):
        with ran_lock:
            ran.append(([str(c) for c in cmd], kwargs.get("env")))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-poison")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-poison")
    monkeypatch.setenv("MODAL_PROFILE", "evil-profile")

    with FakeModalServer(tmp_path) as srv:
        _configure_fake_modal(srv, home, monkeypatch)

        # 1. --check succeeds with >= $2 credit and invokes zero subprocesses
        deploy.main(["primary", "--check"])
        assert ran == []

        # 2. Full deploy runs uv lock --check on both workers concurrently, then modal deploy
        deploy.main(["primary", "--app", "transcribe-rc1"])
        assert len(ran) == 3
        lock_cmds = [cmd for cmd, _ in ran[:2]]
        assert all(cmd[:3] == ["uv", "lock", "--check"] for cmd in lock_cmds)
        assert {Path(cmd[-1]).name for cmd in lock_cmds} == {"ocr", "speech"}
        assert all(Path(cmd[-1]).parent.name == "workers" for cmd in lock_cmds)

        deploy_cmd, deploy_env = ran[2]
        assert "--profile" in deploy_cmd and "primary" in deploy_cmd
        assert "--env" in deploy_cmd and "main" in deploy_cmd
        assert "--name" in deploy_cmd and "transcribe-rc1" in deploy_cmd
        assert deploy_env is not None
        assert {k for k in deploy_env if k.startswith("MODAL_")} == {"MODAL_PROFILE"}
        assert deploy_env["MODAL_PROFILE"] == "primary"

        # 3. Credit < $2 fails with exit 75 before any subprocess
        ran.clear()
        srv.set_credit("owner", Decimal("1.99"))
        with pytest.raises(Failure, match="headroom") as err:
            deploy.main(["primary"])
        assert err.value.code == 75 and ran == []
        srv.set_credit("owner", Decimal("25.00"))

        # 4. Expired enrollment or unknown profile fails with exit 77 before connecting
        _write_config(home, [("primary", "owner", str(today - timedelta(days=31)))])
        with pytest.raises(Failure, match="spend limit") as err:
            deploy.main(["primary", "--check"])
        assert err.value.code == 77
        with pytest.raises(Failure, match="spend limit") as err:
            deploy.main(["unknown", "--check"])
        assert err.value.code == 77


def test_deploy_cli_argument_validation(tmp_path, monkeypatch):
    deploy = _load_deploy()
    home = tmp_path / "home"
    home.mkdir()
    _write_config(home, [])
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))

    for bad_argv in ([], ["--all", "primary"], ["primary", "primary"]):
        with pytest.raises(SystemExit) as exited:
            deploy.main(bad_argv)
        assert exited.value.code == 2

    with pytest.raises(Failure, match="no enrolled workspaces") as err:
        deploy.main(["--all", "--check"])
    assert err.value.code == 77


def test_multi_profile_check_positional_and_all(tmp_path, monkeypatch, capsys):
    deploy = _load_deploy()
    today = datetime.now(UTC).date()
    home = tmp_path / "home"
    home.mkdir()
    _write_config(
        home,
        [("primary", "owner", str(today)), ("alt", "alt", str(today))],
    )

    ran: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: (
            ran.append([str(c) for c in cmd]) or subprocess.CompletedProcess(cmd, 0)
        ),
    )
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-poison")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-poison")
    monkeypatch.setenv("MODAL_PROFILE", "evil")

    with FakeModalServer(tmp_path) as srv:
        _configure_fake_modal(srv, home, monkeypatch)

        deploy.main(["primary", "alt", "--check"])
        out = capsys.readouterr().out
        assert "owner has $" in out and "alt has $" in out
        assert ran == []
        assert set(srv.service.billing_reads) == {"owner", "alt"}
        assert "MODAL_PROFILE" not in os.environ

        srv.service.billing_reads.clear()
        deploy.main(["--all", "--check"])
        out = capsys.readouterr().out
        assert "owner has $" in out and "alt has $" in out
        assert ran == []
        assert set(srv.service.billing_reads) == {"owner", "alt"}


def test_multi_profile_preflight_fails_closed_before_lock_or_deploy(
    tmp_path, monkeypatch
):
    deploy = _load_deploy()
    today = datetime.now(UTC).date()
    expired = today - timedelta(days=31)
    home = tmp_path / "home"
    home.mkdir()

    invoked: list[str] = []

    def fail_if_called(*args, **kwargs):
        invoked.append(str(args))
        raise AssertionError("subprocess must not run when preflight fails")

    monkeypatch.setattr(subprocess, "run", fail_if_called)
    monkeypatch.setattr(subprocess, "Popen", fail_if_called)

    with FakeModalServer(tmp_path) as srv:
        _configure_fake_modal(srv, home, monkeypatch)

        # 1. Second profile expired -> exit 77 BEFORE any Modal RPC or subprocess
        _write_config(
            home,
            [("primary", "owner", str(today)), ("alt", "alt", str(expired))],
        )
        with pytest.raises(Failure, match="spend limit") as err:
            deploy.main(["primary", "alt"])
        assert err.value.code == 77
        assert srv.service.lookups == [] and srv.service.billing_reads == []
        assert invoked == []

        # 2. Second profile unknown -> exit 77 BEFORE any Modal RPC or subprocess
        _write_config(home, [("primary", "owner", str(today))])
        with pytest.raises(Failure, match="spend limit") as err:
            deploy.main(["primary", "missing"])
        assert err.value.code == 77
        assert srv.service.lookups == [] and srv.service.billing_reads == []
        assert invoked == []

        # 3. Second profile depleted (< $2) -> exit 75 BEFORE uv lock or modal deploy for profile 1
        _write_config(
            home,
            [("primary", "owner", str(today)), ("alt", "alt", str(today))],
        )
        srv.set_credit("owner", Decimal("25.00"))
        srv.set_credit("alt", Decimal("1.99"))
        for argv in (["primary", "alt"], ["--all"]):
            with pytest.raises(Failure, match="headroom") as err:
                deploy.main(argv)
            assert err.value.code == 75
            assert invoked == []

        # 4. Policy/identity mismatch (77) on second workspace beats low credit (75) on first
        _write_config(
            home,
            [("primary", "owner", str(today)), ("alt", "wrong-workspace", str(today))],
        )
        srv.set_credit("owner", Decimal("1.50"))
        srv.set_credit("alt", Decimal("25.00"))
        with pytest.raises(Failure, match="enrollment") as err:
            deploy.main(["primary", "alt"])
        assert err.value.code == 77
        assert invoked == []


def test_parallel_multi_profile_deploy_concurrency_env_scrub_and_failure(
    tmp_path, monkeypatch, capsys
):
    deploy = _load_deploy()
    today = datetime.now(UTC).date()
    home = tmp_path / "home"
    home.mkdir()
    _write_config(
        home,
        [("primary", "owner", str(today)), ("alt", "alt", str(today))],
    )

    # Fake child script exercising real subprocess.Popen, pipes, env scrubbing, and rendezvous
    rendezvous_dir = tmp_path / "rendezvous"
    rendezvous_dir.mkdir()
    fake_child = tmp_path / "fake_modal_deploy.py"
    fake_child.write_text(
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "profile = sys.argv[1]\n"
        "app = sys.argv[2]\n"
        "rdir = Path(sys.argv[3])\n"
        "fail_profile = sys.argv[4]\n"
        "delay = float(sys.argv[5])\n"
        "modal_vars = {k: v for k, v in os.environ.items() if k.startswith('MODAL_')}\n"
        "(rdir / f'env-{profile}.json').write_text(json.dumps({'app': app, 'modal': modal_vars}))\n"
        "(rdir / f'started-{profile}').write_text('1')\n"
        "# Wait until BOTH real child processes are alive concurrently (proves parallel launch!)\n"
        "deadline = time.monotonic() + 5.0\n"
        "while time.monotonic() < deadline:\n"
        "    if (rdir / 'started-primary').exists() and (rdir / 'started-alt').exists():\n"
        "        break\n"
        "    time.sleep(0.01)\n"
        "else:\n"
        "    sys.stderr.write('sibling did not start concurrently\\n')\n"
        "    sys.exit(99)\n"
        "print(f'deploying {profile} -> {app}', flush=True)\n"
        "sys.stderr.write(f'stderr from {profile}\\n')\n"
        "sys.stderr.flush()\n"
        "if delay > 0:\n"
        "    time.sleep(delay)\n"
        "if profile == fail_profile:\n"
        "    sys.exit(3)\n",
        encoding="utf-8",
    )

    # Barrier proves both uv lock --check calls run concurrently and finish before deploy!
    lock_barrier = threading.Barrier(2, timeout=5.0)
    lock_calls: list[str] = []
    lock_mutex = threading.Lock()

    def fake_lock_run(cmd, **kwargs):
        cmd_strs = [str(c) for c in cmd]
        assert cmd_strs[:3] == ["uv", "lock", "--check"]
        env = kwargs.get("env")
        assert env is not None
        assert not any(k.startswith("MODAL_") for k in env)
        # Prove no deploy child has started yet while locks are being checked
        assert not list(rendezvous_dir.glob("started-*"))
        lock_barrier.wait()
        with lock_mutex:
            lock_calls.append(Path(cmd_strs[-1]).name)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_lock_run)
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-poison")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-poison")
    monkeypatch.setenv("MODAL_PROFILE", "evil-ambient")
    monkeypatch.setenv("MODAL_ENVIRONMENT", "poison-env")

    fail_target = ""
    delay_sec = "0.25"
    monkeypatch.setattr(
        deploy,
        "_deploy_cmd",
        lambda profile, app_name: [
            sys.executable,
            str(fake_child),
            profile,
            app_name,
            str(rendezvous_dir),
            fail_target,
            delay_sec,
        ],
    )

    with FakeModalServer(tmp_path) as srv:
        _configure_fake_modal(srv, home, monkeypatch)

        # 1. Parallel --all deploy succeeds, runs lock checks ONCE concurrently, and overlaps children
        t0 = time.perf_counter()
        deploy.main(["--all", "--app", "transcribe-par"])
        elapsed = time.perf_counter() - t0
        assert sorted(lock_calls) == ["ocr", "speech"]
        assert elapsed < 4.5  # rendezvous already proved true overlap

        out = capsys.readouterr().out
        assert "[primary] deploying primary -> transcribe-par" in out
        assert "[primary] stderr from primary" in out
        assert "[alt] deploying alt -> transcribe-par" in out
        assert "[alt] stderr from alt" in out

        for profile in ("primary", "alt"):
            recorded = json.loads(
                (rendezvous_dir / f"env-{profile}.json").read_text(encoding="utf-8")
            )
            assert recorded == {
                "app": "transcribe-par",
                "modal": {"MODAL_PROFILE": profile},
            }

        # 2. If one parallel deploy fails, waits for sibling and raises Failure(code=1) naming it
        for f in rendezvous_dir.iterdir():
            f.unlink()
        lock_calls.clear()
        lock_barrier.reset()
        fail_target = "alt"
        delay_sec = "0.05"
        with pytest.raises(Failure, match=r"alt \(exit 3\)") as err:
            deploy.main(["primary", "alt"])
        assert err.value.code == 1
        assert sorted(lock_calls) == ["ocr", "speech"]
        out2 = capsys.readouterr().out
        assert "[primary] deploying primary -> transcribe-v1" in out2
        assert "[alt] deploying alt -> transcribe-v1" in out2

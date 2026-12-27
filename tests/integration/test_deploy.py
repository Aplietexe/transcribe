"""Offline integration tests for scripts/deploy.py against the loopback Modal gRPC fake."""

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from scripts import deploy
from tests.fakes.modal_grpc import FakeModalServer
from tests.wire_helpers import write_workspace_config
from transcribe.model import APP, Failure

DEPLOY_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/deploy.py"
REPO_ROOT = DEPLOY_SCRIPT.parents[1]
POISONED_KEYS = (
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MODAL_SERVER_URL",
    "MODAL_CONFIG_PATH",
)


def _configure_modal_in_process(
    srv: FakeModalServer, monkeypatch: pytest.MonkeyPatch, home: Path
) -> Path:
    import modal.config

    toml = srv.configure_in_process(monkeypatch, home)
    for var in tuple(os.environ):
        if var.startswith("MODAL_"):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(modal.config, "_user_config", modal.config._read_user_config())
    monkeypatch.setattr(modal.config, "_profile", modal.config._config_active_profile())
    return toml


def _seed_poisoned_modal_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-poison")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-poison")
    monkeypatch.setenv("MODAL_SERVER_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("MODAL_PROFILE", "evil-profile")
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "poison.modal.toml"))


def _assert_modal_env_scrubbed(expected_profile: str) -> None:
    for key in POISONED_KEYS:
        assert key not in os.environ
    assert os.environ.get("MODAL_PROFILE") == expected_profile


def test_deploy_check_and_deploy_commands(tmp_path, monkeypatch):
    today = datetime.now(UTC).date()
    home = tmp_path / "home"
    home.mkdir()
    write_workspace_config(home / ".config", verified_on=str(today))

    ran: list[tuple[list[str], dict[str, Any]]] = []
    fail_lock = False

    def fake_run(cmd, **kwargs):
        _assert_modal_env_scrubbed("primary")
        argv = [str(c) for c in cmd]
        ran.append((argv, dict(kwargs)))
        if fail_lock and argv[:3] == ["uv", "lock", "--check"]:
            raise subprocess.CalledProcessError(1, argv)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))

    with FakeModalServer(tmp_path) as srv:
        _configure_modal_in_process(srv, monkeypatch, home)

        # 1. --check scrubs MODAL_* vars, succeeds with >= $2 credit, and invokes zero subprocesses
        _seed_poisoned_modal_env(monkeypatch, tmp_path)
        deploy.main(["primary", "--check"])
        _assert_modal_env_scrubbed("primary")
        assert ran == []

        # 2. Full deploy runs uv lock --check on both workers and modal deploy with custom --app
        _seed_poisoned_modal_env(monkeypatch, tmp_path)
        deploy.main(["primary", "--app", "transcribe-rc1"])
        _assert_modal_env_scrubbed("primary")
        assert ran == [
            (
                ["uv", "lock", "--check", "--project", str(REPO_ROOT / "workers/ocr")],
                {"check": True},
            ),
            (
                [
                    "uv",
                    "lock",
                    "--check",
                    "--project",
                    str(REPO_ROOT / "workers/speech"),
                ],
                {"check": True},
            ),
            (
                [
                    sys.executable,
                    "-m",
                    "modal",
                    "deploy",
                    "--profile",
                    "primary",
                    "--env",
                    "main",
                    "--name",
                    "transcribe-rc1",
                    "workers/app.py",
                ],
                {"cwd": REPO_ROOT, "check": True},
            ),
        ]

        # 2b. Default --app uses APP
        ran.clear()
        deploy.main(["primary"])
        assert len(ran) == 3
        assert ran[2] == (
            [
                sys.executable,
                "-m",
                "modal",
                "deploy",
                "--profile",
                "primary",
                "--env",
                "main",
                "--name",
                APP,
                "workers/app.py",
            ],
            {"cwd": REPO_ROOT, "check": True},
        )

        # 2c. Failed uv lock --check stops before modal deploy
        ran.clear()
        fail_lock = True
        with pytest.raises(subprocess.CalledProcessError):
            deploy.main(["primary"])
        fail_lock = False
        assert len(ran) == 1
        assert ran[0][0][:3] == ["uv", "lock", "--check"]

        # 3. Credit < $2 fails with exit 75 before any subprocess
        ran.clear()
        srv.set_credit("owner", Decimal("1.99"))
        with pytest.raises(Failure, match="headroom") as err:
            deploy.main(["primary"])
        assert err.value.code == 75 and ran == []

        # 4. Expired enrollment or unknown profile fails with exit 77 before connecting
        write_workspace_config(
            home / ".config", verified_on=str(today - timedelta(days=31))
        )
        lookups_before = len(srv.service.lookups)
        billing_before = len(srv.service.billing_reads)
        ran.clear()
        for argv in (
            ["primary"],
            ["primary", "--check"],
            ["unknown"],
            ["unknown", "--check"],
        ):
            with pytest.raises(Failure, match="spend limit") as err:
                deploy.main(argv)
            assert err.value.code == 77
        assert len(srv.service.lookups) == lookups_before
        assert len(srv.service.billing_reads) == billing_before
        assert ran == []


def test_deploy_subprocess_scrubs_env_and_exits_with_failure_codes(tmp_path):
    today = datetime.now(UTC).date()
    home = tmp_path / "home"
    home.mkdir()
    write_workspace_config(home / ".config", verified_on=str(today))

    with FakeModalServer(tmp_path) as srv:
        # Make an unrelated broken profile active so only lazy import + MODAL_PROFILE selection works
        modal_toml = home / ".modal.toml"
        modal_toml.write_text(
            '[wrong]\ntoken_id = "ak-wrong"\ntoken_secret = "as-wrong"\n'
            'server_url = "http://127.0.0.1:1"\nactive = true\n\n'
            '[primary]\ntoken_id = "ak-owner"\ntoken_secret = "as-owner"\n'
            f'server_url = "{srv.server_url}"\n',
            encoding="utf-8",
        )
        modal_toml.chmod(0o600)

        env = {
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "PATH": os.environ["PATH"],
            "MODAL_TOKEN_ID": "ak-poison",
            "MODAL_TOKEN_SECRET": "as-poison",
            "MODAL_SERVER_URL": "http://127.0.0.1:1",
            "MODAL_PROFILE": "wrong",
            "MODAL_CONFIG_PATH": str(tmp_path / "missing.modal.toml"),
        }

        def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, str(DEPLOY_SCRIPT), *args],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )

        ok = run_cli("primary", "--check")
        assert ok.returncode == 0, ok.stderr
        assert "owner has $25.19 in estimated Starter credit" in ok.stdout
        assert ok.stderr == ""

        srv.set_credit("owner", Decimal("1.99"))
        low = run_cli("primary", "--check")
        assert low.returncode == 75
        assert "headroom" in low.stderr

        write_workspace_config(
            home / ".config", verified_on=str(today - timedelta(days=31))
        )
        lookups_before = len(srv.service.lookups)
        billing_before = len(srv.service.billing_reads)
        expired = run_cli("primary", "--check")
        assert expired.returncode == 77
        assert "spend limit" in expired.stderr
        unknown = run_cli("unknown", "--check")
        assert unknown.returncode == 77
        assert "spend limit" in unknown.stderr
        assert len(srv.service.lookups) == lookups_before
        assert len(srv.service.billing_reads) == billing_before

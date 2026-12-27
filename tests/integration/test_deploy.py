"""Offline integration tests for scripts/deploy.py against the loopback Modal gRPC fake."""

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call

import pytest

from scripts import deploy
from tests.fakes.modal_grpc import FakeModalServer
from tests.wire_helpers import write_workspace_config
from transcribe.model import APP, Failure

DEPLOY_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/deploy.py"
REPO_ROOT = DEPLOY_SCRIPT.parents[1]


def poisoned_env(tmp_path: Path) -> dict[str, str]:
    return {
        "MODAL_TOKEN_ID": "ak-poison",
        "MODAL_TOKEN_SECRET": "as-poison",
        "MODAL_SERVER_URL": "http://127.0.0.1:1",
        "MODAL_PROFILE": "wrong",
        "MODAL_CONFIG_PATH": str(tmp_path / "missing.modal.toml"),
    }


def test_deploy_check_and_deploy_commands(tmp_path, monkeypatch):
    home = tmp_path / "home"
    config = home / ".config"
    write_workspace_config(config)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    poison = poisoned_env(tmp_path)

    def check_environment(*args, **kwargs):
        assert os.environ["MODAL_PROFILE"] == "primary"
        assert not (poison.keys() - {"MODAL_PROFILE"}) & os.environ.keys()

    run = Mock(side_effect=check_environment)
    monkeypatch.setattr(subprocess, "run", run)
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, home)

        for key, value in poison.items():
            monkeypatch.setenv(key, value)
        deploy.main(["primary", "--check"])
        check_environment()
        run.assert_not_called()

        locks = [
            call(
                ["uv", "lock", "--check", "--project", REPO_ROOT / "workers" / worker],
                check=True,
            )
            for worker in ("ocr", "speech")
        ]
        for args, app in [(["--app", "transcribe-rc1"], "transcribe-rc1"), ([], APP)]:
            run.reset_mock()
            for key, value in poison.items():
                monkeypatch.setenv(key, value)
            deploy.main(["primary", *args])
            assert run.call_args_list == [
                *locks,
                call(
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
                        app,
                        "workers/app.py",
                    ],
                    cwd=REPO_ROOT,
                    check=True,
                ),
            ]

        run.reset_mock()
        run.side_effect = subprocess.CalledProcessError(1, "uv lock")
        with pytest.raises(subprocess.CalledProcessError):
            deploy.main(["primary"])
        assert run.call_args_list == locks[:1]

        run.reset_mock()
        srv.set_credit("owner", Decimal("1.99"))
        with pytest.raises(Failure, match="headroom") as err:
            deploy.main(["primary"])
        assert err.value.code == 75
        run.assert_not_called()

        lookups = list(srv.service.lookups)
        billing = list(srv.service.billing_reads)
        expired = datetime.now(UTC).date() - timedelta(days=31)
        for profile, day in (("unknown", None), ("primary", str(expired))):
            write_workspace_config(config, verified_on=day)
            for flags in ([], ["--check"]):
                with pytest.raises(Failure, match="spend limit") as err:
                    deploy.main([profile, *flags])
                assert err.value.code == 77
        assert srv.service.lookups == lookups
        assert srv.service.billing_reads == billing
        run.assert_not_called()


@pytest.mark.parametrize("verified", [False, True])
def test_deploy_close_failure(tmp_path, monkeypatch, capsys, verified):
    write_workspace_config(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    def bad_close():
        raise RuntimeError("close failed")

    async def connect(route, lifetime, *, app_name):
        lifetime.callback(bad_close)
        if not verified:
            raise Failure("identity mismatch", 77)
        return Mock(remaining=AsyncMock(return_value=Decimal("2.00")))

    monkeypatch.setattr("transcribe.provider.ModalAccount.connect", connect)
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    if verified:
        with pytest.raises(RuntimeError, match="close failed"):
            deploy.main(["primary"])
    else:
        with pytest.raises(Failure, match="identity mismatch") as err:
            deploy.main(["primary", "--check"])
        assert err.value.code == 77
        assert "teardown warning" in capsys.readouterr().err
    run.assert_not_called()


def test_deploy_subprocess_scrubs_env_and_exits_with_failure_codes(tmp_path):
    today = datetime.now(UTC).date()
    home = tmp_path / "home"
    write_workspace_config(home / ".config")

    with FakeModalServer(tmp_path) as srv:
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
            "XDG_CACHE_HOME": str(home / ".cache"),
            "PATH": os.environ["PATH"],
            **poisoned_env(tmp_path),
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

        srv.set_credit("owner", Decimal("2.00"))
        ok = run_cli("primary", "--check")
        assert ok.returncode == 0, ok.stderr
        assert "owner has $2.00 in estimated Starter credit" in ok.stdout
        assert ok.stderr == ""

        srv.set_credit("owner", Decimal("1.99"))
        low = run_cli("primary", "--check")
        assert low.returncode == 75
        assert "headroom" in low.stderr

        lookups_before = len(srv.service.lookups)
        billing_before = len(srv.service.billing_reads)
        unknown = run_cli("unknown", "--check")
        assert unknown.returncode == 77
        assert "spend limit" in unknown.stderr

        write_workspace_config(
            home / ".config", verified_on=str(today - timedelta(days=31))
        )
        expired = run_cli("primary", "--check")
        assert expired.returncode == 77
        assert "spend limit" in expired.stderr

        write_workspace_config(home / ".config")
        modal_toml.write_text("[primary", encoding="utf-8")
        malformed = run_cli("primary", "--check")
        assert malformed.returncode == 77
        assert malformed.stdout == ""
        assert "Modal" in malformed.stderr and "Traceback" not in malformed.stderr
        assert len(srv.service.lookups) == lookups_before
        assert len(srv.service.billing_reads) == billing_before
        assert not srv.service.accepted

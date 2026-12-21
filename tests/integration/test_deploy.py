"""Offline integration tests for scripts/deploy.py against the loopback Modal gRPC fake."""

import importlib.util
import subprocess
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.fakes.modal_grpc import FakeModalServer
from transcribe.model import Failure

DEPLOY_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/deploy.py"


def _load_deploy():
    spec = importlib.util.spec_from_file_location("transcribe_deploy", DEPLOY_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_config(home: Path, *, verified_on: str, name: str = "owner") -> None:
    cfg = home / ".config/transcribe"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "config.toml").write_text(
        f'[[workspace]]\nprofile = "primary"\nname = "{name}"\n'
        f"verified_on = {verified_on}\ngrant = 30\nspend_limit = 0\n"
    )


def test_deploy_check_and_deploy_commands(tmp_path, monkeypatch):
    deploy = _load_deploy()
    today = datetime.now(UTC).date()
    home = tmp_path / "home"
    home.mkdir()
    _write_config(home, verified_on=str(today))

    ran: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        ran.append([str(c) for c in cmd])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))

    with FakeModalServer(tmp_path) as srv:
        srv.write_modal_toml(home)
        monkeypatch.setenv("HOME", str(home))
        # Note: deploy.main() strips MODAL_* env vars, so modal reads server_url from $HOME/.modal.toml;
        # reset modal's cached user config so in-process test uses tmp_path's .modal.toml.
        import modal.config

        monkeypatch.setattr(modal.config, "user_config_path", str(home / ".modal.toml"))
        monkeypatch.setattr(
            modal.config, "_user_config", modal.config._read_user_config()
        )
        monkeypatch.setattr(modal.config, "_profile", "primary")

        # 1. --check succeeds with >= $2 credit and invokes zero subprocesses
        deploy.main(["primary", "--check"])
        assert ran == []

        # 2. Full deploy runs uv lock --check on both workers and modal deploy with custom --app
        deploy.main(["primary", "--app", "transcribe-rc1"])
        assert len(ran) == 3
        assert ran[0][:3] == ["uv", "lock", "--check"] and ran[0][-1].endswith(
            "workers/ocr"
        )
        assert ran[1][:3] == ["uv", "lock", "--check"] and ran[1][-1].endswith(
            "workers/speech"
        )
        assert "--profile" in ran[2] and "primary" in ran[2]
        assert "--env" in ran[2] and "main" in ran[2]
        assert "--name" in ran[2] and "transcribe-rc1" in ran[2]

        # 3. Credit < $2 fails with exit 75 before any subprocess
        ran.clear()
        srv.set_credit("owner", Decimal("1.99"))
        with pytest.raises(Failure, match="headroom") as err:
            deploy.main(["primary"])
        assert err.value.code == 75 and ran == []
        srv.set_credit("owner", Decimal("25.00"))

        # 4. Expired enrollment or unknown profile fails with exit 77 before connecting
        _write_config(home, verified_on=str(today - timedelta(days=31)))
        with pytest.raises(Failure, match="spend limit") as err:
            deploy.main(["primary", "--check"])
        assert err.value.code == 77
        with pytest.raises(Failure, match="spend limit") as err:
            deploy.main(["unknown", "--check"])
        assert err.value.code == 77

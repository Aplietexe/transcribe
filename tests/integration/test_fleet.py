import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fakes.modal_grpc import FakeModalServer
from tests.wire_helpers import write_workspace_config


@pytest.mark.parametrize("skew", [False, True])
def test_fleet_with_eligible_project_never_contacts_modal(tmp_path, skew):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "transcribe-filter").symlink_to(sys.prefix)
    local = tmp_path / ".local/bin"
    local.mkdir(parents=True)
    uv = shutil.which("uv")
    assert uv
    (local / "uv").symlink_to(uv)
    for exe in ("transcribe", "transcribe-host"):
        (local / exe).symlink_to(Path(sys.prefix) / "bin" / exe)

    rules = f'[[rule]]\npath = "{tmp_path}"\nallow = ["owner"]'
    write_workspace_config(tmp_path / "config", rules=rules)
    client = tmp_path / "mac/transcribe"
    client.mkdir(parents=True)
    (client / "config.toml").write_text(f'host = "wsl"\n{rules}')

    shims = tmp_path / "bin"
    shims.mkdir()
    ssh = shims / "ssh"
    ssh.write_text(
        """#!/bin/bash
set -euo pipefail
if [[ $1 == mac ]]; then
    export PATH="$HOME/bin" XDG_CONFIG_HOME="$HOME/mac"
    exec /bin/bash -c "$2"
fi
[[ ${@: -2:1} == wsl ]]
export XDG_CONFIG_HOME="$HOME/config" XDG_CACHE_HOME="$REMOTE_CACHE"
/bin/bash -c "${!#}" | /usr/bin/tee -a "$HOME/received"
"""
    )
    ssh.chmod(0o755)
    env = {
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "REMOTE_CACHE": str(tmp_path / ("other" if skew else "cache")),
        "UV_TOOL_DIR": str(tools),
        "PATH": f"{shims}:{local}",
    }
    wheel = tmp_path / "reference.whl"
    wheel.write_bytes(b"reference")
    script = Path("scripts/verify_fleet.py").resolve()
    with FakeModalServer(tmp_path) as server:
        server.write_modal_toml(tmp_path)
        result = subprocess.run(
            [sys.executable, script, "--hosts", "wsl", "mac", "--wheel", wheel],
            cwd=tmp_path,
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert len(server.service.accepted) == 0
        assert server.service.lookups == server.service.billing_reads == []
    assert not (tmp_path / "cache/transcribe").exists()
    assert not (tmp_path / "other/transcribe").exists()
    if skew:
        assert result.returncode != 0 and "cache root skew" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "received").stat().st_size > 160 * 1024
    sizes, _ = json.JSONDecoder().raw_decode(
        result.stdout.split("Large-frame client bytes: ")[1]
    )
    assert sizes["wsl"] == sizes["mac"] > 160 * 1024
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert f"Reference wheel SHA-256: {digest}" in result.stdout
    assert "installed files were not compared" in result.stdout

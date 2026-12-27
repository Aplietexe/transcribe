import json
import os
import subprocess
import sys
from pathlib import Path

from tests.fakes.modal_grpc import FakeModalServer
from tests.wire_helpers import write_workspace_config


def test_fleet_with_eligible_project_never_contacts_modal(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "transcribe-filter").symlink_to(sys.prefix)
    env = {
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "UV_TOOL_DIR": str(tools),
        "PATH": f"{sys.prefix}/bin:{os.environ['PATH']}",
    }
    write_workspace_config(
        tmp_path / "config",
        rules=f'[[rule]]\npath = "{tmp_path}"\nallow = ["owner"]',
    )
    with FakeModalServer(tmp_path) as server:
        server.write_modal_toml(tmp_path)
        result = subprocess.run(
            [
                sys.executable,
                Path("scripts/verify_fleet.py").resolve(),
                "--hosts",
                "wsl",
            ],
            cwd=tmp_path,
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert len(server.service.accepted) == 0
        assert server.service.lookups == server.service.billing_reads == []
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "cache/transcribe").exists()
    sizes, _ = json.JSONDecoder().raw_decode(
        result.stdout.split("Large-frame CLI bytes: ")[1]
    )
    assert sizes["wsl"] > 160 * 1024

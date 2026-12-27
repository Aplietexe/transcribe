#!/usr/bin/env -S PYTHONPATH=. uv run --quiet --locked --extra host python
"""Run shell commands with this version of transcribe, an empty home and a stand-in for Modal."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.fakes.modal_grpc import FakeModalServer
from tests.wire_helpers import write_workspace_config

with (
    tempfile.TemporaryDirectory() as folder,
    FakeModalServer(home := Path(folder)) as modal,
):
    modal.write_modal_toml(home)
    write_workspace_config(home / ".config")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XDG_", "MODAL_"))}
    env["HOME"] = folder
    code = subprocess.call(["bash", "-c", sys.argv[1]], env=env)
sys.exit(code)

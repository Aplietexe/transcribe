#!/usr/bin/env -S PYTHONPATH=. uv run --quiet --locked --extra host python
"""Run shell commands with this version of transcribe, an empty home and a stand-in for Modal."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.modal_server import ModalServer

with tempfile.TemporaryDirectory() as folder, ModalServer(Path(folder)) as modal:
    env = os.environ | modal.set_up(Path(folder))
    code = subprocess.call(["bash", "-c", sys.argv[1]], env=env)
sys.exit(code)

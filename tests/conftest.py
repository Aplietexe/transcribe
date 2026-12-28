import hashlib
import io
from pathlib import Path

import pytest

from tests.modal_server import ModalServer
from transcribe import Failure, host


@pytest.fixture
def modal(tmp_path_factory):
    with ModalServer(tmp_path_factory.mktemp("modal")) as server:
        yield server


@pytest.fixture
def ask(tmp_path, monkeypatch):
    """Run the helper in this process, with a function in the place of Modal's model."""
    monkeypatch.setenv("HOME", str(tmp_path))

    def ask(model, file: Path, *options: str) -> tuple[int, str]:
        class Model:
            def __init__(self, workspaces, allowed):
                pass

            def submit(self, kind, data, lang):
                self.reply = model({"data": data, "lang": lang})
                return "one call"

            def fetch(self, number):
                return self.reply

        # One unit after the other, so that each reply goes with its unit.
        monkeypatch.setattr(host, "AT_ONCE", 1)
        monkeypatch.setattr(host, "Remote", Model)
        data, output = file.read_bytes(), io.BytesIO()
        arguments = [hashlib.sha256(data).hexdigest(), *options]
        try:
            code = host.serve(arguments, io.BytesIO(data), output)
        except Failure as failure:
            return failure.code, str(failure)
        return code, output.getvalue().decode()

    return ask

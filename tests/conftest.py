import hashlib
import io
from pathlib import Path

import pytest

from tests.modal_server import ModalServer
from transcribe import Failure, host
from transcribe.remote import Remote


@pytest.fixture
def modal(tmp_path_factory):
    with ModalServer(tmp_path_factory.mktemp("modal")) as server:
        yield server


@pytest.fixture
def ask(modal, tmp_path, monkeypatch):
    """Run the helper in this process. Give the code, the text and the reason."""
    for name, value in modal.set_up(tmp_path).items():
        monkeypatch.setenv(name, value)

    def ask(file: Path, *options: str) -> tuple[int, str, str]:
        data, output = file.read_bytes(), io.BytesIO()
        arguments = [hashlib.sha256(data).hexdigest(), *options]
        try:
            code, why = host.serve(arguments, io.BytesIO(data), output, Remote()), ""
        except Failure as failure:
            code, why = failure.code, str(failure)
        return code, output.getvalue().decode(), why

    return ask

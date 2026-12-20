import asyncio
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from transcribe.billing import NotSubmitted, TerminalFailure
from transcribe.model import Request


@pytest.fixture
def provider(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "modal.toml"))
    import modal

    from transcribe.provider import ModalAccount

    return modal, ModalAccount(
        create_autospec(modal.Client, instance=True), modal.Workspace.from_context()
    )


def test_call_statuses(provider, monkeypatch):
    modal, account = provider
    for failure, status in [
        (modal.exception.TimeoutError, modal.exception.TimeoutError),
        (modal.exception.ConnectionError, modal.exception.ConnectionError),
        (modal.exception.FunctionTimeoutError, TerminalFailure),
        (modal.exception.InternalFailure, TerminalFailure),
        (modal.exception.OutputExpiredError, TerminalFailure),
        (modal.exception.RemoteError, TerminalFailure),
    ]:

        async def get(timeout, error=failure):
            raise error("test")

        def lookup(handle, client):
            assert handle == "fc-synthetic"
            return SimpleNamespace(get=SimpleNamespace(aio=get))

        monkeypatch.setattr(modal.FunctionCall, "from_id", lookup)
        with pytest.raises(status):
            asyncio.run(account.fetch("fc-synthetic"))


def test_queue_refusals(provider, monkeypatch):
    modal, account = provider
    request = Request(protocol=1, digest="1" * 64, kind="image", pages=(1,))

    async def ready():
        pass

    for reason, code in [
        ("Could not create function call - the input queue seems to be full", 75),
        ("lost reply", None),
    ]:

        async def submit(data, problem=reason):
            assert data == {"data": b"synthetic", "lang": "auto"}
            raise RuntimeError(problem)

        class Worker:
            hydrate = SimpleNamespace(aio=ready)
            recognize = SimpleNamespace(spawn=SimpleNamespace(aio=submit))

        def lookup(app, worker, client, environment_name):
            assert environment_name == "main" and worker == "OCR"
            return Worker

        monkeypatch.setattr(modal.Cls, "from_name", lookup)
        if code:
            with pytest.raises(NotSubmitted) as caught:
                asyncio.run(account.submit(request, b"synthetic"))
            assert caught.value.code == code
        else:
            with pytest.raises(RuntimeError, match="lost reply"):
                asyncio.run(account.submit(request, b"synthetic"))

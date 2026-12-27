"""Where work may go, with the real library of Modal in this process."""

import hashlib
import io
import itertools
import random

import pytest

from tests import marks
from transcribe import Failure, host, remote


@pytest.fixture
def try_page(modal, tmp_path, monkeypatch):
    for name, value in modal.set_up(tmp_path).items():
        monkeypatch.setenv(name, value)
    fresh = itertools.count()

    def try_page(*options: str) -> tuple[int, str]:
        """Ask for a page that nobody has asked for. Where did it go?"""
        number = marks.mark(next(fresh))
        data = marks.pdf(tmp_path / "page.pdf", [number]).read_bytes()
        before, output = len(modal.calls), io.BytesIO()
        arguments = [hashlib.sha256(data).hexdigest(), *options]
        try:
            code = host.serve(arguments, io.BytesIO(data), output)
        except Failure as failure:
            code = failure.code
        assert output.getvalue().decode() == (
            f"## Page 1\n\nmark {number}\n\n" if not code else ""
        )
        places = [call.workspace for call in modal.calls[before:]]
        return code, ",".join(places)

    return try_page


def test_only_where_it_is_free_and_allowed(modal, try_page):
    chance = random.Random(2)
    for _ in range(150):
        free, later = [], False
        for account in modal.workspaces.values():
            account.credit = chance.choice([30, 25.19, 0.01, 0, -0.5])
            account.charge = chance.choice(["0E-8", "0", "0.01000000", "12.5"])
            account.refuses = chance.random() < 0.1
            account.belongs_to = chance.choice(["", "", "", "somebody"])
        allowed = chance.choice([None, ["one"], ["two"], ["one", "two"], ["three"]])
        for name, account in modal.workspaces.items():
            if allowed is not None and name not in allowed:
                continue
            fine = not (account.refuses or account.belongs_to or float(account.charge))
            if fine and account.credit > 0:
                free.append(name)
            later |= fine
        options = [] if allowed is None else ["--allow", ",".join(allowed)]
        code, place = try_page(*options)
        if free:
            assert (code, place) == (0, free[0])
        else:
            assert (code, place) == (75 if later else 77, "")


def test_long_and_forgotten_work(modal, try_page, monkeypatch):
    monkeypatch.setattr(remote, "ASK_AGAIN", 0.1)
    modal.seconds = 0.5
    assert try_page() == (0, "one")
    modal.seconds, modal.forgets = 0, True
    assert try_page() == (1, "one")

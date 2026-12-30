"""Where work may go, with the real library of Modal in this process."""

import itertools
import random

import pytest

from tests import marks
from transcribe import remote


@pytest.fixture
def try_page(modal, ask, tmp_path):
    fresh = itertools.count()

    def try_page() -> tuple[int, str]:
        """Ask for a page that nobody has asked for. Where did it go?"""
        number, before = marks.mark(next(fresh)), len(modal.calls)
        code, text, _ = ask(marks.pdf(tmp_path / "page.pdf", [number]))
        assert text == ("" if code else f"## Page 1\n\nmark {number}\n\n")
        return code, ",".join(call.workspace for call in modal.calls[before:])

    return try_page


def test_only_where_it_is_free(modal, try_page):
    chance = random.Random(2)
    for _ in range(150):
        free, later = [], False
        for account in modal.workspaces.values():
            account.credit = chance.choice([30, 25.19, 0.01, 0, -0.5])
            account.charge = chance.choice(["0E-8", "0", "0.01000000", "12.5"])
            account.refuses = chance.random() < 0.1
            account.belongs_to = chance.choice(["", "", "", "somebody"])
        for name, account in modal.workspaces.items():
            fine = not (account.refuses or account.belongs_to or float(account.charge))
            if fine and account.credit > 0:
                free.append(name)
            later |= fine
        code, place = try_page()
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

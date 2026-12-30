"""Where work may go, with the real library of Modal in this process."""

import itertools

import pytest

from tests import marks
from tests.modal_server import Workspace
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


# What a workspace can be like, and what follows if there is only this one.
STATES: list[tuple[int, dict]] = [
    (0, {"credit": 30, "charge": "0"}),
    (0, {"credit": 0.01, "charge": "0E-8"}),
    (75, {"credit": 0}),
    (75, {"credit": -0.5}),
    (75, {"down": True}),
    (77, {"charge": "0.01000000"}),
    (77, {"charge": "0.01000000", "credit": 0}),
    (77, {"refuses": True}),
    (77, {"belongs_to": "somebody"}),
    (77, {"belongs_to": "somebody", "credit": 0}),
]


@pytest.mark.parametrize("first", STATES, ids=str)
def test_only_where_it_is_free(first, modal, try_page):
    for second in STATES:
        pair = dict(zip(modal.workspaces, (first, second), strict=True))
        for name, (_, state) in pair.items():
            modal.workspaces[name] = Workspace(name, **state)
        free = [name for name, (code, _) in pair.items() if code == 0]
        later = 75 in (first[0], second[0])
        expected = (0, free[0]) if free else (75 if later else 77, "")
        assert try_page() == expected, second


def test_long_and_forgotten_work(modal, try_page, monkeypatch):
    monkeypatch.setattr(remote, "ASK_AGAIN", 0.1)
    modal.seconds = 0.5
    assert try_page() == (0, "one")
    modal.seconds, modal.forgets = 0, True
    assert try_page() == (1, "one")

"""Opt-in gate for live Modal GPU tests."""

import os

import pytest


@pytest.fixture(autouse=True)
def _require_live_opt_in() -> None:
    if os.environ.get("TRANSCRIBE_LIVE") != "synthetic-l4":
        pytest.fail("live suite requires TRANSCRIBE_LIVE=synthetic-l4")

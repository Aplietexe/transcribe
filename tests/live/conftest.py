import os

import pytest

from transcribe.config import Settings, settings


@pytest.fixture(autouse=True)
def live_settings() -> Settings:
    if os.environ.get("TRANSCRIBE_LIVE") != "synthetic-l4":
        pytest.fail("live suite requires TRANSCRIBE_LIVE=synthetic-l4")
    return settings()

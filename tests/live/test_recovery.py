"""Interrupt an accepted OCR call and reconnect through a fresh Modal client."""

import asyncio
import hashlib
import io
import os
from contextlib import AsyncExitStack

import pytest
from PIL import Image, ImageDraw, ImageFont

from transcribe.billing import Router
from transcribe.cache import Cache
from transcribe.config import settings
from transcribe.model import Layout, Request


@pytest.mark.timeout(1600)
def test_batched_receipt_survives_cancellation(tmp_path):
    if os.environ.get("TRANSCRIBE_LIVE") != "synthetic-l4":
        pytest.fail("live suite requires TRANSCRIBE_LIVE=synthetic-l4")
    from transcribe.provider import ModalAccount

    (workspace,) = settings().workspace
    image = Image.new("RGB", (850, 450), "white")
    ImageDraw.Draw(image).text(
        (50, 80), "ORANGE NOTEBOOK", font=ImageFont.load_default(54), fill="black"
    )
    buf = io.BytesIO()
    image.save(buf, "PNG")
    data = buf.getvalue()
    req = Request(
        protocol=1, digest=hashlib.sha256(data).hexdigest(), kind="image", pages=(1,)
    )
    calls = []

    async def send_image(page):
        return data

    async def unexpected(page):
        pytest.fail("recovery requested a second upload")

    class Disconnect(ModalAccount):
        async def fetch(self, call_id: str):
            calls.append(call_id)
            print("accepted", workspace.name, call_id, flush=True)
            raise asyncio.CancelledError

    async def invoke(account, media):
        async with AsyncExitStack() as lifetime:

            async def connect(route):
                return await account.connect(route, lifetime)

            return await Cache(tmp_path, Router([workspace], connect)).recognize(
                req, 1, media
            )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(invoke(Disconnect, send_image))
    assert len(calls) == 1 and calls[0].startswith("fc-")
    recovered = asyncio.run(invoke(ModalAccount, unexpected))
    assert (
        isinstance(recovered, Layout)
        and "ORANGE" in recovered.html.upper()
        and "NOTEBOOK" in recovered.html.upper()
    )
    print("recovered", workspace.name, calls[0], flush=True)

"""Interrupt an accepted OCR call and reconnect through a fresh Modal client."""

import asyncio
import hashlib
import io
from contextlib import AsyncExitStack

import pytest
from PIL import Image, ImageDraw, ImageFont

from transcribe.billing import Router
from transcribe.cache import Cache
from transcribe.model import Layout, Request


@pytest.mark.timeout(1600, func_only=True)
def test_batched_receipt_survives_cancellation(tmp_path, live_settings):
    from transcribe.provider import ModalAccount

    (workspace,) = live_settings.workspace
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
    submissions = 0
    accepted: str | None = None
    fetches: list[str] = []

    async def send_image(page):
        return data

    async def unexpected(page):
        pytest.fail("recovery requested a second upload")

    class Probe(ModalAccount):
        async def submit(self, request: Request, data: bytes) -> str:
            nonlocal submissions, accepted
            submissions += 1
            if submissions > 1:
                pytest.fail("attempted a second submission")
            accepted = await super().submit(request, data)
            print("accepted", workspace.name, accepted, flush=True)
            return accepted

        async def fetch(self, call_id: str):
            fetches.append(call_id)
            assert call_id == accepted
            if len(fetches) == 1:
                raise asyncio.CancelledError
            return await super().fetch(call_id)

    async def invoke(media):
        async with AsyncExitStack() as lifetime:

            async def connect(route):
                return await Probe.connect(route, lifetime)

            return await Cache(tmp_path, Router([workspace], connect)).recognize(
                req, 1, media
            )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(invoke(send_image))
    assert accepted is not None and accepted.startswith("fc-")
    assert fetches == [accepted]
    recovered = asyncio.run(invoke(unexpected))
    assert fetches == [accepted, accepted]
    assert (
        isinstance(recovered, Layout)
        and "ORANGE" in recovered.html.upper()
        and "NOTEBOOK" in recovered.html.upper()
    )
    print("recovered", workspace.name, fetches[1], flush=True)

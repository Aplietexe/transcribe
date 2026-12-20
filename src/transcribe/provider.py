import asyncio
import tomllib
import traceback
from contextlib import AsyncExitStack
from decimal import Decimal
from pathlib import Path

import modal

from .billing import NotSubmitted, TerminalFailure, balance
from .config import Workspace
from .model import APP, Failure, Request


class ModalAccount:
    def __init__(self, client: modal.Client, workspace: modal.Workspace):
        self.client = client
        self.workspace = workspace

    @classmethod
    async def connect(
        cls, route: Workspace, lifetime: AsyncExitStack
    ) -> "ModalAccount":
        try:
            with (Path.home() / ".modal.toml").open("rb") as f:
                auth = tomllib.load(f)[route.profile]
            async with asyncio.timeout(30):
                client = await modal.Client.from_credentials.aio(
                    auth["token_id"], auth["token_secret"]
                )
                lifetime.push_async_callback(client.close.aio)
                workspace = modal.Workspace.from_context(client=client)
                await workspace.hydrate.aio()
        except Exception as e:
            raise Failure(f"could not verify profile {route.profile}", 77) from e
        if workspace.name != route.name:
            raise Failure("authenticated workspace differs from enrollment", 77)
        return cls(client, workspace)

    async def remaining(self) -> Decimal:
        try:
            async with asyncio.timeout(30):
                summary = await self.workspace.billing.summary.aio()
                return balance(summary.billed_cost, summary.adjustments)
        except Exception as e:
            raise Failure("unable to verify billing", 77) from e

    async def submit(self, request: Request, data: bytes) -> str:
        name = "Speech" if request.kind == "speech" else "OCR"
        try:
            worker = modal.Cls.from_name(
                APP, name, environment_name="main", client=self.client
            )
            await worker.hydrate.aio()
        except Exception as e:
            raise NotSubmitted(
                f"{APP}/{name} unavailable in {self.workspace.name}", 75
            ) from e
        try:
            call = await worker().recognize.spawn.aio(
                {"data": data, "lang": request.lang}
            )
        except modal.exception.ResourceExhaustedError as e:
            raise NotSubmitted("Modal capacity or credit limit reached", 75) from e
        except (modal.exception.AuthError, modal.exception.PermissionDeniedError) as e:
            raise NotSubmitted("Modal rejected authorization", 77) from e
        except Exception as e:
            if (
                str(e)
                == "Could not create function call - the input queue seems to be full"
            ):
                raise NotSubmitted("Modal input queue is full", 75) from e
            raise
        return call.object_id

    async def fetch(self, call_id: str) -> object:
        call = modal.FunctionCall.from_id(call_id, client=self.client)
        try:
            return await call.get.aio(timeout=4500)
        except (
            modal.exception.FunctionTimeoutError,
            modal.exception.OutputExpiredError,
            modal.exception.RemoteError,
            modal.exception.InternalFailure,
            modal.exception.ExecutionError,
        ) as exc:
            raise TerminalFailure(
                f"call {call_id} ended with {type(exc).__name__}"
            ) from exc
        except Exception as exc:
            if hasattr(exc, "__line_cache__") or any(
                frame.filename.startswith("<ta-")
                for frame in traceback.extract_tb(exc.__traceback__)
            ):
                raise TerminalFailure(
                    f"worker failed in {call_id} ({type(exc).__name__})"
                ) from exc
            raise

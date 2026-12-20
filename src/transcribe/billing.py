import asyncio
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Protocol

from .config import Workspace
from .model import Failure, Request


class Rejected(Failure):
    """The provider confirmed it rejected this submission."""


class Account(Protocol):
    async def remaining(self) -> Decimal: ...
    async def submit(self, request: Request, data: bytes) -> str: ...
    async def fetch(self, call_id: str) -> object: ...


def balance(billed: Decimal, adjustments: Mapping[str, Decimal]) -> Decimal:
    used = adjustments.get("Credits")
    if (
        not isinstance(used, Decimal)
        or not used.is_finite()
        or not -30 <= used <= 0
        or billed != 0
        or adjustments.get("Plan Cost") != 0
    ):
        raise Failure("unable to verify Starter credits and zero charges", 77)
    return Decimal(30) + used


def required(request: Request) -> Decimal:
    seconds = 900
    if request.kind == "speech":
        seconds += max(300, int(request.duration))
    else:
        seconds += 300 * min(4, len(request.pages))
    return Decimal("0.50") + Decimal(seconds) * Decimal("0.00050")


class Router:
    def __init__(
        self,
        workspaces: list[Workspace],
        connect: Callable[[Workspace], Awaitable[Account]],
    ):
        self.workspaces = workspaces
        self.connect = connect
        self.lock = asyncio.Lock()
        self.accounts: dict[str, Account] = {}
        self.pinned: str | None = None
        self.left = 0
        self.checked = 0.0

    async def account(self, workspace: Workspace) -> Account:
        if workspace.name not in self.accounts:
            self.accounts[workspace.name] = await self.connect(workspace)
        return self.accounts[workspace.name]

    async def choose(
        self, request: Request, recover: str | None = None
    ) -> tuple[str, Account]:
        async with self.lock:
            today = datetime.now(UTC).date()
            low = False
            for w in self.workspaces:
                if request.scope is not None and w.name not in request.scope:
                    continue
                if recover:
                    if w.name == recover:
                        return w.name, await self.account(w)
                    continue
                if self.pinned and w.name != self.pinned:
                    continue
                if not verified(w.verified_on, today):
                    continue
                try:
                    account = await self.account(w)
                    now = asyncio.get_running_loop().time()
                    if not self.left or now - self.checked >= 60:
                        if await account.remaining() < required(request):
                            low = True
                            continue
                        self.pinned = w.name
                        self.left = 4 if request.kind == "pdf" else 1
                        self.checked = now
                    self.left -= 1
                    return w.name, account
                except Failure as error:
                    if error.code == 75:
                        low = True
                    continue
            if low:
                raise Failure("insufficient credit or unavailable capacity", 75)
            raise Failure(
                "no authorized workspace with verified spending protection", 77
            )


def verified(checked: date, today: date) -> bool:
    return 0 <= (today - checked).days < 31

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from decimal import Decimal
from functools import partial
from typing import Protocol

from .config import Workspace
from .model import Failure, Request


class NotSubmitted(Failure): ...


class TerminalFailure(Failure): ...


class Account(Protocol):
    async def remaining(self) -> Decimal: ...
    async def submit(self, request: Request, data: bytes) -> str: ...
    async def fetch(self, call_id: str) -> object: ...


class AccountWithLookup:
    admit: Callable[[Request], Awaitable[None]] | None = None


def balance(billed: Decimal, adjustments: Mapping[str, Decimal]) -> Decimal:
    used = adjustments.get("Credits")
    if (
        not isinstance(used, Decimal)
        or not used.is_finite()
        or used > 0
        or billed != 0
        or adjustments.get("Plan Cost") != 0
    ):
        raise Failure("unable to verify Starter credits and zero charges", 77)
    return Decimal(30) + used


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
        self.pinned: Workspace | None = None
        self.stopped: NotSubmitted | None = None

    async def account(self, workspace: Workspace) -> Account:
        if workspace.name not in self.accounts:
            account = await self.connect(workspace)
            if isinstance(account, AccountWithLookup):
                account.admit = partial(self.admit, account)
            self.accounts[workspace.name] = account
        return self.accounts[workspace.name]

    def stop(self, page: int, cause: Failure) -> None:
        if self.stopped is None:
            self.stopped = NotSubmitted(
                f"submission stopped by unit {page}: {cause}", cause.code
            )

    async def admit(self, account: Account, request: Request) -> None:
        async with self.lock:
            if self.stopped:
                raise self.stopped
            w = self.pinned
            if (
                w is None
                or account is not self.accounts[w.name]
                or (request.scope is not None and w.name not in request.scope)
            ):
                raise NotSubmitted("workspace differs from pinned account", 77)

    async def submit(self, request: Request, data: bytes) -> str:
        if self.pinned is None:
            raise NotSubmitted("no workspace chosen for submission", 77)
        account = self.accounts[self.pinned.name]
        if isinstance(account, AccountWithLookup):
            return await account.submit(request, data)
        await self.admit(account, request)
        return await account.submit(request, data)

    async def choose(
        self, request: Request, recover: str | None = None
    ) -> tuple[str, Account]:
        async with self.lock:
            low_reason: str | None = None
            for w in self.workspaces:
                if request.scope is not None and w.name not in request.scope:
                    continue
                if recover:
                    if w.name == recover:
                        return w.name, await self.account(w)
                    continue
                if self.pinned and w != self.pinned:
                    continue
                if self.stopped:
                    raise self.stopped
                try:
                    account = await self.account(w)
                    if w != self.pinned:
                        if await account.remaining() <= 0:
                            raise Failure(f"no free credit left in {w.name}", 75)
                        self.pinned = w
                    return w.name, account
                except Failure as error:
                    if error.code == 75:
                        low_reason = str(error)
            if recover:
                raise Failure(
                    f"workspace {recover} is not authorized or enrolled to recover pending call",
                    77,
                )
            if low_reason:
                raise Failure(low_reason, 75)
            raise Failure("no authorized workspace without charges", 77)

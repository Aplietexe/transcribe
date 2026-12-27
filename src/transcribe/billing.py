import asyncio
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, date, datetime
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


def submit_timeout(data: bytes) -> asyncio.Timeout:
    return asyncio.timeout(300 + len(data) / 262144)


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
        *,
        today: Callable[[], date] | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.workspaces = workspaces
        self.connect = connect
        self._today = today or (lambda: datetime.now(UTC).date())
        self._clock = clock or (lambda: asyncio.get_running_loop().time())
        self.lock = asyncio.Lock()
        self.accounts: dict[str, Account] = {}
        self.pinned: Workspace | None = None
        self.stopped: NotSubmitted | None = None
        self.left = 0
        self.checked = 0.0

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

    def _check_enrollment(self, w: Workspace) -> None:
        if self.stopped:
            raise self.stopped
        if not verified(w.verified_on, self._today()):
            raise NotSubmitted("workspace verification expired", 77)

    async def _check(self, w: Workspace, account: Account, request: Request) -> None:
        self._check_enrollment(w)
        now = self._clock()
        if not self.left or now - self.checked >= 60:
            try:
                credit = await account.remaining()
            except Failure as exc:
                raise NotSubmitted(str(exc), exc.code) from exc
            self._check_enrollment(w)
            if self._clock() - now >= 60:
                raise NotSubmitted("billing check timed out", 75)
            if credit < required(request):
                raise NotSubmitted(f"insufficient credit in {w.name}", 75)
            self.left = 4 if request.kind == "pdf" else 1
            self.checked = now

    async def admit(self, account: Account, request: Request) -> None:
        async with self.lock:
            w = self.pinned
            if (
                w is None
                or account is not self.accounts[w.name]
                or (request.scope is not None and w.name not in request.scope)
            ):
                raise NotSubmitted("workspace differs from pinned account", 77)
            await self._check(w, account, request)
            self.left -= 1

    async def submit(self, request: Request, data: bytes) -> str:
        if self.pinned is None:
            raise NotSubmitted("no verified workspace for submission", 77)
        account = self.accounts[self.pinned.name]
        if isinstance(account, AccountWithLookup):
            return await account.submit(request, data)
        await self.admit(account, request)
        async with submit_timeout(data):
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
                try:
                    self._check_enrollment(w)
                    account = await self.account(w)
                    await self._check(w, account, request)
                    self.pinned = w
                    return w.name, account
                except Failure as error:
                    if error is self.stopped:
                        raise
                    if error.code == 75:
                        low_reason = str(error)
            if recover:
                raise Failure(
                    f"workspace {recover} is not authorized or enrolled to recover pending call",
                    77,
                )
            if low_reason:
                raise Failure(
                    f"insufficient credit or unavailable capacity: {low_reason}", 75
                )
            raise Failure(
                "no authorized workspace with verified spending protection", 77
            )


def verified(checked: date, today: date) -> bool:
    return 0 <= (today - checked).days < 31

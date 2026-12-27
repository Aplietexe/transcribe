import asyncio
import inspect
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import suppress
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Protocol

from .config import Workspace
from .model import Failure, Request

PROBE_WAVE_SIZE = 16
FAST_PROBE_WAVE_SIZE = 32


class NotSubmitted(Failure): ...


class TerminalFailure(Failure): ...


class Account(Protocol):
    async def remaining(self) -> Decimal: ...
    async def submit(self, request: Request, data: bytes) -> str: ...
    async def fetch(self, call_id: str) -> object: ...


class Prober(Protocol):
    async def probe(self, workspace: Workspace, /) -> Decimal: ...
    async def open_verified(self, workspace: Workspace, /) -> Account: ...
    async def close_probe(self) -> None: ...


async def _close_account(account: Account) -> None:
    close = getattr(account, "close", None)
    if callable(close):
        result = close()
        if inspect.isawaitable(result):
            await result


def _waves(candidates: list[Workspace], wave_size: int) -> Iterator[list[Workspace]]:
    if not candidates:
        return
    yield candidates[:1]
    for start in range(1, len(candidates), wave_size):
        yield candidates[start : start + wave_size]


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
        prober: Prober | None = None,
        today: Callable[[], date] | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.workspaces = workspaces
        self.connect = connect
        self._prober = prober
        self._today = today or (lambda: datetime.now(UTC).date())
        self._clock = clock or (lambda: asyncio.get_running_loop().time())
        self.lock = asyncio.Lock()
        self.accounts: dict[str, Account] = {}
        self.pinned: str | None = None
        self.left = 0
        self.checked = 0.0

    async def account(self, workspace: Workspace) -> Account:
        if workspace.name not in self.accounts:
            self.accounts[workspace.name] = await self.connect(workspace)
        return self.accounts[workspace.name]

    def _pin(
        self, name: str, account: Account, request: Request, now: float
    ) -> tuple[str, Account]:
        self.accounts[name] = account
        self.pinned = name
        self.left = 4 if request.kind == "pdf" else 1
        self.checked = now
        self.left -= 1
        return name, account

    async def _select_with_prober(
        self, request: Request, candidates: list[Workspace]
    ) -> tuple[str, Account]:
        assert self._prober is not None
        prober = self._prober
        need = required(request)
        low_reason: str | None = None

        async def _probe_one(
            w: Workspace,
        ) -> tuple[Decimal | None, Failure | None]:
            try:
                existing = self.accounts.get(w.name)
                if existing is not None:
                    credit = await existing.remaining()
                else:
                    credit = await prober.probe(w)
            except Failure as exc:
                return None, exc
            return credit, None

        try:
            for batch in _waves(candidates, FAST_PROBE_WAVE_SIZE):
                tasks = [asyncio.create_task(_probe_one(w)) for w in batch]
                winner_idx: int | None = None
                chosen: tuple[str, Account] | None = None
                try:
                    for idx, (w, task) in enumerate(zip(batch, tasks, strict=True)):
                        credit, error = await task
                        if error is not None:
                            if error.code == 75:
                                low_reason = str(error)
                            continue
                        assert credit is not None
                        if credit < need:
                            low_reason = f"insufficient credit in {w.name}"
                            continue
                        now = self._clock()
                        account = self.accounts.get(w.name)
                        if account is None:
                            try:
                                account = await prober.open_verified(w)
                            except Failure as open_error:
                                if open_error.code == 75:
                                    low_reason = str(open_error)
                                continue
                        winner_idx = idx
                        chosen = self._pin(w.name, account, request, now)
                        break
                finally:
                    for idx, task in enumerate(tasks):
                        if idx != winner_idx and not task.done():
                            task.cancel()
                    await asyncio.gather(
                        *(t for idx, t in enumerate(tasks) if idx != winner_idx),
                        return_exceptions=True,
                    )
                if chosen is not None:
                    return chosen
        finally:
            await prober.close_probe()
        if low_reason:
            raise Failure(
                f"insufficient credit or unavailable capacity: {low_reason}", 75
            )
        raise Failure("no authorized workspace with verified spending protection", 77)

    async def _select_with_connect(
        self, request: Request, candidates: list[Workspace]
    ) -> tuple[str, Account]:
        need = required(request)
        low_reason: str | None = None

        async def _try_one(
            w: Workspace,
        ) -> tuple[Account | None, Failure | None, bool]:
            existing = self.accounts.get(w.name)
            created = False
            account = existing
            try:
                if account is None:
                    account = await self.connect(w)
                    created = True
                credit = await account.remaining()
            except Failure as exc:
                if created and account is not None:
                    with suppress(Exception):
                        await _close_account(account)
                return None, exc, False
            except BaseException:
                if created and account is not None:
                    with suppress(Exception):
                        await _close_account(account)
                raise
            if credit < need:
                if created:
                    with suppress(Exception):
                        await _close_account(account)
                return None, None, False
            return account, None, created

        for batch in _waves(candidates, PROBE_WAVE_SIZE):
            tasks = [asyncio.create_task(_try_one(w)) for w in batch]
            winner_idx: int | None = None
            winner: tuple[Workspace, Account] | None = None
            try:
                for idx, (w, task) in enumerate(zip(batch, tasks, strict=True)):
                    account, error, _created = await task
                    if error is not None:
                        if error.code == 75:
                            low_reason = str(error)
                        continue
                    if account is None:
                        low_reason = f"insufficient credit in {w.name}"
                        continue
                    winner_idx = idx
                    winner = (w, account)
                    break
            finally:
                for idx, task in enumerate(tasks):
                    if idx != winner_idx and not task.done():
                        task.cancel()
                others = await asyncio.gather(
                    *(t for idx, t in enumerate(tasks) if idx != winner_idx),
                    return_exceptions=True,
                )
                for res in others:
                    if isinstance(res, tuple):
                        loser_account, _, loser_created = res
                        if loser_created and loser_account is not None:
                            with suppress(Exception):
                                await _close_account(loser_account)
            if winner is not None:
                w, account = winner
                return self._pin(w.name, account, request, self._clock())
        if low_reason:
            raise Failure(
                f"insufficient credit or unavailable capacity: {low_reason}", 75
            )
        raise Failure("no authorized workspace with verified spending protection", 77)

    async def choose(
        self, request: Request, recover: str | None = None
    ) -> tuple[str, Account]:
        async with self.lock:
            today = self._today()
            if recover:
                for w in self.workspaces:
                    if request.scope is not None and w.name not in request.scope:
                        continue
                    if w.name == recover:
                        return w.name, await self.account(w)
                raise Failure(
                    f"workspace {recover} is not authorized or enrolled to recover pending call",
                    77,
                )

            if self.pinned:
                low_reason: str | None = None
                for w in self.workspaces:
                    if request.scope is not None and w.name not in request.scope:
                        continue
                    if w.name != self.pinned:
                        continue
                    if not verified(w.verified_on, today):
                        continue
                    try:
                        account = await self.account(w)
                        now = self._clock()
                        if not self.left or now - self.checked >= 60:
                            if await account.remaining() < required(request):
                                low_reason = f"insufficient credit in {w.name}"
                                continue
                            self.pinned = w.name
                            self.left = 4 if request.kind == "pdf" else 1
                            self.checked = now
                        self.left -= 1
                        return w.name, account
                    except Failure as error:
                        if error.code == 75:
                            low_reason = str(error)
                        continue
                if low_reason:
                    raise Failure(
                        f"insufficient credit or unavailable capacity: {low_reason}", 75
                    )
                raise Failure(
                    "no authorized workspace with verified spending protection", 77
                )

            candidates = [
                w
                for w in self.workspaces
                if (request.scope is None or w.name in request.scope)
                and verified(w.verified_on, today)
            ]
            if not candidates:
                raise Failure(
                    "no authorized workspace with verified spending protection", 77
                )
            if self._prober is not None:
                return await self._select_with_prober(request, candidates)
            return await self._select_with_connect(request, candidates)


def verified(checked: date, today: date) -> bool:
    return 0 <= (today - checked).days < 31

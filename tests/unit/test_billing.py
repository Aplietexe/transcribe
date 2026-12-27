import asyncio
from collections.abc import Mapping
from datetime import date, timedelta
from decimal import Decimal

import pytest

from transcribe.billing import Router, balance, required, verified
from transcribe.config import Workspace
from transcribe.model import Failure, Request

TODAY = date(2026, 12, 20)


@pytest.mark.parametrize(
    "credits,billed,expected",
    [("-4.81000000", "0E-8", "25.19"), ("0", "0", "30"), ("-30", "0", "0")],
)
def test_accounting(credits, billed, expected):
    assert balance(
        Decimal(billed),
        {
            "Credits": Decimal(credits),
            "Free Storage": Decimal("-4.32266126"),
            "Plan Cost": Decimal(0),
        },
    ) == Decimal(expected)


@pytest.mark.parametrize(
    "credits,billed,plan_cost",
    [
        ("0", "0.01", Decimal(0)),
        ("0", "-0.01", Decimal(0)),
        ("1", "0", Decimal(0)),
        ("-31", "0", Decimal(0)),
        ("NaN", "0", Decimal(0)),
        ("Infinity", "0", Decimal(0)),
        ("-1", "NaN", Decimal(0)),
        ("-1", "0", Decimal("0.01")),
        ("-1", "0", None),
    ],
)
def test_billing_anomalies(credits, billed, plan_cost):
    adjustments: dict[str, Decimal] = {"Credits": Decimal(credits)}
    if plan_cost is not None:
        adjustments["Plan Cost"] = plan_cost
    with pytest.raises(Failure) as err:
        balance(Decimal(billed), adjustments)
    assert err.value.code == 77


def test_unknown_summary():
    with pytest.raises(Failure) as err:
        balance(Decimal(0), {"credits": Decimal(-2)})
    assert err.value.code == 77


@pytest.mark.parametrize(
    "req,expected",
    [
        (Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1,)), Decimal("1.10")),
        (
            Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1, 2, 3)),
            Decimal("1.40"),
        ),
        (
            Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1, 2, 3, 4)),
            Decimal("1.55"),
        ),
        (
            Request(
                protocol=1, digest="a" * 64, kind="pdf", pages=tuple(range(1, 501))
            ),
            Decimal("1.55"),
        ),
        (
            Request(protocol=1, digest="a" * 64, kind="image", pages=(1,)),
            Decimal("1.10"),
        ),
        (
            Request(
                protocol=1, digest="a" * 64, kind="speech", pages=(1,), duration=0.0
            ),
            Decimal("1.10"),
        ),
        (
            Request(
                protocol=1, digest="a" * 64, kind="speech", pages=(1,), duration=299.9
            ),
            Decimal("1.10"),
        ),
        (
            Request(
                protocol=1, digest="a" * 64, kind="speech", pages=(1,), duration=300.0
            ),
            Decimal("1.10"),
        ),
        (
            Request(
                protocol=1, digest="a" * 64, kind="speech", pages=(1,), duration=3600.9
            ),
            Decimal("2.75"),
        ),
    ],
)
def test_required_headroom(req: Request, expected: Decimal):
    assert required(req) == expected


@pytest.mark.parametrize(
    "delta_days,expected",
    [(-2, False), (-1, False), (0, True), (1, True), (30, True), (31, False)],
)
def test_verified_date_boundaries(delta_days: int, expected: bool):
    assert verified(TODAY - timedelta(days=delta_days), TODAY) is expected


class StubAccount:
    def __init__(self, credit: Decimal, *, error: Failure | None = None):
        self.credit = credit
        self.error = error
        self.checks = 0

    async def remaining(self) -> Decimal:
        self.checks += 1
        if self.error is not None:
            raise self.error
        return self.credit

    async def submit(self, request: Request, data: bytes) -> str:
        return "fc-1"

    async def fetch(self, call_id: str) -> object:
        return {}


def _ws(name: str, *, days_old: int = 0) -> Workspace:
    return Workspace(
        profile=name,
        name=name,
        verified_on=TODAY - timedelta(days=days_old),
        grant=30,
        spend_limit=0,
    )


def test_router_failover_pinning_clock_and_recovery():
    now = [100.0]
    accounts = {
        "owner": StubAccount(Decimal("1.00")),
        "alt": StubAccount(Decimal("2.00")),
    }
    connected: list[str] = []

    async def connect(w: Workspace) -> StubAccount:
        connected.append(w.name)
        return accounts[w.name]

    req = Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1, 2, 3, 4, 5))

    async def scenario():
        router = Router(
            [_ws("owner"), _ws("alt")],
            connect,
            today=lambda: TODAY,
            clock=lambda: now[0],
        )
        # owner has $1.00 < $1.55 required -> fails over to alt and pins alt
        name, acct = await router.choose(req)
        assert name == "alt" and acct is accounts["alt"]
        assert accounts["owner"].checks == 1 and accounts["alt"].checks == 1

        # Calls 2 and 3 within 59.9s do not recheck billing
        now[0] = 159.9
        assert (await router.choose(req))[0] == "alt"
        assert (await router.choose(req))[0] == "alt"
        assert accounts["alt"].checks == 1

        # At 60.0s elapsed, forces recheck even though self.left > 0
        now[0] = 160.0
        assert (await router.choose(req))[0] == "alt"
        assert accounts["alt"].checks == 2

        # Once pinned to alt, depleting alt does NOT switch back to owner even if owner now has credit
        accounts["owner"].credit = Decimal("25.00")
        accounts["alt"].credit = Decimal("1.54")
        now[0] = 220.0
        with pytest.raises(Failure) as err:
            await router.choose(req)
        assert err.value.code == 75
        assert accounts["owner"].checks == 1

        # Exact equality succeeds
        accounts["alt"].credit = Decimal("1.55")
        assert (await router.choose(req))[0] == "alt"

    asyncio.run(scenario())


def test_router_mixed_error_precedence_and_recovery_on_second_workspace():
    accounts = {
        "first": StubAccount(Decimal(10), error=Failure("unreachable", 75)),
        "second": StubAccount(Decimal(10)),
    }

    async def connect(w: Workspace) -> StubAccount:
        return accounts[w.name]

    req = Request(protocol=1, digest="a" * 64, kind="speech", pages=(1,), duration=60.0)

    async def scenario():
        # Workspace 1 expired (77), Workspace 2 transient failure (75) -> 75 wins
        accounts["second"].error = Failure("billing down", 75)
        r1 = Router(
            [_ws("first", days_old=31), _ws("second")],
            connect,
            today=lambda: TODAY,
        )
        with pytest.raises(Failure) as err:
            await r1.choose(req)
        assert err.value.code == 75

        # Recovery goes to second workspace even when verification expired, without checking balance
        accounts["second"].error = None
        accounts["second"].checks = 0
        r2 = Router(
            [_ws("first"), _ws("second", days_old=45)],
            connect,
            today=lambda: TODAY,
        )
        name, acct = await r2.choose(req, recover="second")
        assert name == "second" and acct is accounts["second"]
        assert accounts["second"].checks == 0

        # Recovery refused cleanly if scope excludes or workspace removed
        narrow = req.model_copy(update={"scope": ("first",)})
        with pytest.raises(Failure, match="second") as err:
            await r2.choose(narrow, recover="second")
        assert err.value.code == 77
        with pytest.raises(Failure, match="ghost") as err:
            await r2.choose(req, recover="ghost")
        assert err.value.code == 77

    asyncio.run(scenario())


class ClosableAccount(StubAccount):
    def __init__(
        self,
        credit: Decimal,
        *,
        error: Failure | None = None,
        delay: float = 0.0,
        gate: asyncio.Event | None = None,
    ):
        super().__init__(credit, error=error)
        self.delay = delay
        self.gate = gate
        self.closed = 0

    async def remaining(self) -> Decimal:
        if self.gate is not None:
            await self.gate.wait()
        if self.delay:
            await asyncio.sleep(self.delay)
        return await super().remaining()

    async def close(self) -> None:
        self.closed += 1


def test_router_concurrent_wave_priority_and_closes_rejected_and_losing_accounts():
    req = Request(protocol=1, digest="a" * 64, kind="image", pages=(1,))

    async def scenario():
        never = asyncio.Event()
        accounts = {
            "w0": ClosableAccount(Decimal("0.10")),  # Wave 0 exhausted
            "w1": ClosableAccount(
                Decimal("10.00"), error=Failure("auth failed", 77), delay=0.02
            ),
            "w2": ClosableAccount(Decimal("10.00"), delay=0.04),  # slower winner
            "w3": ClosableAccount(Decimal("10.00"), delay=0.0),  # faster loser
            "w4": ClosableAccount(Decimal("10.00"), gate=never),  # cancelled loser
        }

        async def connect(w: Workspace) -> ClosableAccount:
            return accounts[w.name]

        router = Router(
            [_ws(name) for name in accounts],
            connect,
            today=lambda: TODAY,
        )
        name, acct = await router.choose(req)
        assert name == "w2" and acct is accounts["w2"]
        assert set(router.accounts) == {"w2"}
        assert accounts["w0"].closed == 1
        assert accounts["w1"].closed == 1
        assert accounts["w2"].closed == 0
        assert accounts["w3"].closed == 1
        assert accounts["w4"].closed == 1

    asyncio.run(scenario())


def test_router_concurrent_75_vs_77_precedence_and_prober_lifecycle():
    req = Request(protocol=1, digest="a" * 64, kind="image", pages=(1,))

    class FakeProber:
        def __init__(self, outcomes: Mapping[str, Decimal | Failure]):
            self.outcomes = outcomes
            self.opened: list[str] = []
            self.closed_probes = 0
            self.created: dict[str, ClosableAccount] = {}

        async def probe(self, workspace: Workspace) -> Decimal:
            res = self.outcomes[workspace.name]
            if isinstance(res, Failure):
                raise res
            return res

        async def open_verified(self, workspace: Workspace) -> ClosableAccount:
            self.opened.append(workspace.name)
            acct = ClosableAccount(Decimal("20.00"))
            self.created[workspace.name] = acct
            return acct

        async def close_probe(self) -> None:
            self.closed_probes += 1

    async def scenario():
        # 75 wins over 77 regardless of ordering in concurrent waves
        for outcomes in (
            {
                "w0": Failure("auth", 77),
                "w1": Failure("down", 75),
                "w2": Failure("auth", 77),
            },
            {
                "w0": Failure("down", 75),
                "w1": Failure("auth", 77),
                "w2": Failure("auth", 77),
            },
        ):
            prober = FakeProber(outcomes)

            async def _unused_connect(w: Workspace) -> ClosableAccount:
                raise AssertionError("connect should not run during probe")

            r = Router(
                [_ws("w0"), _ws("w1"), _ws("w2")],
                _unused_connect,
                prober=prober,
                today=lambda: TODAY,
            )
            with pytest.raises(Failure) as err:
                await r.choose(req)
            assert err.value.code == 75
            assert prober.opened == []
            assert prober.closed_probes == 1

        # All 77 -> exit 77 and probe channel still closed
        prober77 = FakeProber(
            {
                "w0": Failure("auth", 77),
                "w1": Failure("policy", 77),
                "w2": Failure("mismatch", 77),
            }
        )
        r77 = Router(
            [_ws("w0"), _ws("w1"), _ws("w2")],
            prober77.open_verified,
            prober=prober77,
            today=lambda: TODAY,
        )
        with pytest.raises(Failure) as err:
            await r77.choose(req)
        assert err.value.code == 77
        assert prober77.closed_probes == 1

        # Winner opens ONLY 1 verified client and closes probe channel;
        # an existing recover account is never closed if rejected for low credit.
        existing_recover = ClosableAccount(Decimal("0.10"))

        async def connect_recover(w: Workspace) -> ClosableAccount:
            return existing_recover

        prober_ok = FakeProber(
            {
                "w0": Decimal("0.10"),
                "w1": Failure("auth", 77),
                "w2": Decimal("15.00"),
                "w3": Decimal("25.00"),
            }
        )
        r_ok = Router(
            [_ws("w0"), _ws("w1"), _ws("w2"), _ws("w3")],
            connect_recover,
            prober=prober_ok,
            today=lambda: TODAY,
        )
        rec_name, rec_acct = await r_ok.choose(req, recover="w0")
        assert rec_name == "w0" and rec_acct is existing_recover
        chosen, acct = await r_ok.choose(req)
        assert chosen == "w2"
        assert prober_ok.opened == ["w2"]
        assert acct is prober_ok.created["w2"]
        assert prober_ok.closed_probes == 1
        assert existing_recover.closed == 0

    asyncio.run(scenario())

import asyncio
from datetime import date, timedelta
from decimal import Decimal

import pytest

from transcribe.billing import NotSubmitted, Router, balance, required, verified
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


def test_missing_credits():
    with pytest.raises(Failure) as err:
        balance(Decimal(0), {"credits": Decimal(-2), "Plan Cost": Decimal(0)})
    assert err.value.code == 77


@pytest.mark.parametrize(
    "kind,pages,duration,expected",
    [
        ("pdf", 1, 0, "1.10"),
        ("pdf", 3, 0, "1.40"),
        ("pdf", 4, 0, "1.55"),
        ("pdf", 500, 0, "1.55"),
        ("image", 1, 0, "1.10"),
        ("speech", 1, 0, "1.10"),
        ("speech", 1, 299.9, "1.10"),
        ("speech", 1, 300, "1.10"),
        ("speech", 1, 3600.9, "2.75"),
    ],
)
def test_required_headroom(kind, pages, duration, expected):
    request = Request(
        protocol=1,
        digest="a" * 64,
        kind=kind,
        pages=tuple(range(1, pages + 1)),
        duration=duration,
        audio_format="flac" if kind == "speech" else None,
    )
    assert required(request) == Decimal(expected)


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


def test_router_failover_pinning_and_clock():
    now = [100.0]
    accounts = {
        "owner": StubAccount(Decimal("1.00")),
        "alt": StubAccount(Decimal("2.00")),
    }

    async def connect(w: Workspace) -> StubAccount:
        return accounts[w.name]

    req = Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1, 2, 3, 4, 5))

    async def scenario():
        router = Router(
            [_ws("owner"), _ws("alt")],
            connect,
            today=lambda: TODAY,
            clock=lambda: now[0],
        )
        name, acct = await router.choose(req)
        assert name == "alt" and acct is accounts["alt"]
        await router.submit(req, b"first")
        assert accounts["owner"].checks == 1 and accounts["alt"].checks == 1

        now[0] = 159.9
        for page in (b"second", b"third"):
            assert (await router.choose(req))[0] == "alt"
            await router.submit(req, page)
        assert accounts["alt"].checks == 1

        now[0] = 160.0
        assert (await router.choose(req))[0] == "alt"
        assert accounts["alt"].checks == 2

        accounts["owner"].credit = Decimal("25.00")
        accounts["alt"].credit = Decimal("1.54")
        now[0] = 220.0
        with pytest.raises(Failure) as err:
            await router.choose(req)
        assert err.value.code == 75
        assert accounts["owner"].checks == 1

        accounts["alt"].credit = Decimal("1.55")
        assert (await router.choose(req))[0] == "alt"
        narrow = req.model_copy(update={"scope": ("owner",)})
        with pytest.raises(NotSubmitted) as err:
            await router.submit(narrow, b"out-of-scope")
        assert err.value.code == 77

        accounts["alt"].credit = Decimal("1.54")
        now[0] += 60
        with pytest.raises(NotSubmitted) as err:
            await router.submit(req, b"late")
        assert err.value.code == 75
        assert accounts["owner"].checks == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "change,code", [("midnight", 77), ("timeout", 75), ("stopped", 1)]
)
def test_refusal_during_billing_refresh(change, code):
    today = TODAY
    now = 0.0

    class SlowAccount(StubAccount):
        async def remaining(self):
            nonlocal now, today
            if not self.checks:
                return await super().remaining()
            if change == "midnight":
                today += timedelta(days=1)
            elif change == "timeout":
                now += 60
            else:
                router.stop(2, Failure("rejected request", 1))
            return await super().remaining()

    async def connect(w):
        return SlowAccount(Decimal(30))

    router = Router(
        [_ws("owner", days_old=30)], connect, today=lambda: today, clock=lambda: now
    )
    req = Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1, 2))

    async def scenario():
        nonlocal now
        await router.choose(req)
        now += 60
        with pytest.raises(Failure) as err:
            await router.choose(req)
        assert err.value.code == code

    asyncio.run(scenario())


def test_router_mixed_error_precedence_and_recovery_on_second_workspace():
    accounts = {
        "first": StubAccount(Decimal(10)),
        "second": StubAccount(Decimal(10)),
    }

    async def connect(w: Workspace) -> StubAccount:
        return accounts[w.name]

    req = Request(
        protocol=1,
        digest="a" * 64,
        kind="speech",
        audio_format="flac",
        pages=(1,),
        duration=60.0,
    )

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
        assert accounts["first"].checks == 0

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
        with pytest.raises(NotSubmitted) as err:
            await r2.submit(req, b"unauthorized")
        assert err.value.code == 77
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

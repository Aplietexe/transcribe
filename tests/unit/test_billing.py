import asyncio
from decimal import Decimal

import pytest

from transcribe.billing import NotSubmitted, Router, balance
from transcribe.config import Workspace
from transcribe.model import Failure, Request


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


def _ws(name: str) -> Workspace:
    return Workspace(
        profile=name,
        name=name,
        grant=30,
        spend_limit=0,
    )


def test_credit_is_checked_once_and_work_stays_in_that_workspace():
    accounts = {
        "owner": StubAccount(Decimal(0)),
        "alt": StubAccount(Decimal("0.01")),
    }

    async def connect(w: Workspace) -> StubAccount:
        return accounts[w.name]

    req = Request(protocol=1, digest="a" * 64, kind="pdf", pages=(1, 2))

    async def scenario():
        router = Router([_ws("owner"), _ws("alt")], connect)
        assert await router.choose(req) == ("alt", accounts["alt"])
        accounts["owner"].credit = Decimal(25)
        accounts["alt"].credit = Decimal(0)
        accounts["alt"].error = Failure("billing down", 75)
        assert await router.choose(req) == ("alt", accounts["alt"])
        await router.submit(req, b"second page")
        assert accounts["owner"].checks == accounts["alt"].checks == 1
        with pytest.raises(NotSubmitted) as err:
            await router.submit(
                req.model_copy(update={"scope": ("owner",)}), b"out of scope"
            )
        assert err.value.code == 77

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
    )

    async def scenario():
        # Workspace 1 shows a charge (77), Workspace 2 is unreachable (75) -> 75 wins
        accounts["first"].error = Failure("charged", 77)
        accounts["second"].error = Failure("billing down", 75)
        r1 = Router(
            [_ws("first"), _ws("second")],
            connect,
        )
        with pytest.raises(Failure) as err:
            await r1.choose(req)
        assert err.value.code == 75

        # Recovery goes to second workspace without checking the balance
        accounts["second"].error = None
        accounts["second"].checks = 0
        r2 = Router(
            [_ws("first"), _ws("second")],
            connect,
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

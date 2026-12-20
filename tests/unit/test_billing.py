from decimal import Decimal

import pytest

from transcribe.billing import balance
from transcribe.model import Failure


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
    "credits,billed",
    [("0", "0.01"), ("1", "0"), ("-31", "0"), ("NaN", "0"), ("-1", "NaN")],
)
def test_billing_anomalies(credits, billed):
    with pytest.raises(Failure) as err:
        balance(Decimal(billed), {"Credits": Decimal(credits), "Plan Cost": Decimal(0)})
    assert err.value.code == 77


def test_unknown_summary():
    with pytest.raises(Failure):
        balance(Decimal(0), {"credits": Decimal(-2)})

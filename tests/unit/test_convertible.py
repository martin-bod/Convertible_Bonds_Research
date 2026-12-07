import numpy as np
import pytest

from cbresearch.core import ValidationError
from cbresearch.instruments import (
    CallSchedule,
    ConversionWindow,
    ConvertibleBond,
    CouponSchedule,
    ExercisePeriod,
)
from tests.fixtures import contracts as fx


def test_defaults() -> None:
    b = ConvertibleBond(5.0, 2.0)
    assert b.face == 100.0
    assert b.redemption_amount == 100.0
    assert b.conversion_price == 50.0
    assert b.conversion_window == ConversionWindow(0.0, 5.0)
    assert b.final_coupon == 0.0
    assert b.terminal_cash == 100.0
    assert not b.is_european


def test_terms_of_coupon_bond() -> None:
    b = fx.CALLABLE_PUTABLE
    assert b.final_coupon == pytest.approx(2.0)
    assert b.terminal_cash == pytest.approx(102.0)
    assert b.call_period(1.0) is None
    assert b.call_period(2.0) is not None
    assert b.put_period(3.0) is not None
    assert b.put_period(3.1) is None
    assert b.can_convert(0.0)
    assert b.parity(120.0) == pytest.approx(120.0)
    np.testing.assert_allclose(b.parity(np.array([1.0, 2.0])), [1.0, 2.0])


def test_cash_flows_include_redemption_at_maturity() -> None:
    times, amounts = fx.AMERICAN_NO_CALL.cash_flows()
    assert len(times) == 10
    assert amounts[-1] == pytest.approx(102.0)
    assert sum(amounts) == pytest.approx(120.0)
    times0, amounts0 = fx.ZERO_COUPON_EUROPEAN.cash_flows()
    assert times0 == (5.0,)
    assert amounts0 == (100.0,)


def test_european_flags() -> None:
    assert fx.ZERO_COUPON_EUROPEAN.is_european
    assert fx.CALLABLE.with_european_conversion().is_european
    assert not fx.CALLABLE.is_european


def test_rolled_bond() -> None:
    b = fx.CALLABLE_PUTABLE.rolled(1.0)
    assert b.maturity == pytest.approx(4.0)
    assert len(b.coupons.periods) == 8
    assert b.calls.periods[0].start == pytest.approx(1.0)
    assert b.puts.periods[0].start == pytest.approx(2.0)
    with pytest.raises(ValidationError):
        fx.CALLABLE.rolled(5.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"maturity": 0.0, "conversion_ratio": 1.0},
        {"maturity": 5.0, "conversion_ratio": 0.0},
        {"maturity": 5.0, "conversion_ratio": 1.0, "redemption": -1.0},
        {"maturity": 5.0, "conversion_ratio": 1.0, "coupons": CouponSchedule.regular(6.0, 0.04, 2)},
        {
            "maturity": 5.0,
            "conversion_ratio": 1.0,
            "calls": CallSchedule((ExercisePeriod(4.0, 6.0, 100.0),)),
        },
        {"maturity": 5.0, "conversion_ratio": 1.0, "conversion": ConversionWindow(0.0, 6.0)},
    ],
)
def test_invalid_bond_raises(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ConvertibleBond(**kwargs)  # type: ignore[arg-type]

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cbresearch.instruments import ConvertibleBond, CouponSchedule, ExercisePeriod, PutSchedule
from cbresearch.market import MarketData
from cbresearch.pricing.bond import (
    bond_floor,
    macaulay_duration,
    put_adjusted_bond_floor,
    yield_to_maturity,
)
from tests.fixtures import contracts as fx

Y = fx.MARKET.risky_rate


def test_zero_coupon_floor() -> None:
    assert bond_floor(fx.ZERO_COUPON_EUROPEAN, fx.MARKET) == pytest.approx(
        100.0 * math.exp(-Y * 5.0), rel=1e-14
    )


def test_coupon_floor_matches_geometric_series() -> None:
    x = math.exp(-0.5 * Y)
    expected = 2.0 * x * (1.0 - x**10) / (1.0 - x) + 100.0 * x**10
    assert bond_floor(fx.AMERICAN_NO_CALL, fx.MARKET) == pytest.approx(expected, rel=1e-14)


def test_floor_ignores_spot_and_vol() -> None:
    m2 = fx.MARKET.bumped(spot=50.0, volatility=0.2)
    assert bond_floor(fx.CALLABLE, m2) == bond_floor(fx.CALLABLE, fx.MARKET)


@given(st.floats(-0.05, 0.5))
def test_yield_round_trip(y: float) -> None:
    m = MarketData(100.0, 0.2, y, 0.0, 0.0)
    price = bond_floor(fx.AMERICAN_NO_CALL, m)
    assert yield_to_maturity(fx.AMERICAN_NO_CALL, price) == pytest.approx(y, abs=1e-10)


def test_duration() -> None:
    assert macaulay_duration(fx.ZERO_COUPON_EUROPEAN, 0.05) == pytest.approx(5.0)
    b = fx.AMERICAN_NO_CALL
    h = 1e-6
    up = bond_floor(b, MarketData(100.0, 0.2, Y + h))
    dn = bond_floor(b, MarketData(100.0, 0.2, Y - h))
    mid = bond_floor(b, MarketData(100.0, 0.2, Y))
    fd = -(up - dn) / (2 * h) / mid
    assert macaulay_duration(b, Y) == pytest.approx(fd, rel=1e-8)


def _bond_with_put(price: float) -> ConvertibleBond:
    return ConvertibleBond(
        5.0,
        1.0,
        coupons=CouponSchedule.regular(5.0, 0.04, 2),
        puts=PutSchedule((ExercisePeriod(3.0, 3.0, price),)),
    )


def test_put_adjusted_floor_low_put_is_plain_floor() -> None:
    b = _bond_with_put(50.0)
    assert put_adjusted_bond_floor(b, fx.MARKET) == pytest.approx(bond_floor(b, fx.MARKET))


def test_put_adjusted_floor_high_put_is_exercised() -> None:
    b = _bond_with_put(150.0)
    x = math.exp(-0.5 * Y)
    expected = sum(2.0 * x**k for k in range(1, 6)) + 152.0 * math.exp(-3.0 * Y)
    assert put_adjusted_bond_floor(b, fx.MARKET) == pytest.approx(expected, rel=1e-14)


def test_put_adjusted_floor_without_puts() -> None:
    assert put_adjusted_bond_floor(fx.CALLABLE, fx.MARKET) == bond_floor(fx.CALLABLE, fx.MARKET)


@given(st.floats(10.0, 200.0), st.floats(0.0, 0.2))
def test_put_adjusted_floor_dominates_floor(put: float, spread: float) -> None:
    m = fx.MARKET.bumped(credit_spread=spread)
    b = _bond_with_put(put)
    assert put_adjusted_bond_floor(b, m) >= bond_floor(b, m) - 1e-12

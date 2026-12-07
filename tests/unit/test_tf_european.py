import dataclasses
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.special import ndtr

from cbresearch.core import ValidationError
from cbresearch.market import MarketData
from cbresearch.pricing.black_scholes import BlackScholesApproximation, d1_d2
from cbresearch.pricing.bond import bond_floor
from cbresearch.pricing.tsiveriotis_fernandes import TFEuropeanClosedForm
from tests.fixtures import contracts as fx

TF = TFEuropeanClosedForm()
BS = BlackScholesApproximation()
EUROPEAN_BONDS = [
    fx.ZERO_COUPON_EUROPEAN,
    fx.COUPON_EUROPEAN,
    dataclasses.replace(fx.COUPON_EUROPEAN, accrued_on_conversion=True),
    dataclasses.replace(fx.COUPON_EUROPEAN, conversion_ratio=2.5, redemption=105.0),
]


@pytest.mark.parametrize("bond", EUROPEAN_BONDS)
def test_without_credit_spread_tf_equals_bs_approximation(bond: object) -> None:
    m = fx.MARKET.bumped(credit_spread=-fx.MARKET.credit_spread)
    assert TF.price(bond, m).price == pytest.approx(BS.price(bond, m).price, rel=1e-13)  # type: ignore[arg-type]


@pytest.mark.parametrize("bond", EUROPEAN_BONDS)
def test_exact_gap_with_bs_approximation(bond: object) -> None:
    from cbresearch.instruments import ConvertibleBond

    assert isinstance(bond, ConvertibleBond)
    m = fx.MARKET
    K = bond.maturity_conversion_strike
    T = bond.maturity
    _, d2 = d1_d2(m.spot, K, T, m.rate, m.dividend_yield, m.volatility)
    discount_gap = math.exp(-m.rate * T) - math.exp(-m.risky_rate * T)
    gap = bond.conversion_ratio * K * ndtr(d2) * discount_gap
    assert TF.price(bond, m).price - BS.price(bond, m).price == pytest.approx(gap, rel=1e-10)
    assert gap > 0


def test_decomposition_limits() -> None:
    b = fx.COUPON_EUROPEAN
    low = TF.price(b, fx.MARKET.bumped(spot=-99.99))
    assert low.equity_component == pytest.approx(0.0, abs=1e-12)
    assert low.cash_component == pytest.approx(bond_floor(b, fx.MARKET), rel=1e-12)
    high = TF.price(b, fx.MARKET.bumped(spot=1e5))
    S = 1e5 + 100.0
    T = b.maturity
    assert high.equity_component == pytest.approx(S * math.exp(-fx.MARKET.dividend_yield * T))
    coupons_before_T = sum(2.0 * math.exp(-fx.MARKET.risky_rate * 0.5 * k) for k in range(1, 10))
    assert high.cash_component == pytest.approx(coupons_before_T, rel=1e-10)


def test_rejects_non_european() -> None:
    with pytest.raises(ValidationError):
        TF.price(fx.AMERICAN_NO_CALL, fx.MARKET)
    with pytest.raises(ValidationError):
        TF.price(fx.CALLABLE, fx.MARKET)


@given(
    st.floats(1.0, 400.0),
    st.floats(0.05, 0.8),
    st.floats(0.0, 0.08),
    st.floats(0.0, 0.05),
    st.floats(0.0, 0.10),
)
def test_no_arbitrage_bounds(S: float, vol: float, r: float, q: float, rc: float) -> None:
    m = MarketData(S, vol, r, q, rc)
    b = fx.COUPON_EUROPEAN
    res = TF.price(b, m)
    floor = bond_floor(b, m)
    assert res.cash_component is not None
    assert res.equity_component is not None
    assert -1e-12 <= res.cash_component <= floor + 1e-9
    assert res.equity_component >= 0.0
    assert res.price >= floor - 1e-9
    assert res.price >= BS.price(b, m).price - 1e-9


@given(st.floats(1.0, 300.0), st.floats(0.0, 0.1))
def test_monotonicity(S: float, rc: float) -> None:
    b = fx.COUPON_EUROPEAN
    m = MarketData(S, 0.25, 0.03, 0.01, rc)
    p = TF.price(b, m).price
    assert TF.price(b, m.bumped(spot=1.0)).price >= p
    assert TF.price(b, m.bumped(credit_spread=0.01)).price <= p

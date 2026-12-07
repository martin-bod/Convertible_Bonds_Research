import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cbresearch.core import ValidationError
from cbresearch.pricing.black_scholes import call_greeks, call_price, put_price
from cbresearch.pricing.black_scholes.convertible_bs import BlackScholesApproximation
from cbresearch.pricing.bond import bond_floor
from tests.fixtures import contracts as fx


def test_textbook_values() -> None:
    # Hull, Options Futures and Other Derivatives: S=42, K=40, r=10%, σ=20%, T=0.5
    assert call_price(42.0, 40.0, 0.5, 0.10, 0.0, 0.20) == pytest.approx(4.7594, abs=5e-4)
    assert put_price(42.0, 40.0, 0.5, 0.10, 0.0, 0.20) == pytest.approx(0.8086, abs=5e-4)


@given(
    st.floats(1.0, 500.0),
    st.floats(1.0, 500.0),
    st.floats(0.01, 30.0),
    st.floats(-0.02, 0.2),
    st.floats(0.0, 0.1),
    st.floats(0.01, 1.5),
)
def test_put_call_parity(S: float, K: float, T: float, r: float, q: float, v: float) -> None:
    lhs = call_price(S, K, T, r, q, v) - put_price(S, K, T, r, q, v)
    rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert lhs == pytest.approx(rhs, abs=1e-9 * max(S, K))


def test_call_greeks_match_finite_differences() -> None:
    S, K, T, r, q, v = 100.0, 95.0, 2.0, 0.03, 0.01, 0.3
    g = call_greeks(S, K, T, r, q, v)
    h = 1e-4

    def c(**kw: float) -> float:
        args = {"S": S, "K": K, "T": T, "r": r, "q": q, "v": v} | kw
        return call_price(args["S"], args["K"], args["T"], args["r"], args["q"], args["v"])

    assert g.delta == pytest.approx((c(S=S + h) - c(S=S - h)) / (2 * h), rel=1e-7)
    assert g.gamma == pytest.approx((c(S=S + h) - 2 * c() + c(S=S - h)) / h**2, rel=1e-4)
    assert g.vega == pytest.approx((c(v=v + h) - c(v=v - h)) / (2 * h), rel=1e-7)
    assert g.rho == pytest.approx((c(r=r + h) - c(r=r - h)) / (2 * h), rel=1e-7)
    assert g.theta == pytest.approx(-(c(T=T + h) - c(T=T - h)) / (2 * h), rel=1e-7)


@pytest.mark.parametrize("bad", [(0.0, 1.0, 1.0, 0.0, 0.0, 0.2), (1.0, 1.0, 0.0, 0.0, 0.0, 0.2)])
def test_invalid_inputs(bad: tuple[float, ...]) -> None:
    with pytest.raises(ValidationError):
        call_price(*bad)


# ------------------------------------------------------------------ convertible approximation


def test_bs_approximation_decomposition() -> None:
    model = BlackScholesApproximation()
    r = model.price(fx.COUPON_EUROPEAN, fx.MARKET)
    assert r.bond_floor == pytest.approx(bond_floor(fx.COUPON_EUROPEAN, fx.MARKET))
    assert r.price == pytest.approx(r.bond_floor + r.option_value)  # type: ignore[operator]
    assert r.cash_component is None
    assert r.equity_component is None
    assert r.diagnostics["strike"] == pytest.approx(102.0)  # R + final coupon, κ = 1
    assert r.parity == pytest.approx(100.0)


def test_bs_approximation_refuses_calls_unless_relaxed() -> None:
    with pytest.raises(ValidationError):
        BlackScholesApproximation().price(fx.CALLABLE, fx.MARKET)
    r = BlackScholesApproximation(strict=False).price(fx.CALLABLE, fx.MARKET)
    assert r.price > r.bond_floor


def test_bs_approximation_limits() -> None:
    model = BlackScholesApproximation()
    low = model.price(fx.COUPON_EUROPEAN, fx.MARKET.bumped(spot=-99.0))
    assert low.price == pytest.approx(low.bond_floor, abs=1e-8)


def test_bs_approximation_greeks_match_finite_differences() -> None:
    model = BlackScholesApproximation()
    b, m = fx.COUPON_EUROPEAN, fx.MARKET
    g = model.greeks(b, m)

    def p(**bumps: float) -> float:
        return model.price(b, m.bumped(**bumps)).price

    h = 1e-3
    assert g.delta == pytest.approx((p(spot=h) - p(spot=-h)) / (2 * h), rel=1e-6)
    assert g.gamma == pytest.approx((p(spot=h) - 2 * p() + p(spot=-h)) / h**2, rel=1e-3)
    e = 1e-6
    assert g.vega == pytest.approx((p(volatility=e) - p(volatility=-e)) / (2 * e) * 0.01, rel=1e-6)
    assert g.rho == pytest.approx((p(rate=e) - p(rate=-e)) / (2 * e) * 1e-4, rel=1e-6)
    assert g.credit_rho == pytest.approx(
        (p(credit_spread=e) - p(credit_spread=-e)) / (2 * e) * 1e-4, rel=1e-6
    )
    dt = 1e-5  # does not cross a coupon date
    theta_fd = (model.price(b.rolled(dt), m).price - p()) / dt / 365.0
    assert g.theta == pytest.approx(theta_fd, rel=1e-4)

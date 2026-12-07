"""Lattice models against analytic anchors, cross-model consistency and no-arbitrage bounds."""

import dataclasses

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cbresearch.instruments import ConvertibleBond
from cbresearch.market import MarketData
from cbresearch.pricing.black_scholes import BlackScholesApproximation
from cbresearch.pricing.bond import bond_floor
from cbresearch.pricing.trees import CRRPricer, Discounting, TrinomialPricer
from cbresearch.pricing.tsiveriotis_fernandes import (
    TFBinomialPricer,
    TFEuropeanClosedForm,
    TFTrinomialPricer,
)
from tests.fixtures import contracts as fx

BS = BlackScholesApproximation(strict=False)


# ----------------------------------------------------------------- analytic anchors


def test_no_credit_no_dividend_zero_coupon_matches_black_scholes() -> None:
    """With r_c = 0, q = 0 and no coupon, early conversion is never optimal: V = B + κ·Call."""
    b, m = fx.ZERO_COUPON_AMERICAN, fx.MARKET_NO_CREDIT
    ref = BS.price(b, m).price
    assert CRRPricer(800).price(b, m).price == pytest.approx(ref, abs=2e-3)
    assert TrinomialPricer(800).price(b, m).price == pytest.approx(ref, abs=1e-4)


def test_crr_first_order_convergence() -> None:
    b, m = fx.ZERO_COUPON_AMERICAN, fx.MARKET_NO_CREDIT
    ref = BS.price(b, m).price
    errs = [CRRPricer(n).price(b, m).price - ref for n in (200, 400, 800)]
    order = np.log2(abs(errs[0]) / abs(errs[1])), np.log2(abs(errs[1]) / abs(errs[2]))
    assert all(0.9 < p < 1.1 for p in order)


@pytest.mark.parametrize("pricer", [CRRPricer(1000), TrinomialPricer(1000)])
def test_european_coupon_bond_without_credit_matches_bs_approximation(pricer: object) -> None:
    b, m = fx.COUPON_EUROPEAN, fx.MARKET.bumped(credit_spread=-fx.MARKET.credit_spread)
    assert pricer.price(b, m).price == pytest.approx(BS.price(b, m).price, abs=2e-3)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("pricer", "tol"), [(TFBinomialPricer(1600), 2e-3), (TFTrinomialPricer(800), 1e-3)]
)
def test_tf_trees_match_tf_closed_form(pricer: object, tol: float) -> None:
    for b in (fx.ZERO_COUPON_EUROPEAN, fx.COUPON_EUROPEAN):
        ref = TFEuropeanClosedForm().price(b, fx.MARKET)
        res = pricer.price(b, fx.MARKET)  # type: ignore[attr-defined]
        assert res.price == pytest.approx(ref.price, abs=tol)
        assert res.cash_component == pytest.approx(ref.cash_component, abs=5 * tol)


def test_smoothing_can_be_disabled() -> None:
    res = TFBinomialPricer(200, smoothing=False).price(fx.COUPON_EUROPEAN, fx.MARKET)
    assert res.diagnostics["smoothing"] is False
    ref = TFEuropeanClosedForm().price(fx.COUPON_EUROPEAN, fx.MARKET).price
    assert res.price == pytest.approx(ref, abs=0.5)  # erratic O(N^-1/2) without smoothing


# ----------------------------------------------------------------- cross-scheme consistency


@pytest.mark.parametrize("bond", list(fx.ALL_CONTRACTS.values()), ids=list(fx.ALL_CONTRACTS))
def test_all_schemes_coincide_without_credit_spread(bond: ConvertibleBond) -> None:
    m = fx.MARKET.bumped(credit_spread=-fx.MARKET.credit_spread)
    prices = [CRRPricer(300, d).price(bond, m).price for d in Discounting]
    assert max(prices) - min(prices) < 1e-10


@pytest.mark.parametrize("bond", list(fx.ALL_CONTRACTS.values()), ids=list(fx.ALL_CONTRACTS))
def test_discounting_ordering(bond: ConvertibleBond) -> None:
    p = {d: CRRPricer(300, d).price(bond, fx.MARKET).price for d in Discounting}
    assert p[Discounting.RISKY] <= p[Discounting.BLENDED] <= p[Discounting.RISK_FREE]
    assert p[Discounting.RISKY] <= p[Discounting.TF] <= p[Discounting.RISK_FREE]


def test_blended_reports_conversion_probability() -> None:
    res = CRRPricer(300, Discounting.BLENDED).price(fx.AMERICAN_NO_CALL, fx.MARKET)
    assert 0.0 < res.diagnostics["conversion_probability"] < 1.0


def test_tf_binomial_and_trinomial_agree_without_call() -> None:
    b = fx.AMERICAN_NO_CALL
    x = TFBinomialPricer(2000).price(b, fx.MARKET).price
    y = TFTrinomialPricer(2000).price(b, fx.MARKET).price
    assert x == pytest.approx(y, abs=3e-3)


def test_odd_even_averaging() -> None:
    """Averaging N and N+1 removes the odd/even oscillation of the unsmoothed tree."""
    b, m = fx.ZERO_COUPON_AMERICAN, fx.MARKET_NO_CREDIT
    ref = BS.price(b, m).price
    raw = CRRPricer(400, smoothing=False).price(b, m).price
    avg = CRRPricer(400, smoothing=False, average_odd_even=True).price(b, m)
    assert avg.diagnostics["average_odd_even"] is True
    assert abs(avg.price - ref) < abs(raw - ref) / 3


# ----------------------------------------------------------------- TF decomposition and bounds


@settings(max_examples=25, deadline=None)
@given(st.floats(20.0, 250.0), st.floats(0.1, 0.5), st.floats(0.0, 0.08))
def test_tf_bounds_straight_convertible(spot: float, vol: float, spread: float) -> None:
    m = MarketData(spot, vol, 0.03, 0.01, spread)
    b = fx.AMERICAN_NO_CALL
    res = TFBinomialPricer(200).price(b, m)
    floor = bond_floor(b, m)
    assert res.cash_component is not None
    assert res.equity_component is not None
    assert -1e-9 <= res.cash_component <= floor + 1e-9
    assert res.equity_component >= -1e-9
    assert res.price >= max(floor, spot) - 1e-9
    assert res.price == pytest.approx(res.cash_component + res.equity_component)


@pytest.mark.parametrize("spot", [60.0, 100.0, 140.0])
def test_contract_feature_ordering(spot: float) -> None:
    m = fx.MARKET.bumped(spot=spot - fx.MARKET.spot)
    tf = TFTrinomialPricer(500)
    straight = tf.price(fx.AMERICAN_NO_CALL, m).price
    callable_ = tf.price(fx.CALLABLE, m).price
    putable = tf.price(fx.CALLABLE_PUTABLE, m).price
    european = tf.price(fx.COUPON_EUROPEAN, m).price
    assert callable_ <= straight + 1e-9
    assert putable >= callable_ - 1e-9
    assert straight >= european - 1e-9


def test_decomposition_limits() -> None:
    b = fx.AMERICAN_NO_CALL
    low = TFTrinomialPricer(400).price(b, fx.MARKET.bumped(spot=-95.0))
    assert low.cash_component == pytest.approx(bond_floor(b, fx.MARKET), rel=1e-4)
    high = TFTrinomialPricer(400).price(b, fx.MARKET.bumped(spot=900.0))
    assert high.price == pytest.approx(1000.0)  # immediate conversion
    assert high.cash_component == pytest.approx(0.0)


def test_deep_in_the_money_callable_is_at_least_parity() -> None:
    m = fx.MARKET.bumped(spot=100.0)  # S = 200
    res = TFTrinomialPricer(500).price(fx.CALLABLE, m)
    assert 200.0 <= res.price < 201.0


def test_accrued_on_conversion_increases_value() -> None:
    b = fx.AMERICAN_NO_CALL
    b2 = dataclasses.replace(b, accrued_on_conversion=True)
    tf = TFTrinomialPricer(400)
    assert tf.price(b2, fx.MARKET).price >= tf.price(b, fx.MARKET).price

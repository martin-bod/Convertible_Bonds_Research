"""Rate and credit term structures in the pricers, the hedging simulator and the GUI."""

import math

import numpy as np
import pytest

from cbresearch import examples as ex
from cbresearch.hedging import risk_neutral_drifts, simulate_paths
from cbresearch.instruments import ConvertibleBond
from cbresearch.market import MarketData, ZeroCurve
from cbresearch.market.dividends import DividendSchedule
from cbresearch.pricing.black_scholes import BlackScholesApproximation
from cbresearch.pricing.bond.bond_floor import bond_floor, put_adjusted_bond_floor
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer
from cbresearch.pricing.monte_carlo import MonteCarloPricer
from cbresearch.pricing.trees import CRRPricer, TrinomialPricer
from cbresearch.pricing.trees.lattice import Discounting
from cbresearch.pricing.tsiveriotis_fernandes import TFEuropeanClosedForm, TFPDEPricer

RATES = ZeroCurve.from_pairs([(0.25, 0.02), (2.0, 0.035), (5.0, 0.045), (10.0, 0.05)])
SPREADS = ZeroCurve.from_pairs([(1.0, 0.01), (5.0, 0.03)])
BASE = MarketData(100.0, 0.25, 0.0, dividend_yield=0.01)
SLOPED = BASE.with_curves(RATES, SPREADS, horizon=ex.T)
FLAT = MarketData(100.0, 0.25, 0.04, dividend_yield=0.01, credit_spread=0.02)
FLAT_AS_CURVES = FLAT.with_curves(ZeroCurve((1.0,), (0.04,)), ZeroCurve((1.0,), (0.02,)), horizon=5)
TF = Discounting.TF
STRAIGHT = ConvertibleBond(ex.T, 1e-6, ex.FACE, coupons=ex.COUPONS)
"""Coupon bond with a negligible conversion right: its value is the bond floor."""


@pytest.mark.parametrize(
    "pricer",
    [
        TFPDEPricer(200, 200),
        HazardPDEPricer(200, 200, model=HazardModel(eta=1.0, recovery=0.4)),
        CRRPricer(200),
        TrinomialPricer(200),
        MonteCarloPricer(n_paths=2000, exercise_per_year=12),
        TFEuropeanClosedForm(),
    ],
    ids=lambda p: p.name,
)
def test_flat_curves_give_the_flat_prices(pricer: object) -> None:
    bond = ex.COUPON_EUROPEAN if isinstance(pricer, TFEuropeanClosedForm) else ex.CALLABLE
    flat = pricer.price(bond, FLAT).price  # type: ignore[attr-defined]
    curves = pricer.price(bond, FLAT_AS_CURVES).price  # type: ignore[attr-defined]
    assert curves == pytest.approx(flat, abs=1e-9)


def test_bond_floor_on_the_curves() -> None:
    times, amounts = ex.COUPONS.payment_times, ex.COUPONS.amounts
    expected = sum(
        a * math.exp(-(RATES.zero_rate(t) + SPREADS.zero_rate(t)) * t)
        for t, a in zip(times, amounts, strict=True)
    ) + ex.FACE * math.exp(-(0.045 + 0.03) * ex.T)
    assert bond_floor(ex.AMERICAN_NO_CALL, SLOPED) == pytest.approx(expected, rel=1e-12)
    # no put: the put-adjusted floor is the floor
    assert put_adjusted_bond_floor(ex.AMERICAN_NO_CALL, SLOPED) == pytest.approx(expected)
    assert put_adjusted_bond_floor(ex.CALLABLE_PUTABLE, SLOPED) >= expected


@pytest.mark.parametrize(
    "pricer",
    [
        TFPDEPricer(200, 400),
        HazardPDEPricer(200, 400, model=HazardModel(eta=1.0, recovery=0.0)),
        MonteCarloPricer(n_paths=2000, exercise_per_year=12),
    ],
    ids=lambda p: p.name,
)
def test_a_straight_bond_is_worth_its_floor(pricer: object) -> None:
    """Without conversion the PDEs and Monte Carlo discount on the risky curve."""
    value = pricer.price(STRAIGHT, SLOPED).price  # type: ignore[attr-defined]
    assert value == pytest.approx(bond_floor(STRAIGHT, SLOPED), abs=1e-3)


def test_tf_pde_matches_the_closed_form_on_sloped_curves() -> None:
    exact = TFEuropeanClosedForm().price(ex.COUPON_EUROPEAN, SLOPED).price
    pde = TFPDEPricer(800, 800).price(ex.COUPON_EUROPEAN, SLOPED).price
    assert pde == pytest.approx(exact, abs=2e-3)
    # the curves matter: the flat market at the maturity zero rates differs
    flat = TFPDEPricer(800, 800).price(ex.COUPON_EUROPEAN, SLOPED.flattened(ex.T)).price
    assert abs(flat - exact) > 0.05


def test_trees_and_pde_agree_on_sloped_curves() -> None:
    """TF discounting: same level as the PDE, and the same effect of the curves."""
    flat = SLOPED.flattened(ex.T)
    pde = TFPDEPricer(800, 800)
    effect = pde.price(ex.CALLABLE, SLOPED).price - pde.price(ex.CALLABLE, flat).price
    for tree in (CRRPricer(1500, discounting=TF), TrinomialPricer(1000, discounting=TF)):
        value = tree.price(ex.CALLABLE, SLOPED).price
        assert value == pytest.approx(pde.price(ex.CALLABLE, SLOPED).price, abs=0.2)
        assert value - tree.price(ex.CALLABLE, flat).price == pytest.approx(effect, abs=0.01)


def test_escrowed_dividends_on_a_curve() -> None:
    divs = DividendSchedule.regular(1.5, 0.5, 2, 2.0)
    market = MarketData(100.0, 0.25, 0.0, dividends=divs).with_curves(RATES, horizon=ex.T)
    pde = TFPDEPricer(800, 800).price(ex.AMERICAN_NO_CALL, market).price
    crr = CRRPricer(1500, discounting=TF).price(ex.AMERICAN_NO_CALL, market).price
    assert crr == pytest.approx(pde, abs=0.1)


def test_hazard_pde_with_a_credit_curve() -> None:
    """Default model: the hazard follows the forward spread; R = 0 and η = 1 is the
    no-default model discounted at r + p (TF risky discounting of the whole value)."""
    model = HazardModel(eta=1.0, recovery=0.0)
    value = HazardPDEPricer(400, 400, model=model).price(ex.AMERICAN_NO_CALL, SLOPED).price
    tighter = SLOPED.bumped(credit_spread=-0.005)
    tighter_value = HazardPDEPricer(400, 400, model=model).price(ex.AMERICAN_NO_CALL, tighter)
    assert tighter_value.price > value
    down = BASE.with_curves(RATES, SPREADS.shifted(-0.05), horizon=ex.T)
    with pytest.raises(ValueError, match="negative"):
        HazardPDEPricer(100, 100, model=model).price(ex.AMERICAN_NO_CALL, down)


def test_black_scholes_uses_the_curves_for_the_floor() -> None:
    bs = BlackScholesApproximation().price(ex.AMERICAN_NO_CALL, SLOPED)
    assert bs.bond_floor == pytest.approx(bond_floor(ex.AMERICAN_NO_CALL, SLOPED))


def test_rho_is_a_parallel_shift() -> None:
    pde = TFPDEPricer(200, 200)
    up = pde.price(ex.CALLABLE, SLOPED.bumped(rate=1e-4)).price
    down = pde.price(ex.CALLABLE, SLOPED.bumped(rate=-1e-4)).price
    assert up < down  # a bond: rates up, value down


def test_paths_drift_at_the_forward_rates() -> None:
    times = np.linspace(0.0, 5.0, 61)
    drifts = risk_neutral_drifts(SLOPED, times)
    np.testing.assert_allclose(drifts, SLOPED.forward_rates(times) - 0.01)
    paths = simulate_paths(100.0, times, volatility=0.2, drift=drifts, n_paths=20000, seed=3)
    forward = 100.0 * math.exp(-0.01 * 5.0) / RATES.discount_factor(5.0)
    assert float(paths.spots[:, -1].mean()) == pytest.approx(forward, rel=0.01)

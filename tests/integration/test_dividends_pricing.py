"""Discrete dividends priced by the PDEs (jump condition), the trees and the closed forms."""

import math
from dataclasses import replace

import numpy as np
import pytest

from cbresearch import examples as ex
from cbresearch.hedging import (
    ValueSurface,
    delta_hedge,
    hedge_times,
    risk_neutral_drift,
    simulate_paths,
)
from cbresearch.market.dividends import DividendSchedule
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.black_scholes import BlackScholesApproximation
from cbresearch.pricing.black_scholes.vanilla import call_price
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer
from cbresearch.pricing.trees import CRRPricer, TrinomialPricer
from cbresearch.pricing.tsiveriotis_fernandes import TFEuropeanClosedForm, TFPDEPricer

S0, SIG, R = 100.0, 0.25, 0.04
D, TD = 5.0, 2.0
ONE = MarketData(S0, SIG, R, dividends=DividendSchedule.from_pairs([(TD, D)]))
QUARTERLY = MarketData(S0, SIG, R, dividends=DividendSchedule.regular(1.5, 0.25, 4, 5.0))


def _exact_european() -> float:
    """Zero-coupon European convertible (κ = 1, F = 100), one dividend, no credit.

    ``V0 = F e^{-rT} + e^{-r t_d} E[C_BS(S_{t_d} − D, T − t_d)]`` by Gauss–Hermite.
    """
    T = ex.T
    z, w = np.polynomial.hermite_e.hermegauss(200)
    w = w / w.sum()
    s_td = S0 * np.exp((R - 0.5 * SIG**2) * TD + SIG * math.sqrt(TD) * z)
    cont = [call_price(max(s - D, 1e-12), 100.0, T - TD, R, 0.0, SIG) for s in s_td]
    return 100.0 * math.exp(-R * T) + math.exp(-R * TD) * float(np.dot(w, cont))


def test_tf_pde_matches_the_exact_jump_model() -> None:
    exact = _exact_european()
    coarse = TFPDEPricer(400, 400).price(ex.ZERO_COUPON_EUROPEAN, ONE).price
    fine = TFPDEPricer(800, 800).price(ex.ZERO_COUPON_EUROPEAN, ONE).price
    assert fine == pytest.approx(exact, abs=2e-3)
    assert abs(fine - exact) < 0.5 * abs(coarse - exact)  # converges


def test_hazard_pde_without_default_matches_the_exact_jump_model() -> None:
    v = HazardPDEPricer(800, 800, model=HazardModel()).price(ex.ZERO_COUPON_EUROPEAN, ONE).price
    assert v == pytest.approx(_exact_european(), abs=2e-3)


def test_dividend_lowers_the_value_and_no_schedule_changes_nothing() -> None:
    pde = TFPDEPricer(400, 400)
    plain = MarketData(S0, SIG, R)
    assert pde.price(ex.AMERICAN_NO_CALL, ONE).price < pde.price(ex.AMERICAN_NO_CALL, plain).price
    empty = replace(plain, dividends=DividendSchedule())
    assert pde.price(ex.CALLABLE, empty).price == pde.price(ex.CALLABLE, plain).price


def test_early_conversion_before_a_large_dividend() -> None:
    """Converting cum-dividend pays: the American bond is worth more than the European."""
    big = MarketData(150.0, SIG, R, dividends=DividendSchedule.from_pairs([(1.0, 30.0)]))
    pde = TFPDEPricer(400, 400)
    american = pde.price(ex.ZERO_COUPON_AMERICAN, big).price
    european = pde.price(ex.ZERO_COUPON_EUROPEAN, big).price
    assert american > european + 5.0
    assert american >= 150.0 - 1e-6  # at least parity, converting now


@pytest.mark.parametrize(("market", "tol"), [(ONE, 0.1), (QUARTERLY, 0.6)])
def test_escrowed_trees_close_to_the_pde(market: MarketData, tol: float) -> None:
    """Escrowed model with the Beneder–Vorst volatility against the jump model."""
    pde = TFPDEPricer(800, 800).price(ex.AMERICAN_NO_CALL, market).price
    for pricer in (CRRPricer(1500), TrinomialPricer(800)):
        assert pricer.price(ex.AMERICAN_NO_CALL, market).price == pytest.approx(pde, abs=tol)


def test_closed_forms_use_the_escrowed_spot() -> None:
    bs = BlackScholesApproximation().price(ex.ZERO_COUPON_EUROPEAN, ONE).price
    tf = TFEuropeanClosedForm().price(ex.ZERO_COUPON_EUROPEAN, ONE).price
    s_star = S0 - D * math.exp(-R * TD)
    expected = 100.0 * math.exp(-R * ex.T) + call_price(s_star, 100.0, ex.T, R, 0.0, SIG)
    assert bs == pytest.approx(expected, abs=1e-9)
    assert tf == pytest.approx(expected, abs=1e-9)
    assert bs == pytest.approx(_exact_european(), abs=0.5)  # escrowed ≈ jump model


# ---------------------------------------------------------------------- hedging


def test_paths_drop_by_the_dividend_on_the_ex_date() -> None:
    times = hedge_times(ex.T, 12, ONE.dividends.times)
    k = int(np.argmin(np.abs(times - TD)))
    assert times[k] == pytest.approx(TD)
    paths = simulate_paths(
        S0, times, volatility=1e-8, drift=R, n_paths=2, seed=1, dividends=ONE.dividends
    )
    before = S0 * math.exp(R * times[k])
    assert paths.spots[0, k] == pytest.approx(before - D, rel=1e-6)


def test_consistent_hedge_with_discrete_dividends_has_zero_mean_pnl() -> None:
    surface = ValueSurface.from_pde(ex.ZERO_COUPON_EUROPEAN, ONE, TFPDEPricer(400, 500))
    times = hedge_times(ex.T, 52, ONE.dividends.times)
    paths = simulate_paths(
        S0,
        times,
        volatility=SIG,
        drift=risk_neutral_drift(ONE),
        n_paths=2000,
        seed=11,
        dividends=ONE.dividends,
    )
    s = delta_hedge(surface, ex.ZERO_COUPON_EUROPEAN, ONE, paths).summary(discounted=True)
    assert abs(s.mean) < 4.0 * s.stderr

"""Least-squares Monte Carlo: agreement with the PDEs and the path-dependent clauses."""

import math
from dataclasses import replace
from datetime import date

import pytest

from cbresearch import examples as ex
from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments import (
    CallSchedule,
    ContingentConversion,
    ConversionWindow,
    ExercisePeriod,
)
from cbresearch.instruments.library import load_terms
from cbresearch.market.dividends import DividendSchedule
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer, RecoveryBasis
from cbresearch.pricing.monte_carlo import MonteCarloPricer
from cbresearch.pricing.tsiveriotis_fernandes import TFEuropeanClosedForm, TFPDEPricer

MC = MonteCarloPricer(n_paths=10_000, soft_call_days=None, coco_days=None)
M0 = ex.MARKET_NO_CREDIT
#: LSM bias allowance: regression error of the exercise rule (see the module docstring)
BIAS = 0.35


def _close(r: PricingResult, target: float, bias: float = BIAS) -> None:
    se = float(r.diagnostics["stderr"])
    assert abs(r.price - target) < 4.0 * se + bias, (r.price, target, se)


def test_european_matches_the_closed_form() -> None:
    exact = TFEuropeanClosedForm().price(ex.COUPON_EUROPEAN, M0).price
    _close(MC.price(ex.COUPON_EUROPEAN, M0), exact, bias=0.0)


def test_very_volatile_american_bond_matches_the_hedge_model_pde() -> None:
    """σ = 96% over 5 years: a few paths at a parity of 100 or more.

    The unweighted regression let them set the fit and converted far too early
    (89.8 against 96.9); the weighted one does not (ASTS 1.625% 2034, module docstring).
    """
    bond = ex.ZERO_COUPON_AMERICAN
    market = replace(ex.MARKET, volatility=0.96, spot=40.0, dividend_yield=0.0)
    pde = HazardPDEPricer().price(bond, market).price
    mc = MonteCarloPricer(n_paths=20_000, soft_call_days=None, coco_days=None)
    _close(mc.price(bond, market), pde, bias=1.0)


@pytest.mark.parametrize("name", ["american_no_call", "callable", "callable_putable"])
def test_american_features_match_the_tf_pde_without_credit(name: str) -> None:
    bond = ex.ALL_CONTRACTS[name]
    _close(MC.price(bond, M0), TFPDEPricer(800, 800).price(bond, M0).price)


@pytest.mark.slow
@pytest.mark.parametrize("model", [HazardModel(eta=1.0, recovery=0.4), HazardModel(eta=0.3)])
def test_hazard_model_matches_the_hazard_pde(model: HazardModel) -> None:
    mc = replace(MC, model=model)
    for bond in (ex.AMERICAN_NO_CALL, ex.CALLABLE_PUTABLE):
        pde = HazardPDEPricer(800, 800, model=model).price(bond, ex.MARKET).price
        _close(mc.price(bond, ex.MARKET), pde)


def test_discrete_dividends_match_the_pde() -> None:
    market = replace(M0, dividends=DividendSchedule.regular(1.5, 0.25, 4, 5.0))
    pde = TFPDEPricer(800, 800).price(ex.ZERO_COUPON_EUROPEAN, market).price
    _close(MC.price(ex.ZERO_COUPON_EUROPEAN, market), pde, bias=0.05)


def test_reproducible_and_validated() -> None:
    a = MC.price(ex.CALLABLE, M0)
    assert a.price == MC.price(ex.CALLABLE, M0).price
    assert a.diagnostics["stderr"] > 0.0
    with pytest.raises(ValidationError):
        MonteCarloPricer(n_paths=1001)
    with pytest.raises(ValidationError):
        MonteCarloPricer(soft_call_days=(31, 30))
    with pytest.raises(ValidationError):
        MonteCarloPricer(
            model=HazardModel(recovery=0.4, recovery_basis=RecoveryBasis.BOND_COMPONENT)
        )


# ------------------------------------------------------------ path-dependent clauses

SOFT = replace(ex.AMERICAN_NO_CALL, calls=CallSchedule((ExercisePeriod(1.0, 5.0, 100.0, 1.3),)))


def test_soft_call_on_20_of_30_days_is_worth_more_to_the_holder() -> None:
    instant = MC.price(SOFT, M0).price
    counted = replace(MC, soft_call_days=(20, 30)).price(SOFT, M0).price
    assert counted > instant + 0.3
    # never above the bond without the call
    assert counted < MC.price(ex.AMERICAN_NO_CALL, M0).price + 0.1


def test_contingent_conversion_on_trading_days_is_bounded() -> None:
    market = replace(M0, dividend_yield=0.06)
    coco = replace(ex.AMERICAN_NO_CALL, contingent_conversion=ContingentConversion(2.0, 3.0))
    free = replace(ex.AMERICAN_NO_CALL, conversion=ConversionWindow(3.0, ex.T))
    mc = replace(MC, coco_days=(20, 30))
    lo = mc.price(free, market).price
    mid = mc.price(coco, market).price
    hi = mc.price(ex.AMERICAN_NO_CALL, market).price
    assert lo - 0.05 < mid < hi + 0.05
    assert lo < hi - 0.3


@pytest.mark.parametrize("bond", [ex.ZERO_COUPON_EUROPEAN, ex.CALLABLE_PUTABLE])
def test_full_protection_by_ratio_adjustment_keeps_the_parity(bond: object) -> None:
    """κ ← κS/(S − D) keeps κS on every path: the price equals the no-dividend one."""
    market = replace(M0, dividends=DividendSchedule.regular(1.0, 0.25, 4, 5.0))
    protected = replace(MC, adjust_conversion_ratio=True).price(bond, market).price  # type: ignore[arg-type]
    plain = MC.price(bond, M0).price  # type: ignore[arg-type]
    unprotected = MC.price(bond, market).price  # type: ignore[arg-type]
    assert protected == pytest.approx(plain, abs=1e-9)
    assert unprotected < plain - 1.0


@pytest.mark.slow
def test_library_bond_with_trading_day_clauses() -> None:
    terms = load_terms("MSTR_0_2030")
    vd = date(2026, 12, 18)
    bond = terms.to_bond(vd, conversion="contingent")
    assert bond.contingent_conversion is not None
    assert bond.contingent_conversion.quarter_start == pytest.approx(-78 / 365)  # 1 October
    market = MarketData(350.0, 0.55, 0.04, credit_spread=0.02)
    model = HazardModel(eta=1.0, recovery=0.4)
    counted = MonteCarloPricer(n_paths=6_000, model=model).price(bond, market)
    pde = HazardPDEPricer(400, 400, model=model).price(bond, market).price
    # harder soft call (20 of 30 days) only adds value for the holder
    assert counted.price > pde - 4.0 * float(counted.diagnostics["stderr"]) - BIAS


def test_frozen_exercise_rule() -> None:
    """Same price at the base market; the rolled bond (Theta) gets its own fit."""
    mc = MonteCarloPricer(n_paths=2_000, soft_call_days=None, coco_days=None)
    bond, market = ex.CALLABLE, ex.MARKET
    frozen = mc.with_frozen_rule(bond, market)
    base = frozen.price(bond, market)
    assert base.price == mc.price(bond, market).price
    assert base.diagnostics["frozen_rule"] is True
    bumped = market.bumped(spot=1.0)
    assert frozen.price(bond, bumped).price != mc.price(bond, bumped).price
    rolled = bond.rolled(1.0 / 365.0)
    assert frozen.price(rolled, market).price == mc.price(rolled, market).price
    assert frozen.name == mc.name


def test_control_variate_has_the_known_mean_and_cuts_the_error() -> None:
    """The stopped conversion shares average κS0, and the control lowers the error."""
    bond = ex.CALLABLE_PUTABLE
    plain = replace(MC, control_variate=False).price(bond, M0)  # type: ignore[arg-type]
    cv = MC.price(bond, M0)  # type: ignore[arg-type]
    d = cv.diagnostics
    assert d["control_variate"]
    assert not plain.diagnostics["control_variate"]
    assert d["stderr"] < 0.8 * plain.diagnostics["stderr"]  # 0.13 against 0.20
    assert d["stderr"] < d["stderr_without_cv"]
    tol = 4.0 * math.hypot(d["stderr"], plain.diagnostics["stderr"]) + 0.35
    assert cv.price == pytest.approx(plain.price, abs=tol)

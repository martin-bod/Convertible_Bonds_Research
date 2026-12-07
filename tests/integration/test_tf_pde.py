"""TF PDE: analytic anchors, observed convergence order, agreement with trees."""

import math

import numpy as np
import pytest

from cbresearch.core import ValidationError
from cbresearch.market import MarketData
from cbresearch.pricing.black_scholes import BlackScholesApproximation
from cbresearch.pricing.bond import bond_floor
from cbresearch.pricing.tsiveriotis_fernandes import (
    TFEuropeanClosedForm,
    TFPDEPricer,
    TFTrinomialPricer,
)
from tests.fixtures import contracts as fx


def test_european_matches_closed_form() -> None:
    for b in (fx.ZERO_COUPON_EUROPEAN, fx.COUPON_EUROPEAN):
        ref = TFEuropeanClosedForm().price(b, fx.MARKET)
        res = TFPDEPricer(800, 400).price(b, fx.MARKET)
        assert res.price == pytest.approx(ref.price, abs=3e-4)
        assert res.cash_component == pytest.approx(ref.cash_component, abs=3e-3)


def test_european_second_order_convergence() -> None:
    b = fx.COUPON_EUROPEAN
    ref = TFEuropeanClosedForm().price(b, fx.MARKET).price
    errs = [abs(TFPDEPricer(100 * k, 50 * k).price(b, fx.MARKET).price - ref) for k in (1, 2, 4, 8)]
    orders = [math.log2(errs[i] / errs[i + 1]) for i in range(3)]
    assert all(1.7 < p < 2.3 for p in orders), orders


def test_without_cell_averaging_convergence_is_degraded() -> None:
    b = fx.COUPON_EUROPEAN
    ref = TFEuropeanClosedForm().price(b, fx.MARKET).price
    plain = TFPDEPricer(400, 200, cell_averaging=False).price(b, fx.MARKET).price
    averaged = TFPDEPricer(400, 200).price(b, fx.MARKET).price
    assert abs(averaged - ref) < abs(plain - ref) / 10


def test_no_credit_no_dividend_zero_coupon_matches_black_scholes() -> None:
    b, m = fx.ZERO_COUPON_AMERICAN, fx.MARKET_NO_CREDIT
    ref = BlackScholesApproximation(strict=False).price(b, m).price
    assert TFPDEPricer(800, 400).price(b, m).price == pytest.approx(ref, abs=1e-3)


def test_american_agrees_with_tf_trinomial() -> None:
    b = fx.AMERICAN_NO_CALL
    pde = TFPDEPricer(3200, 1600).price(b, fx.MARKET).price
    tree = TFTrinomialPricer(4000).price(b, fx.MARKET).price
    assert pde == pytest.approx(tree, abs=5e-3)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["callable", "callable_putable"])
def test_callable_self_convergence_and_tree_agreement(name: str) -> None:
    b = fx.ALL_CONTRACTS[name]
    prices = [TFPDEPricer(400 * k, 200 * k).price(b, fx.MARKET).price for k in (1, 2, 4, 8)]
    diffs = np.abs(np.diff(prices))
    assert diffs[-1] < 0.05
    assert diffs[-1] < diffs[0]
    tree = TFTrinomialPricer(4000).price(b, fx.MARKET).price
    assert prices[-1] == pytest.approx(tree, abs=0.3)  # trees are erratic here, see CHANGELOG


def test_solution_properties_on_grid() -> None:
    b = fx.AMERICAN_NO_CALL
    sol = TFPDEPricer(400, 200).solve(b, fx.MARKET)
    S = sol.grid.spots
    assert S[sol.grid.spot_index] == pytest.approx(fx.MARKET.spot, rel=1e-14)
    assert np.all(np.diff(sol.value) >= -1e-9)  # increasing in S
    assert np.all(sol.value >= S - 1e-9)  # at least parity
    assert np.all(sol.cash >= -1e-9)
    # C <= B holds up to the time-discretisation error of the ODE part C_τ = -(r + r_c) C
    # (the boundary decays exactly, the interior with the Crank-Nicolson factor).
    floor = bond_floor(b, fx.MARKET)
    assert np.all(sol.cash <= floor + 2e-3)
    assert np.all(sol.value >= floor - 2e-3)


def test_decomposition_and_diagnostics() -> None:
    res = TFPDEPricer(400, 200).price(fx.CALLABLE_PUTABLE, fx.MARKET)
    assert res.price == pytest.approx(res.cash_component + res.equity_component)  # type: ignore[operator]
    d = res.diagnostics
    assert d["peclet"] < 1.0
    assert d["n_time"] >= 200
    assert d["cell_averaging"] is True


def test_invalid_settings() -> None:
    with pytest.raises(ValidationError):
        TFPDEPricer(theta=0.3)
    with pytest.raises(ValidationError, match="Péclet"):
        TFPDEPricer(6, 10).price(fx.AMERICAN_NO_CALL, MarketData(100.0, 0.05, 0.5))

"""Hedge-model PDE (AFV 2003): analytic limits, model relations, Greeks."""

import dataclasses
import math

import numpy as np
import pytest

from cbresearch.core import ValidationError
from cbresearch.instruments import ConvertibleBond
from cbresearch.market import MarketData
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer, RecoveryBasis
from cbresearch.pricing.finite_difference.contract import exercise_obstacles
from cbresearch.pricing.time_grid import build_contract_terms, event_aligned_times
from cbresearch.pricing.tsiveriotis_fernandes import TFPDEPricer
from cbresearch.risk import pde_greeks
from tests.fixtures import afv2003 as afv
from tests.fixtures import contracts as fx

# A bond with a negligible conversion right: a risky zero-coupon bond.
T, F, R_FREE, P, REC = 5.0, 100.0, 0.05, 0.03, 0.4
STRAIGHT = ConvertibleBond(T, 1e-8, F)
FLAT = MarketData(100.0, 0.2, R_FREE, 0.0)


@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_zero_coupon_bond_recovering_face(eta: float) -> None:
    """V = F e^{-(r+p)T} + pRF/(r+p) (1 - e^{-(r+p)T})."""
    m = HazardModel(eta=eta, recovery=REC, hazard=P)
    v = HazardPDEPricer(400, 400, model=m).price(STRAIGHT, FLAT).price
    k = R_FREE + P
    exact = F * math.exp(-k * T) + P * REC * F / k * (1.0 - math.exp(-k * T))
    assert v == pytest.approx(exact, abs=1e-4)


@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_zero_coupon_bond_recovering_bond_component(eta: float) -> None:
    """AFV eq. 4.21: B = F exp(-(r + p(1 - R))T), the spread is p(1 - R)."""
    m = HazardModel(eta=eta, recovery=REC, hazard=P, recovery_basis=RecoveryBasis.BOND_COMPONENT)
    res = HazardPDEPricer(400, 400, model=m).price(STRAIGHT, FLAT)
    exact = F * math.exp(-(R_FREE + P * (1.0 - REC)) * T)
    assert res.price == pytest.approx(exact, abs=1e-4)
    assert res.diagnostics["bond_component"] == pytest.approx(exact, abs=1e-4)


def test_total_default_without_recovery_is_no_default_at_r_plus_p() -> None:
    """η = 1, R = 0: the hedge model is the no-default problem with r → r + p."""
    p = 0.02
    v = HazardPDEPricer(400, 400, model=HazardModel(eta=1.0, hazard=p)).price(
        afv.BOND, afv.MARKET_NO_DEFAULT
    )
    shifted = dataclasses.replace(afv.MARKET_NO_DEFAULT, rate=afv.MARKET_NO_DEFAULT.rate + p)
    ref = TFPDEPricer(400, 400).price(afv.BOND, shifted)
    assert v.price == pytest.approx(ref.price, abs=1e-9)


def test_no_default_matches_tf_without_spread() -> None:
    v = HazardPDEPricer(800, 800).price(afv.BOND, afv.MARKET_NO_DEFAULT).price
    assert v == pytest.approx(afv.NO_DEFAULT[3200], abs=1e-3)


@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_recovery_bases_agree_without_recovery(eta: float) -> None:
    face = HazardPDEPricer(200, 200, model=HazardModel(eta=eta))
    bond = dataclasses.replace(
        face, model=HazardModel(eta=eta, recovery_basis=RecoveryBasis.BOND_COMPONENT)
    )
    assert face.price(afv.BOND, afv.MARKET_TF).price == bond.price(afv.BOND, afv.MARKET_TF).price


def test_value_ordering_afv_figure_2() -> None:
    """No default > partial default > TF > total default (AFV section 6)."""
    n = 400
    no_default = HazardPDEPricer(n, n).price(afv.BOND, afv.MARKET_NO_DEFAULT).price
    partial = HazardPDEPricer(n, n, model=HazardModel(eta=0.0)).price(afv.BOND, afv.MARKET_TF)
    half = HazardPDEPricer(n, n, model=HazardModel(eta=0.5)).price(afv.BOND, afv.MARKET_TF)
    total = HazardPDEPricer(n, n, model=HazardModel(eta=1.0)).price(afv.BOND, afv.MARKET_TF)
    tf = TFPDEPricer(n, n).price(afv.BOND, afv.MARKET_TF).price
    assert no_default > partial.price > tf > total.price
    assert partial.price > half.price > total.price


@pytest.mark.parametrize("basis", list(RecoveryBasis))
def test_value_increases_with_recovery_afv_figure_4(basis: RecoveryBasis) -> None:
    values = [
        HazardPDEPricer(
            300, 300, model=HazardModel(eta=1.0, recovery=r, hazard=0.02, recovery_basis=basis)
        )
        .price(afv.BOND, afv.MARKET_TF)
        .price
        for r in (0.0, 0.5, 1.0)
    ]
    assert values == sorted(values)
    # "curious fact": with R = 100% the value exceeds the no-default value
    no_default = HazardPDEPricer(300, 300).price(afv.BOND, afv.MARKET_NO_DEFAULT).price
    assert values[-1] > no_default


def test_bond_component_recovery_exceeds_face_recovery_here() -> None:
    """With R > 0, B (coupons and put included) exceeds F on this contract."""
    face_model = HazardModel(eta=1.0, recovery=0.5, hazard=0.02)
    face = HazardPDEPricer(300, 300, model=face_model)
    bond = HazardPDEPricer(
        300, 300, model=dataclasses.replace(face_model, recovery_basis=RecoveryBasis.BOND_COMPONENT)
    )
    v_face = face.price(afv.BOND, afv.MARKET_TF).price
    res = bond.price(afv.BOND, afv.MARKET_TF)
    assert res.price > v_face
    assert 0.0 < res.diagnostics["bond_component"] <= res.price


def test_hazard_increasing_as_share_falls_lowers_the_value() -> None:
    """AFV Figure 5: p(S) = p0 (S/S0)^α with α < 0, at S = S0 = 100."""
    values = [
        HazardPDEPricer(400, 400, model=HazardModel(eta=1.0, alpha=a))
        .price(afv.BOND, afv.MARKET_TF)
        .price
        for a in (0.0, -1.2, -2.0)
    ]
    assert values == sorted(values, reverse=True)


def test_hazard_rate_is_implied_from_the_spread() -> None:
    m = HazardModel(recovery=0.5)
    assert m.base_hazard(fx.MARKET) == pytest.approx(fx.MARKET.credit_spread / 0.5)
    res = HazardPDEPricer(200, 200, model=m).price(fx.CALLABLE, fx.MARKET)
    assert res.diagnostics["hazard_rate"] == pytest.approx(0.06)


@pytest.mark.parametrize("bond", list(fx.ALL_CONTRACTS.values()))
@pytest.mark.parametrize("basis", list(RecoveryBasis))
def test_solution_respects_exercise_constraints(
    bond: ConvertibleBond, basis: RecoveryBasis
) -> None:
    pricer = HazardPDEPricer(
        300, 150, model=HazardModel(eta=0.5, recovery=0.3, alpha=-1.2, recovery_basis=basis)
    )
    sol = pricer.solve(bond, fx.MARKET)
    terms = build_contract_terms(bond, event_aligned_times(bond, pricer.n_time))
    floor, cap = exercise_obstacles(bond, terms, 0, sol.grid.spots)
    assert np.all(np.isfinite(sol.value))
    assert np.all(sol.value >= np.minimum(floor, cap) - 1e-9)
    assert np.all(sol.value <= np.maximum(cap, floor) + 1e-9)
    if sol.bond_component is not None:
        assert np.all(sol.bond_component <= sol.value + 1e-12)


def test_pde_greeks_converge_with_a_hazard_growing_as_the_share_falls() -> None:
    """Grid Greeks are stable under refinement (bumps would rebuild a noisy grid)."""
    m = HazardModel(eta=0.5, recovery=0.3, alpha=-1.2)
    coarse = pde_greeks(fx.CALLABLE, fx.MARKET, HazardPDEPricer(400, 400, model=m))
    fine = pde_greeks(fx.CALLABLE, fx.MARKET, HazardPDEPricer(1600, 800, model=m))
    assert 0.0 < coarse.delta < 1.0
    assert coarse.delta == pytest.approx(fine.delta, abs=1e-3)
    assert coarse.gamma == pytest.approx(fine.gamma, rel=0.02)
    assert coarse.vega == pytest.approx(fine.vega, rel=0.02)
    assert coarse.vega > 0.0
    assert coarse.credit_rho < 0.0  # a wider spread means a higher hazard rate


def test_upwinding_is_reported_and_harmless_without_it() -> None:
    steep = HazardPDEPricer(400, 400, model=HazardModel(eta=1.0, alpha=-2.0))
    assert steep.price(afv.BOND, afv.MARKET_TF).diagnostics["upwind_nodes"] > 0
    flat = HazardPDEPricer(400, 400, model=HazardModel(eta=1.0))
    assert flat.price(afv.BOND, afv.MARKET_TF).diagnostics["upwind_nodes"] == 0


def test_credit_rho_is_zero_when_the_hazard_is_fixed() -> None:
    pricer = HazardPDEPricer(200, 100, model=HazardModel(hazard=0.03))
    assert pde_greeks(fx.CALLABLE, fx.MARKET, pricer).credit_rho == 0.0


def test_invalid_model_inputs() -> None:
    with pytest.raises(ValidationError):
        HazardModel(eta=1.5)
    with pytest.raises(ValidationError):
        HazardModel(recovery=-0.1)
    with pytest.raises(ValidationError):
        HazardModel(hazard=-0.01)
    with pytest.raises(ValidationError):
        HazardModel(reference_spot=0.0)
    with pytest.raises(ValidationError):
        HazardModel(recovery=1.0).base_hazard(fx.MARKET)
    with pytest.raises(ValidationError):
        HazardPDEPricer(theta=0.3)

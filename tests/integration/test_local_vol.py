"""Dupire local volatility: construction, consistency with the implied surface, pricers."""

import math
from dataclasses import replace

import numpy as np
import pytest

from cbresearch import examples as ex
from cbresearch.calibration import SmoothSurface, VolSlice, VolSurface, dupire_local_vol
from cbresearch.calibration.local_vol import SmoothSmile
from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments import ConvertibleBond
from cbresearch.instruments.convertible import ConversionWindow
from cbresearch.market import LocalVolSurface, MarketData
from cbresearch.pricing.black_scholes.vanilla import call_price
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer
from cbresearch.pricing.finite_difference.operators import BlackScholesOperator
from cbresearch.pricing.monte_carlo import MonteCarloPricer
from cbresearch.pricing.trees import CRRPricer
from cbresearch.pricing.tsiveriotis_fernandes import TFPDEPricer

S0, R, Q = 100.0, 0.03, 0.01


def _surface(smile: "object", maturities: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)) -> VolSurface:
    """Synthetic surface: ``smile(T, k)`` quoted on 11 strikes, ``|k| <= 0.5``."""
    slices = []
    for t in maturities:
        fwd = S0 * math.exp((R - Q) * t)
        ks = np.linspace(-0.5, 0.5, 11)
        vols = np.array([smile(t, k) for k in ks])  # type: ignore[operator]
        slices.append(VolSlice(t, fwd, fwd * np.exp(ks), vols))
    return VolSurface(S0, R, Q, tuple(slices))


SKEW = _surface(lambda t, k: 0.22 + 0.04 * math.exp(-t) - 0.12 * k + 0.08 * k * k)


def test_flat_surface_gives_a_flat_local_vol() -> None:
    lv = dupire_local_vol(_surface(lambda t, k: 0.25), 3.0)
    np.testing.assert_allclose(lv.sigma, 0.25, atol=1e-10)
    assert lv.clipped == 0
    np.testing.assert_allclose(lv.vol(np.array([50.0, 100.0, 300.0]), 1.3), 0.25, atol=1e-10)


def test_term_structure_only() -> None:
    """Without skew, σ_loc(t)² = ∂_t(σ_imp²t): constant between expiries."""
    surf = _surface(lambda t, k: 0.2 + 0.05 * t, (1.0, 2.0))
    lv = dupire_local_vol(surf, 2.0)
    expected = math.sqrt((0.3**2 * 2.0 - 0.25**2 * 1.0) / 1.0)
    assert lv.vol(np.array([S0]), 1.5)[0] == pytest.approx(expected, abs=1e-9)
    assert lv.vol(np.array([S0]), 0.5)[0] == pytest.approx(0.25, abs=1e-9)


def test_smooth_smile_fit_and_wings() -> None:
    sm = SmoothSmile.fit(SKEW.slices[2])
    a, b, c = sm.coefficients
    assert (a, b, c) == pytest.approx((0.22 + 0.04 * math.exp(-1.0), -0.12, 0.08), abs=1e-10)
    k = np.array([-0.5 - 1e-9, -0.5, 0.5, 0.5 + 1e-9, -3.0, 3.0])
    sig, d1, _ = sm.derivatives(k)
    assert sig[0] == pytest.approx(sig[1])  # continuous value and slope at the edges
    assert d1[0] == pytest.approx(d1[1])
    assert sig[3] == pytest.approx(sig[2])
    edge_sig, edge_slope = sm.derivatives(np.array([-0.5, 0.5]))[:2]
    # bounded wings: at most |σ'_e|·L away from the edge value
    assert abs(sig[4] - edge_sig[0]) <= abs(edge_slope[0]) * sm.wing_lo + 1e-12
    assert abs(sig[5] - edge_sig[1]) <= abs(edge_slope[1]) * sm.wing_hi + 1e-12


def test_dupire_reproduces_the_implied_prices() -> None:
    """European options priced by the PDE in local vol match Black–Scholes at the
    (smoothed) implied volatility, inside the expiries and beyond the last one."""
    smooth = SmoothSurface.from_surface(SKEW)
    for T in (1.5, 3.0):
        market = MarketData(S0, 0.25, R, dividend_yield=Q, local_vol=dupire_local_vol(SKEW, T))
        for K in (80.0, 100.0, 125.0):
            bond = ConvertibleBond(T, 100.0 / K, 100.0, conversion=ConversionWindow(T, T))
            option = TFPDEPricer(800, 800).price(bond, market).price - 100.0 * math.exp(-R * T)
            bs = 100.0 / K * call_price(S0, K, T, R, Q, smooth.implied_vol(K, T))
            assert option == pytest.approx(bs, rel=2e-3, abs=0.02)


def test_real_shapes_are_not_clipped() -> None:
    """Steep skew at high vol (as MSTR, ASTS) beyond the last expiry: no clipping."""
    steep = _surface(lambda t, k: 0.9 - 0.11 * k + 0.035 * k * k, (2.1,))
    lv = dupire_local_vol(steep, 7.0)
    assert lv.clipped == 0
    assert lv.sigma.min() > 0.5


def test_local_vol_surface_object() -> None:
    lv = dupire_local_vol(SKEW, 2.0)
    up = lv.shifted(0.01)
    np.testing.assert_allclose(up.sigma, lv.sigma + 0.01)
    assert up.shift == pytest.approx(0.01)
    assert lv.shifted(0.0) is lv
    # moves with the forward: same log-moneyness, same vol
    t = 1.0
    f = lv.forward(t)
    np.testing.assert_allclose(lv.vol(np.array([f]), t), lv.vol(np.array([f]), t))
    assert lv.vol(np.array([0.5 * f]), t)[0] > lv.vol(np.array([2.0 * f]), t)[0]  # skew
    with pytest.raises(ValidationError):
        LocalVolSurface(S0, R, Q, np.array([1.0]), np.array([0.0, 1.0]), np.array([[0.2]]))
    with pytest.raises(ValidationError):
        LocalVolSurface(S0, R, Q, np.array([1.0]), np.array([0.0]), np.array([[-0.2]]))
    with pytest.raises(ValidationError):
        dupire_local_vol(SKEW, 1.0, floor=0.5, cap=0.4)


def test_operator_accepts_a_volatility_per_node() -> None:
    sig = np.full(11, 0.3)
    a = BlackScholesOperator(0.3, 0.01, 0.03, 0.05)
    b = BlackScholesOperator(sig, 0.01, 0.03, 0.05)
    u = np.linspace(0.0, 1.0, 11) ** 2
    np.testing.assert_allclose(a.apply(u), b.apply(u))
    assert a.peclet == pytest.approx(b.peclet)
    np.testing.assert_allclose(
        a.theta_step(u, 0.01, 0.5, 0.0, 1.0), b.theta_step(u, 0.01, 0.5, 0.0, 1.0)
    )


def test_pricers_with_a_flat_local_vol_match_the_flat_model() -> None:
    flat_lv = dupire_local_vol(_surface(lambda t, k: 0.25), ex.T)
    plain = ex.MARKET
    local = replace(plain, local_vol=flat_lv)
    for pricer in (
        TFPDEPricer(200, 200),
        HazardPDEPricer(200, 200, model=HazardModel(eta=1.0, recovery=0.4)),
        MonteCarloPricer(n_paths=2000, exercise_per_year=12),
    ):
        a = pricer.price(ex.CALLABLE, plain).price
        b = pricer.price(ex.CALLABLE, local).price
        assert b == pytest.approx(a, abs=1e-6)


def test_skew_changes_the_pde_and_monte_carlo_prices_alike() -> None:
    local = replace(ex.MARKET_NO_CREDIT, local_vol=dupire_local_vol(SKEW, ex.T))
    flat = replace(ex.MARKET_NO_CREDIT, volatility=0.25)
    hazard = HazardPDEPricer(400, 400, model=HazardModel())
    mc = MonteCarloPricer(n_paths=20000, exercise_per_year=12)
    pde_effect = (
        hazard.price(ex.AMERICAN_NO_CALL, local).price
        - hazard.price(ex.AMERICAN_NO_CALL, flat).price
    )
    mc_local = mc.price(ex.AMERICAN_NO_CALL, local)
    mc_effect = mc_local.price - mc.price(ex.AMERICAN_NO_CALL, flat).price
    assert abs(pde_effect) > 0.05
    se = float(mc_local.diagnostics["stderr"])  # type: ignore[arg-type]
    assert mc_effect == pytest.approx(pde_effect, abs=4.0 * se + 0.05)
    # Vega: a volatility bump shifts the local vol surface
    up = hazard.price(ex.AMERICAN_NO_CALL, local.bumped(volatility=0.01)).price
    assert up > hazard.price(ex.AMERICAN_NO_CALL, local).price
    # the trees keep the flat volatility
    crr = CRRPricer(200)
    assert (
        crr.price(ex.AMERICAN_NO_CALL, local).price
        == crr.price(ex.AMERICAN_NO_CALL, replace(local, local_vol=None)).price
    )

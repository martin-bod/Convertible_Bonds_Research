"""Delta-hedge simulator: surface, scenarios, accounting and model consistency."""

import math

import numpy as np
import pytest

from cbresearch import examples as ex
from cbresearch.core.exceptions import ValidationError
from cbresearch.hedging import (
    COMPONENTS,
    DefaultScenario,
    ExitReason,
    HedgeCosts,
    Remark,
    SpotPaths,
    ValueSurface,
    breakeven,
    delta_hedge,
    hedge_times,
    risk_neutral_drift,
    simulate_paths,
)
from cbresearch.market import MarketData
from cbresearch.market.heston import HestonParameters
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer, RecoveryBasis
from cbresearch.pricing.tsiveriotis_fernandes import TFPDEPricer

PDE = TFPDEPricer(n_space=400, n_time=500)
BOND = ex.ZERO_COUPON_EUROPEAN
MARKET = ex.MARKET_NO_CREDIT


@pytest.fixture(scope="module")
def surface() -> ValueSurface:
    return ValueSurface.from_pde(BOND, MARKET, PDE)


def _paths(vol: float, n_paths: int = 2000, steps: int = 52, seed: int = 7) -> SpotPaths:
    return simulate_paths(
        MARKET.spot,
        hedge_times(BOND.maturity, steps),
        volatility=vol,
        drift=risk_neutral_drift(MARKET),
        n_paths=n_paths,
        seed=seed,
    )


def _deterministic(bond_maturity: float, spots: list[float], steps: int = 52) -> SpotPaths:
    times = hedge_times(bond_maturity, steps)
    path = np.interp(times, np.linspace(0.0, bond_maturity, len(spots)), spots)
    return SpotPaths(times, path[None, :], np.array([-1]), np.array([np.nan]))


# ------------------------------------------------------------------ value surface


def test_history_matches_the_price() -> None:
    sol = PDE.solve(ex.CALLABLE, ex.MARKET, keep_history=True)
    assert sol.history is not None
    assert sol.history.shape == (len(sol.times), sol.grid.n_nodes)
    # the first row is ex-coupon at t = 0 (no coupon there): the t = 0 value
    np.testing.assert_allclose(sol.history[0], sol.value)
    assert PDE.solve(ex.CALLABLE, ex.MARKET).history is None


def test_surface_price_equals_pricer_price() -> None:
    for pricer in (PDE, HazardPDEPricer(n_space=400, n_time=500, model=HazardModel(eta=1.0))):
        surf = ValueSurface.from_pde(ex.CALLABLE, ex.MARKET, pricer)
        assert surf.price(ex.MARKET.spot) == pytest.approx(
            pricer.price(ex.CALLABLE, ex.MARKET).price
        )
        assert surf.model == pricer.name


def test_coupon_accretes_then_drops() -> None:
    surf = ValueSurface.from_pde(ex.AMERICAN_NO_CALL, ex.MARKET, PDE)
    s = np.array([80.0])
    before = float(surf.at(0.5 - 1e-6, s).value[0])
    after = float(surf.at(0.5, s).value[0])
    assert before - after == pytest.approx(2.0, abs=1e-3)  # 4% semi-annual on 100


def test_surface_delta_and_gamma_match_pde_greeks(surface: ValueSurface) -> None:
    from cbresearch.risk import pde_greeks

    g = pde_greeks(BOND, MARKET, PDE)
    pt = surface.at(0.0, np.array([MARKET.spot]))
    assert float(pt.delta[0]) == pytest.approx(g.delta, rel=1e-9)
    assert float(pt.gamma[0]) == pytest.approx(g.gamma, rel=1e-6)


def test_breakeven_vol_equals_pricing_vol_without_credit(surface: ValueSurface) -> None:
    be = breakeven(surface, MARKET)
    assert be.volatility == pytest.approx(MARKET.volatility, abs=1e-3)
    assert be.daily_move == pytest.approx(be.volatility * MARKET.spot / math.sqrt(365.0))


def test_breakeven_vol_below_pricing_vol_with_credit_carry() -> None:
    # the TF cash component earns the credit spread: some of the time decay is paid by carry
    surf = ValueSurface.from_pde(BOND, ex.MARKET, PDE)
    assert breakeven(surf, ex.MARKET).volatility < ex.MARKET.volatility


# ------------------------------------------------------------------ scenarios


def test_paths_are_reproducible_and_risk_neutral() -> None:
    a, b = _paths(0.25, seed=3), _paths(0.25, seed=3)
    np.testing.assert_array_equal(a.spots, b.spots)
    disc = np.exp(-MARKET.rate * a.horizon) * a.spots[:, -1]
    assert np.mean(disc) == pytest.approx(MARKET.spot, rel=0.02)


def test_default_scenario_frequency_and_jump() -> None:
    scen = DefaultScenario(hazard=0.2, eta=0.5, recovery=0.4)
    times = hedge_times(2.0, 52)
    paths = simulate_paths(
        100.0, times, volatility=0.2, drift=0.0, n_paths=4000, seed=1, default=scen
    )
    frac = np.mean(paths.default_index >= 0)
    assert frac == pytest.approx(1.0 - math.exp(-0.4), abs=0.03)
    hit = paths.default_index >= 0
    pre = paths.spots[hit, paths.default_index[hit]]
    np.testing.assert_allclose(paths.post_default_spot[hit], 0.5 * pre)


def test_scenario_validation() -> None:
    with pytest.raises(ValidationError):
        DefaultScenario(hazard=0.1, alpha=-1.0)
    with pytest.raises(ValidationError):
        simulate_paths(100.0, hedge_times(1.0), volatility=0.2, drift=0.0, n_paths=3)
    with pytest.raises(ValidationError):
        DefaultScenario.from_model(
            HazardModel(recovery=0.4, recovery_basis=RecoveryBasis.BOND_COMPONENT), BOND, ex.MARKET
        )


# ------------------------------------------------------------------ accounting


def test_components_sum_to_final_pnl(surface: ValueSurface) -> None:
    res = delta_hedge(
        surface,
        BOND,
        MARKET,
        _paths(0.3, n_paths=200),
        purchase_price=110.0,
        costs=HedgeCosts(share_cost_bps=10.0, funding_spread=0.01),
        rebalance_every=2,
    )
    total = sum(res.components[k] for k in COMPONENTS)
    np.testing.assert_allclose(total, res.final_pnl, atol=1e-9)
    assert np.all(res.exit_reason == ExitReason.MATURITY)
    np.testing.assert_allclose(res.components["initial_edge"], res.model_price - 110.0)


def test_consistent_scenario_has_zero_mean_pnl_and_finer_hedge_less_risk(
    surface: ValueSurface,
) -> None:
    weekly = delta_hedge(surface, BOND, MARKET, _paths(0.25, steps=52)).summary(discounted=True)
    daily = delta_hedge(surface, BOND, MARKET, _paths(0.25, steps=252)).summary(discounted=True)
    for s in (weekly, daily):
        assert abs(s.mean) < 4.0 * s.stderr
    # discrete hedging error ~ 1/sqrt(number of rebalancings)
    assert weekly.std / daily.std == pytest.approx(math.sqrt(252 / 52), rel=0.15)


def test_realised_vol_drives_gamma_pnl(surface: ValueSurface) -> None:
    hi = delta_hedge(surface, BOND, MARKET, _paths(0.35)).summary(discounted=True)
    lo = delta_hedge(surface, BOND, MARKET, _paths(0.15)).summary(discounted=True)
    assert hi.mean > 10.0 * hi.stderr
    assert lo.mean < -10.0 * lo.stderr


def test_costs_reduce_pnl(surface: ValueSurface) -> None:
    paths = _paths(0.25, n_paths=200)
    free = delta_hedge(surface, BOND, MARKET, paths)
    costly = delta_hedge(surface, BOND, MARKET, paths, costs=HedgeCosts(share_cost_bps=20.0))
    assert np.all(costly.components["costs"] < 0.0)
    assert np.all(costly.final_pnl < free.final_pnl)


def test_cheap_purchase_adds_the_edge(surface: ValueSurface) -> None:
    paths = _paths(0.25, n_paths=200)
    fair = delta_hedge(surface, BOND, MARKET, paths)
    cheap = delta_hedge(surface, BOND, MARKET, paths, purchase_price=fair.model_price - 2.0)
    growth = math.exp(MARKET.rate * BOND.maturity)
    np.testing.assert_allclose(cheap.final_pnl - fair.final_pnl, 2.0 * growth, rtol=1e-9)


# ------------------------------------------------------------------ vol scenarios


def test_realised_vol_regime_change() -> None:
    times = hedge_times(1.0, 252)
    vols = np.where(times[:-1] < 0.5, 0.15, 0.45)
    p = simulate_paths(100.0, times, volatility=vols, drift=0.0, n_paths=4000, seed=3)
    r = np.diff(np.log(p.spots), axis=1)
    early, late = r[:, times[1:] <= 0.5], r[:, times[1:] > 0.5]
    assert np.std(early) * math.sqrt(252) == pytest.approx(0.15, rel=0.02)
    assert np.std(late) * math.sqrt(252) == pytest.approx(0.45, rel=0.02)
    with pytest.raises(ValidationError):
        simulate_paths(100.0, times, volatility=vols * 0.0, drift=0.0, n_paths=2)


def test_heston_paths_keep_the_martingale_and_the_variance() -> None:
    """Heston paths: risk-neutral mean, E[v_t], mean realised variance, ρ < 0."""
    h = HestonParameters(v0=0.09, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)
    times = hedge_times(1.0, 252)
    p = simulate_paths(100.0, times, volatility=0.2, drift=0.0, n_paths=8000, seed=4, heston=h)
    assert p.variances is not None
    assert p.variances.shape == p.spots.shape
    assert np.mean(p.spots[:, -1]) == pytest.approx(100.0, rel=0.01)
    expected = h.theta + (h.v0 - h.theta) * math.exp(-h.kappa * 1.0)
    assert np.mean(p.variances[:, -1]) == pytest.approx(expected, rel=0.05)
    rv = p.realised_vols()
    assert np.mean(rv**2) == pytest.approx(h.average_variance(1.0), rel=0.03)
    # negative correlation: the paths that fall end with a higher variance
    low = p.spots[:, -1] < np.median(p.spots[:, -1])
    assert np.mean(p.variances[low, -1]) > np.mean(p.variances[~low, -1])
    flat = simulate_paths(100.0, times, volatility=0.2, drift=0.0, n_paths=2, seed=4)
    assert flat.variances is None


def test_implied_vol_shock_books_vega_and_keeps_the_sum_exact(surface: ValueSurface) -> None:
    shocked = MARKET.bumped(volatility=0.05)
    remark = Remark(0.5, ValueSurface.from_pde(BOND, shocked, PDE))
    times = hedge_times(BOND.maturity, 52, (0.5,))
    vols = np.where(times[:-1] < 0.5, MARKET.volatility, shocked.volatility)
    paths = simulate_paths(
        MARKET.spot,
        times,
        volatility=vols,
        drift=risk_neutral_drift(MARKET),
        n_paths=2000,
        seed=11,
    )
    res = delta_hedge(surface, BOND, MARKET, paths, remark=remark)
    total = sum(res.components[k] for k in COMPONENTS)
    np.testing.assert_allclose(total, res.final_pnl, atol=1e-9)

    # the vega jump is the difference of the two surfaces at the shock
    k = int(np.searchsorted(times, 0.5))
    s_shock = paths.spots[:, k]
    jump = remark.surface.at(0.5, s_shock).value - surface.at(0.5, s_shock).value
    np.testing.assert_allclose(res.components["vega"], jump, atol=1e-12)
    assert np.all(jump >= -1e-9)
    assert np.mean(jump) > 0.1

    # realised vol = implied vol on both sides: the P&L is the vega jump, carried at r
    s = res.summary()
    grown = float(np.mean(jump)) * math.exp(MARKET.rate * (BOND.maturity - 0.5))
    assert abs(s.mean - grown) < 4.0 * s.stderr + 0.02

    without = delta_hedge(surface, BOND, MARKET, paths)
    np.testing.assert_allclose(without.components["vega"], 0.0)
    with pytest.raises(ValidationError):
        Remark(0.0, surface)


def test_hazard_model_consistent_scenario() -> None:
    market = MarketData(
        spot=100.0, volatility=0.25, rate=0.04, dividend_yield=0.01, credit_spread=0.03
    )
    model = HazardModel(eta=0.6, recovery=0.4)
    pricer = HazardPDEPricer(n_space=400, n_time=500, model=model)
    bond = ex.AMERICAN_NO_CALL
    surf = ValueSurface.from_pde(bond, market, pricer)
    scen = DefaultScenario.from_model(model, bond, market)
    paths = simulate_paths(
        market.spot,
        hedge_times(bond.maturity, 52),
        volatility=market.volatility,
        drift=risk_neutral_drift(market),
        n_paths=4000,
        seed=11,
        default=scen,
    )
    res = delta_hedge(surf, bond, market, paths, default=scen)
    s = res.summary(discounted=True)
    assert s.exits["default"] > 100
    assert abs(s.mean) < 4.0 * s.stderr
    assert s.components["default"] < 0.0  # the long bond loses on default


# ------------------------------------------------------------------ exercise


def test_forced_conversion_when_called() -> None:
    surf = ValueSurface.from_pde(ex.CALLABLE, ex.MARKET, PDE)
    paths = _deterministic(ex.CALLABLE.maturity, [100.0, 200.0, 200.0])
    res = delta_hedge(surf, ex.CALLABLE, ex.MARKET, paths)
    assert res.exit_reason[0] == ExitReason.CONVERSION
    assert res.exit_time[0] == pytest.approx(2.0, abs=0.03)
    assert res.hedge_ratio[0, -1] == 0.0


def test_put_exercised_when_the_share_collapses() -> None:
    surf = ValueSurface.from_pde(ex.CALLABLE_PUTABLE, ex.MARKET, PDE)
    paths = _deterministic(ex.CALLABLE_PUTABLE.maturity, [100.0, 30.0, 30.0])
    res = delta_hedge(surf, ex.CALLABLE_PUTABLE, ex.MARKET, paths)
    assert res.exit_reason[0] == ExitReason.PUT
    assert res.exit_time[0] == pytest.approx(3.0, abs=1e-9)


def test_simulator_validation(surface: ValueSurface) -> None:
    with pytest.raises(ValidationError):
        delta_hedge(surface, BOND, MARKET, _paths(0.25, n_paths=2), rebalance_every=0)
    with pytest.raises(ValidationError):
        delta_hedge(surface, ex.CALLABLE.rolled(1.0), MARKET, _paths(0.25, n_paths=2))
    scen = DefaultScenario(hazard=1.0)
    paths = simulate_paths(
        100.0, hedge_times(1.0), volatility=0.2, drift=0.0, n_paths=20, default=scen
    )
    with pytest.raises(ValidationError):
        delta_hedge(surface, BOND, MARKET, paths)

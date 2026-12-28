"""Back end of the GUI *Hedging* tab."""

import dataclasses

import numpy as np
import pytest

from cbresearch import examples as ex
from cbresearch.core.exceptions import ValidationError
from cbresearch.gui.hedging_service import HedgeInputs, simulate_hedge
from cbresearch.gui.service import Model, ModelSpec
from cbresearch.market.heston import HestonParameters

SPEC = ModelSpec(n_space=300, n_time=200)


def _rows(report, section: str) -> dict[str, str]:  # type: ignore[no-untyped-def]
    return dict(dict(report.rows)[section])


def test_consistent_hedge_has_zero_mean_pnl() -> None:
    market = ex.MARKET_NO_CREDIT
    r = simulate_hedge(ex.CALLABLE, market, SPEC, HedgeInputs(market.volatility, n_paths=1000))
    mean, se = float(np.mean(r.final_pnl)), float(np.std(r.final_pnl) / np.sqrt(1000))
    assert abs(mean) < 4.0 * se + 0.02
    assert r.mtm_bands.shape == (4, len(r.times))
    assert r.times[-1] == pytest.approx(1.0)
    assert r.surface_model == "tf_pde"
    assert "Break-even volatility" in _rows(r, "Break-even today")


def test_cheap_purchase_shows_as_initial_edge() -> None:
    market = ex.MARKET_NO_CREDIT
    base = simulate_hedge(ex.CALLABLE, market, SPEC, HedgeInputs(0.25, n_paths=200))
    model = float(_rows(base, "Set-up")["Model price (dirty)"])
    cheap = simulate_hedge(
        ex.CALLABLE, market, SPEC, HedgeInputs(0.25, n_paths=200, purchase_price=model - 2.0)
    )
    edge = _rows(cheap, "Attribution (mean per path)")["Initial edge (model − purchase)"]
    assert float(edge) == pytest.approx(2.0, abs=1e-3)
    assert np.mean(cheap.final_pnl) == pytest.approx(np.mean(base.final_pnl) + 2.0, abs=0.01)


def test_weekly_rebalancing_and_horizon_capped_at_maturity() -> None:
    r = simulate_hedge(
        ex.CALLABLE,
        ex.MARKET,
        SPEC,
        HedgeInputs(0.25, horizon=10.0, rebalancing="Weekly", n_paths=200, cost_bps=5.0),
    )
    assert r.times[-1] == pytest.approx(ex.CALLABLE.maturity)
    assert float(_rows(r, "Attribution (mean per path)")["Trading costs"]) < 0.0


def test_defaults_with_the_hedge_model() -> None:
    spec = ModelSpec(model=Model.HAZARD_PDE, eta=1.0, recovery=0.4, n_space=300, n_time=200)
    r = simulate_hedge(
        ex.CALLABLE, ex.MARKET, spec, HedgeInputs(0.25, horizon=5.0, n_paths=400, with_default=True)
    )
    assert r.surface_model == "hazard_pde"
    assert "Default" in _rows(r, "Exits")
    with pytest.raises(ValidationError):
        simulate_hedge(ex.CALLABLE, ex.MARKET, SPEC, HedgeInputs(0.25, with_default=True))


def test_real_world_drift_is_reported_and_moves_the_paths() -> None:
    market = ex.MARKET_NO_CREDIT
    base = simulate_hedge(ex.CALLABLE, market, SPEC, HedgeInputs(0.25, n_paths=200))
    bull = simulate_hedge(ex.CALLABLE, market, SPEC, HedgeInputs(0.25, n_paths=200, drift=0.15))
    assert _rows(bull, "Set-up")["Share drift"] == "+15.00%"
    assert "risk-neutral" in _rows(base, "Set-up")["Share drift"]
    assert bull.mtm_bands[1, -1] != pytest.approx(base.mtm_bands[1, -1])
    assert "Volatility scenario" not in dict(base.rows)


def test_implied_vol_shock_shows_as_vega() -> None:
    market = ex.MARKET_NO_CREDIT
    up = simulate_hedge(
        ex.CALLABLE,
        market,
        SPEC,
        HedgeInputs(market.volatility, n_paths=400, vol_shock=0.05, realised_vol_after=0.30),
    )
    scen = _rows(up, "Volatility scenario")
    assert scen["Shock date"] == "0.50 y"
    assert scen["Implied vol shock"].startswith("+5.00 pts")
    assert scen["Realised vol before / after"].endswith("/ 30.00%")
    vega = float(_rows(up, "Attribution (mean per path)")["Vega (implied vol shock)"])
    assert vega > 0.5
    down = simulate_hedge(
        ex.CALLABLE, market, SPEC, HedgeInputs(market.volatility, n_paths=400, vol_shock=-0.05)
    )
    assert float(_rows(down, "Attribution (mean per path)")["Vega (implied vol shock)"]) < -0.5
    late = simulate_hedge(
        ex.CALLABLE, market, SPEC, HedgeInputs(0.25, n_paths=200, vol_shock=0.05, shock_time=2.0)
    )
    assert "none" in _rows(late, "Volatility scenario")["Shock"]
    with pytest.raises(ValidationError):
        simulate_hedge(ex.CALLABLE, market, SPEC, HedgeInputs(0.25, n_paths=2, vol_shock=-1.0))


def test_heston_world_widens_the_flat_vol_hedge() -> None:
    """Stochastic realised vol: the flat-vol Delta hedge leaves a wider P&L."""
    h = HestonParameters(v0=0.0625, kappa=1.5, theta=0.0625, xi=0.8, rho=-0.6)
    market = dataclasses.replace(ex.MARKET_NO_CREDIT, heston=h)
    flat = simulate_hedge(ex.CALLABLE, market, SPEC, HedgeInputs(0.25, n_paths=1000))
    world = simulate_hedge(
        ex.CALLABLE, market, SPEC, HedgeInputs(0.25, n_paths=1000, heston_world=True)
    )
    assert np.std(world.final_pnl) > 1.5 * np.std(flat.final_pnl)
    rows = _rows(world, "Volatility scenario")
    assert rows["κ / ξ / ρ"] == "1.50 / 0.80 / -0.60"
    assert _rows(world, "Set-up")["Pricing vol / realised vol"] == "25.00% / Heston"
    with pytest.raises(ValidationError, match="Heston volatility"):
        simulate_hedge(ex.CALLABLE, ex.MARKET_NO_CREDIT, SPEC, HedgeInputs(0.25, heston_world=True))
    with pytest.raises(ValidationError):
        HedgeInputs(0.25, heston_world=True, realised_vol_after=0.3)


def test_inputs_validation() -> None:
    with pytest.raises(ValidationError):
        HedgeInputs(0.0)
    with pytest.raises(ValidationError):
        HedgeInputs(0.2, rebalancing="Hourly")
    with pytest.raises(ValidationError):
        HedgeInputs(0.2, cost_bps=-1.0)
    with pytest.raises(ValidationError):
        HedgeInputs(0.2, shock_time=0.0)
    with pytest.raises(ValidationError):
        HedgeInputs(0.2, realised_vol_after=0.0)

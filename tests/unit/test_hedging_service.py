"""Back end of the GUI *Hedging* tab."""

import numpy as np
import pytest

from cbresearch import examples as ex
from cbresearch.core.exceptions import ValidationError
from cbresearch.gui.hedging_service import HedgeInputs, simulate_hedge
from cbresearch.gui.service import Model, ModelSpec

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


def test_inputs_validation() -> None:
    with pytest.raises(ValidationError):
        HedgeInputs(0.0)
    with pytest.raises(ValidationError):
        HedgeInputs(0.2, rebalancing="Hourly")
    with pytest.raises(ValidationError):
        HedgeInputs(0.2, cost_bps=-1.0)

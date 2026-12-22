"""Delta hedges compared on paths where the credit moves with the share."""

from dataclasses import replace

import numpy as np
import pytest

from cbresearch.core.exceptions import ValidationError
from cbresearch.examples import AFV_BOND, AFV_MARKET_TF
from cbresearch.hedging import (
    DefaultScenario,
    ValueSurface,
    compare_hedges,
    credit_hedgers,
    delta_hedge,
    hedge_times,
    risk_neutral_drift,
    simulate_paths,
)
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer
from cbresearch.pricing.tsiveriotis_fernandes import TFPDEPricer

WORLD = HazardModel(eta=1.0, recovery=0.4, alpha=-1.2)
N_SPACE, N_TIME = 300, 200


def test_hedge_surface_defaults_to_the_marking_surface() -> None:
    market = replace(AFV_MARKET_TF, spot=70.0)
    mark = ValueSurface.from_pde(AFV_BOND, market, HazardPDEPricer(300, 200, model=WORLD))
    scenario = DefaultScenario.from_model(WORLD, AFV_BOND, market)
    times = hedge_times(0.25, 52)
    paths = simulate_paths(
        70.0,
        times,
        volatility=0.2,
        drift=risk_neutral_drift(market),
        n_paths=200,
        seed=3,
        default=scenario,
    )
    same = delta_hedge(mark, AFV_BOND, market, paths, default=scenario)
    explicit = delta_hedge(mark, AFV_BOND, market, paths, default=scenario, hedge_surface=mark)
    np.testing.assert_array_equal(same.final_pnl, explicit.final_pnl)
    tf = ValueSurface.from_pde(AFV_BOND, market, TFPDEPricer(300, 200))
    other = delta_hedge(mark, AFV_BOND, market, paths, default=scenario, hedge_surface=tf)
    assert other.model_price == same.model_price  # marks unchanged
    assert other.hedge_ratio[0, 0] != same.hedge_ratio[0, 0]
    wrong = ValueSurface.from_pde(AFV_BOND.rolled(0.5), market, TFPDEPricer(300, 200))
    with pytest.raises(ValidationError, match="hedge surface"):
        delta_hedge(mark, AFV_BOND, market, paths, default=scenario, hedge_surface=wrong)


def test_hedgers_labels() -> None:
    hedgers = credit_hedgers(WORLD, (-0.5, -1.2), n_space=N_SPACE, n_time=N_TIME)
    assert list(hedgers) == ["TF", "α = +0.0", "α = -1.2 (world)", "α = -0.5"]


def test_the_world_alpha_hedges_best_out_of_the_money() -> None:
    """Out of the money the spread moves with the share: only the α Delta follows it."""
    market = replace(AFV_MARKET_TF, spot=40.0)
    c = compare_hedges(
        AFV_BOND,
        market,
        WORLD,
        credit_hedgers(WORLD, n_space=N_SPACE, n_time=N_TIME),
        horizon=0.5,
        steps_per_year=100,
        n_paths=2000,
        seed=7,
        n_space=N_SPACE,
        n_time=N_TIME,
    )
    tf, flat, world = c.run("TF"), c.run("α = +0.0"), c.run("α = -1.2 (world)")
    assert c.n_defaults > 20
    for r in c.runs:  # the world is the pricing model: no expected P&L
        assert abs(r.mean) < 3.0 * r.std / np.sqrt(c.n_paths)
    assert world.initial_delta > 5.0 * tf.initial_delta
    assert world.std < 0.9 * min(tf.std, flat.std)
    assert world.std_no_default < 0.5 * min(tf.std_no_default, flat.std_no_default)
    assert world.mean_default > tf.mean_default  # more shares short when the jump hits
    table = c.markdown()
    assert table.count("\n") == 4
    with pytest.raises(KeyError):
        c.run("nope")


def test_compare_validation() -> None:
    with pytest.raises(ValidationError):
        compare_hedges(AFV_BOND, AFV_MARKET_TF, WORLD, {}, n_space=N_SPACE)
    with pytest.raises(ValidationError):
        compare_hedges(AFV_BOND, AFV_MARKET_TF, WORLD, credit_hedgers(WORLD), horizon=6.0)

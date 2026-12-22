"""Joint calibration of volatility and credit in the hedge model."""

import math
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from cbresearch.calibration.joint import (
    HazardParameters,
    black_scholes_call_vols,
    calibrate_hazard_model,
    hazard_call_prices,
    hazard_smile,
)
from cbresearch.calibration.vanilla import european_price
from cbresearch.calibration.vol_surface import VolSlice, VolSurface
from cbresearch.core.exceptions import ValidationError

SPOT, RATE, Y, T = 100.0, 0.04, 0.01, 2.0
STRIKES = np.array([50.0, 65.0, 80.0, 90.0, 100.0, 110.0, 125.0, 150.0, 180.0])


def _surface(params: HazardParameters, maturity: float = T) -> VolSurface:
    """A surface whose only slice is the model's own smile."""
    base = VolSurface(SPOT, RATE, Y, (VolSlice(maturity, 1.0, STRIKES, np.full(9, 0.3)),))
    vols = hazard_smile(params, base, maturity, STRIKES, n_space=200, n_time=60)
    fwd = SPOT * math.exp((RATE - Y) * maturity)
    return VolSurface(SPOT, RATE, Y, (VolSlice(maturity, fwd, STRIKES, vols),))


@pytest.mark.parametrize("p0", [0.0, 0.05])
def test_constant_hazard_calls_are_black_scholes_at_r_plus_p(p0: float) -> None:
    params = HazardParameters(0.3, p0, 0.0, 100.0)
    model = hazard_call_prices(params, SPOT, STRIKES, T, RATE, Y, n_space=400, n_time=200)
    exact = [european_price("call", SPOT, k, T, RATE + p0, Y, 0.3) for k in STRIKES]
    np.testing.assert_allclose(model, exact, atol=0.01)


def test_no_default_gives_a_flat_smile_and_hazard_a_skew() -> None:
    base = VolSurface(SPOT, RATE, Y, (VolSlice(T, 1.0, STRIKES, np.full(9, 0.3)),))
    flat = hazard_smile(HazardParameters(0.3, 0.0, 0.0, 100.0), base, T, STRIKES)
    np.testing.assert_allclose(flat, 0.3, atol=2e-3)
    skew = hazard_smile(HazardParameters(0.3, 0.03, -1.5, 100.0), base, T, STRIKES)
    assert np.all(np.diff(skew) < 0.0)  # default risk lifts the low strikes
    assert skew[0] > 0.3 + 0.05


def test_black_scholes_inversion() -> None:
    vols = np.array([0.15, 0.3, 0.6])
    k = np.array([80.0, 100.0, 130.0])
    prices = [european_price("call", SPOT, x, T, RATE, Y, v) for x, v in zip(k, vols, strict=True)]
    np.testing.assert_allclose(black_scholes_call_vols(np.array(prices), SPOT, k, T, RATE, Y), vols)
    out = black_scholes_call_vols(np.array([200.0]), SPOT, np.array([100.0]), T, RATE, Y)
    assert np.isnan(out[0])  # above the share price: unreachable


def test_calibration_recovers_the_parameters_from_the_smile() -> None:
    truth = HazardParameters(0.30, 0.04, -1.5, 100.0)
    surface = _surface(truth)
    # options alone (credit weight 0): the smile identifies σ and p0
    fit = calibrate_hazard_model(surface, 0.01, 100.0, recovery=0.4, credit_weight=0.0)
    assert fit.params.sigma == pytest.approx(0.30, abs=0.005)
    assert fit.params.hazard == pytest.approx(0.04, abs=0.008)
    assert fit.params.alpha == pytest.approx(-1.5, abs=0.5)
    assert fit.rmse < 0.002
    assert fit.rmse < fit.flat_rmse
    assert fit.implied_spread == pytest.approx(fit.params.hazard * 0.6)
    model = fit.hazard_model()
    assert (model.eta, model.recovery, model.hazard) == (1.0, 0.4, fit.params.hazard)
    # a heavy credit weight pins the spread instead
    pinned = calibrate_hazard_model(surface, 0.01, 100.0, recovery=0.4, credit_weight=20.0)
    assert pinned.implied_spread == pytest.approx(0.01, abs=0.001)
    assert pinned.rmse > fit.rmse
    # α can be held fixed
    const = calibrate_hazard_model(surface, 0.01, 100.0, credit_weight=0.0, fix_alpha=0.0)
    assert const.params.alpha == 0.0


def test_alpha_prior_and_fixed_alpha() -> None:
    truth = HazardParameters(0.30, 0.04, -1.5, 100.0)
    surface = _surface(truth)
    free = calibrate_hazard_model(surface, 0.024, 100.0, recovery=0.4)
    assert free.alpha_prior is None
    assert not free.alpha_fixed
    # the smile pins α weakly even when exact: the prior moves it at little cost
    soft = calibrate_hazard_model(surface, 0.024, 100.0, recovery=0.4, alpha_prior=-0.5)
    assert free.params.alpha < soft.params.alpha < -0.5
    assert soft.rmse < 0.003
    assert (soft.alpha_prior, soft.alpha_weight) == (-0.5, 0.2)
    # a heavy weight pins it to the prior, at a cost on the smile
    hard = calibrate_hazard_model(
        surface, 0.024, 100.0, recovery=0.4, alpha_prior=-0.5, alpha_weight=100.0
    )
    assert hard.params.alpha == pytest.approx(-0.5, abs=0.05)
    assert hard.rmse > soft.rmse
    # a fixed α ignores the prior
    fixed = calibrate_hazard_model(surface, 0.024, 100.0, fix_alpha=-1.0, alpha_prior=-0.5)
    assert fixed.params.alpha == -1.0
    assert fixed.alpha_fixed
    assert fixed.alpha_prior is None
    with pytest.raises(ValidationError):
        calibrate_hazard_model(surface, 0.024, 100.0, alpha_prior=-1.0, alpha_weight=-1.0)


def test_validation() -> None:
    surface = _surface(HazardParameters(0.3, 0.02, -1.0, 100.0))
    with pytest.raises(ValidationError):
        calibrate_hazard_model(surface, 0.01, 100.0, maturities=[5.0])
    with pytest.raises(ValidationError):
        calibrate_hazard_model(surface, 0.01, 100.0, recovery=1.0)
    with pytest.raises(ValidationError):
        hazard_call_prices(HazardParameters(0.3, 0.0, 0.0, 100.0), SPOT, [], T, RATE, Y)
    with pytest.raises(ValidationError):
        HazardParameters(0.0, 0.0, 0.0, 100.0)


def test_joint_calibration_of_a_saved_snapshot() -> None:
    from cbresearch.gui.library_service import calibrate, joint_calibration, joint_rows
    from cbresearch.gui.library_service import saved_snapshots as saved
    from cbresearch.instruments.library import load_terms
    from cbresearch.market.yahoo import MarketSnapshot

    files = saved("AMZN_0.75_2030")
    if not files:
        pytest.skip("no saved snapshot")
    snap = MarketSnapshot.load(files[0])
    if calibrate(snap).surface is None:
        pytest.skip("no calibrated surface in this snapshot")
    terms = load_terms("AMZN_0.75_2030")
    fit = joint_calibration(snap, terms, 0.4, snap.credit_spread)
    assert fit.anchored.rmse < fit.anchored.flat_rmse
    assert abs(fit.anchored.implied_spread - snap.credit_spread) < 0.005
    assert fit.equity_only.credit_weight == 0.0
    rows = dict(joint_rows(fit))
    assert "vol pts" in rows["Smile error (RMS)"]
    assert rows["α source"].startswith("smile, pulled towards -1.00")
    assert fit.free is not None
    assert "α free (no prior): α, smile error" in rows
    assert date.fromisoformat(snap.as_of)
    # a desk α in the term sheet is kept, and fitted only σ and p0
    desk = replace(terms, raw={**terms.raw, "credit_model": {"alpha": -1.3}})
    assert desk.desk_alpha == -1.3
    held = joint_calibration(snap, desk, 0.4, snap.credit_spread, with_free=False)
    assert held.anchored.params.alpha == held.equity_only.params.alpha == -1.3
    assert held.free is None
    assert dict(joint_rows(held))["α source"].startswith("desk value")
    assert terms.desk_alpha is None

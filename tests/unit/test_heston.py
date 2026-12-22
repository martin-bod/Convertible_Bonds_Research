"""Heston model: European prices, calibration, Monte Carlo and GUI wiring."""

import dataclasses
import math

import numpy as np
import pytest

from cbresearch import examples as ex
from cbresearch.calibration.heston import (
    calibrate_heston,
    characteristic_function,
    heston_call_prices,
    heston_smile,
)
from cbresearch.calibration.vanilla import european_price
from cbresearch.calibration.vol_surface import VolSlice, VolSurface
from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market import HestonParameters, MarketData
from cbresearch.pricing.monte_carlo import MonteCarloPricer
from cbresearch.risk import BumpSizes, heston_greeks

STRIKES = np.array([50.0, 70.0, 85.0, 100.0, 115.0, 130.0, 160.0, 200.0])
TRUTH = HestonParameters(0.09, 2.0, 0.06, 0.8, -0.6)


def test_parameters() -> None:
    assert not TRUTH.feller
    assert HestonParameters(0.04, 2.0, 0.04, 0.3, -0.5).feller
    assert TRUTH.average_variance(1e-6) == pytest.approx(0.09, rel=1e-5)
    assert TRUTH.average_variance(1e4) == pytest.approx(0.06, rel=1e-3)
    up = TRUTH.shifted(0.05)
    assert math.sqrt(up.v0) == pytest.approx(0.35)
    assert math.sqrt(up.theta) == pytest.approx(math.sqrt(0.06) + 0.05)
    assert (up.kappa, up.xi, up.rho) == (2.0, 0.8, -0.6)
    assert TRUTH.shifted(0.0) is TRUTH
    b = TRUTH.bumped(sqrt_v0=0.01, sqrt_theta=-0.01, xi=0.1, rho=0.05)
    assert math.sqrt(b.v0) == pytest.approx(0.31)
    assert math.sqrt(b.theta) == pytest.approx(math.sqrt(0.06) - 0.01)
    assert b.kappa == 2.0
    assert b.xi == pytest.approx(0.9)
    assert b.rho == pytest.approx(-0.55)
    assert TRUTH.bumped() == TRUTH
    with pytest.raises(ValidationError):
        TRUTH.bumped(sqrt_v0=-0.3)
    with pytest.raises(ValidationError):
        TRUTH.bumped(rho=-0.4)
    with pytest.raises(ValidationError):
        HestonParameters(0.04, 1.0, 0.04, 0.5, -1.0)
    with pytest.raises(ValidationError):
        MarketData(
            spot=100.0,
            volatility=0.2,
            rate=0.0,
            heston=TRUTH,
            local_vol=object(),  # type: ignore[arg-type]
        )


def test_characteristic_function_is_a_martingale() -> None:
    # E[e^X] = E[S_T/F] = 1 and psi(0) = 1
    assert abs(characteristic_function(TRUTH, -1j, 2.0) - 1.0) < 1e-12
    assert abs(characteristic_function(TRUTH, 0.0, 2.0) - 1.0) < 1e-12


@pytest.mark.parametrize("maturity", [0.1, 1.0, 5.0])
def test_tiny_vol_of_vol_gives_black_scholes_at_the_average_variance(maturity: float) -> None:
    p = HestonParameters(0.09, 2.0, 0.04, 1e-4, -0.5)
    vol = math.sqrt(p.average_variance(maturity))
    exact = [european_price("call", 100.0, k, maturity, 0.03, 0.01, vol) for k in STRIKES]
    model = heston_call_prices(p, 100.0, STRIKES, maturity, 0.03, 0.01)
    np.testing.assert_allclose(model, exact, atol=2e-3)


def test_negative_correlation_gives_a_downward_skew() -> None:
    base = VolSurface(100.0, 0.03, 0.01, (VolSlice(1.0, 1.0, STRIKES, np.full(8, 0.3)),))
    vols = heston_smile(TRUTH, base, 1.0, STRIKES)
    assert vols[0] > vols[3] > vols[-1]
    with pytest.raises(ValidationError):
        heston_call_prices(TRUTH, 100.0, [], 1.0, 0.03, 0.01)


def test_calibration_recovers_the_parameters() -> None:
    slices = []
    for t in (0.25, 1.0, 2.0):
        base = VolSurface(100.0, 0.03, 0.01, (VolSlice(t, 1.0, STRIKES, np.full(8, 0.3)),))
        fwd = 100.0 * math.exp(0.02 * t)
        slices.append(VolSlice(t, fwd, STRIKES, heston_smile(TRUTH, base, t, STRIKES)))
    surface = VolSurface(100.0, 0.03, 0.01, tuple(slices))
    fit = calibrate_heston(surface)
    assert fit.rmse < 1e-3
    p = fit.params
    assert p.v0 == pytest.approx(0.09, rel=0.05)
    assert p.theta == pytest.approx(0.06, rel=0.15)
    assert p.rho == pytest.approx(-0.6, abs=0.05)
    assert len(fit.slice_rmse) == 3
    with pytest.raises(ValidationError):
        calibrate_heston(surface, maturities=[7.0])


def test_constant_hazard_calls_are_heston_at_r_plus_p() -> None:
    """With a jump to zero at constant intensity, C = Heston call at the rate r + p."""
    base = VolSurface(100.0, 0.03, 0.01, (VolSlice(1.0, 1.0, STRIKES, np.full(8, 0.3)),))
    p = 0.05
    with_default = heston_smile(TRUTH, base, 1.0, STRIKES, hazard=p)
    calls = heston_call_prices(TRUTH, 100.0, STRIKES, 1.0, 0.03 + p, 0.01)
    from cbresearch.calibration.joint import black_scholes_call_vols

    np.testing.assert_allclose(
        with_default, black_scholes_call_vols(calls, 100.0, STRIKES, 1.0, 0.03, 0.01)
    )
    assert with_default[0] > heston_smile(TRUTH, base, 1.0, STRIKES)[0]  # puts pay on default


def test_heston_and_default_calibrated_together() -> None:
    p_true = 0.04
    slices = []
    for t in (0.25, 1.0, 2.0):
        base = VolSurface(100.0, 0.03, 0.01, (VolSlice(t, 1.0, STRIKES, np.full(8, 0.3)),))
        fwd = 100.0 * math.exp(0.02 * t)
        slices.append(VolSlice(t, fwd, STRIKES, heston_smile(TRUTH, base, t, STRIKES, p_true)))
    surface = VolSurface(100.0, 0.03, 0.01, tuple(slices))
    # anchored to the true spread: the hazard and the Heston parameters come back
    fit = calibrate_heston(surface, credit_spread=p_true * 0.6, recovery=0.4)
    assert fit.hazard == pytest.approx(p_true, abs=0.004)
    assert fit.implied_spread == pytest.approx(0.024, abs=0.003)
    assert fit.params.rho == pytest.approx(-0.6, abs=0.08)
    assert fit.rmse < 2e-3
    # a pure Heston fit of the same smile lets the skew absorb the default
    pure = calibrate_heston(surface)
    assert pure.hazard == 0.0
    assert pure.market_spread is None
    assert pure.params.rho < fit.params.rho
    with pytest.raises(ValidationError):
        calibrate_heston(surface, credit_spread=0.01, recovery=1.0)


def test_monte_carlo_under_heston_matches_the_closed_form() -> None:
    """A European zero-coupon convertible is a bond plus κ calls."""
    bond = ex.ZERO_COUPON_EUROPEAN
    market = dataclasses.replace(ex.MARKET_NO_CREDIT, heston=TRUTH)
    mc = MonteCarloPricer(n_paths=20_000, soft_call_days=None, coco_days=None)
    res = mc.price(bond, market)
    k = bond.conversion_ratio
    call = heston_call_prices(
        TRUTH, market.spot, [bond.face / k], bond.maturity, market.rate, market.equity_yield
    )[0]
    exact = bond.face * math.exp(-market.rate * bond.maturity) + k * call
    assert res.diagnostics["heston"] is True
    assert abs(res.price - exact) < 4.0 * float(res.diagnostics["stderr"]) + 0.05
    # a Vega bump moves the Heston volatility level
    assert market.bumped(volatility=0.01).heston == TRUTH.shifted(0.01)


@dataclasses.dataclass(frozen=True)
class _Price:
    price: float


@dataclasses.dataclass(frozen=True)
class _ClosedFormPricer:
    """A zero-coupon European convertible in closed form: ``F e^{−rT} + κ C_Heston``."""

    def price(self, bond: ConvertibleBond | None, market: MarketData) -> _Price:
        b = ex.ZERO_COUPON_EUROPEAN
        assert market.heston is not None
        k, T = b.conversion_ratio, b.maturity
        call = heston_call_prices(
            market.heston, market.spot, [b.face / k], T, market.rate, market.equity_yield
        )[0]
        risky = market.rate + market.credit_spread
        return _Price(b.face * math.exp(-risky * T) + k * call)


def _exact_sensitivities(market: MarketData) -> dict[str, float]:
    """Fine central differences of the closed form, per 0.01 of each parameter."""
    pricer, bond, h = _ClosedFormPricer(), ex.ZERO_COUPON_EUROPEAN, 1e-4
    hes = market.heston
    assert hes is not None
    out = {}
    for name in ("sqrt_v0", "sqrt_theta", "rho", "xi"):
        hi = pricer.price(bond, dataclasses.replace(market, heston=hes.bumped(**{name: h})))
        lo = pricer.price(bond, dataclasses.replace(market, heston=hes.bumped(**{name: -h})))
        out[name] = (hi.price - lo.price) / (2.0 * h) * 0.01
    ds = 1e-3 * market.spot
    up = pricer.price(bond, market.bumped(spot=ds)).price
    dn = pricer.price(bond, market.bumped(spot=-ds)).price
    out["delta"] = (up - dn) / (2.0 * ds)
    dv = out["sqrt_v0"] / 0.01 / (2.0 * math.sqrt(hes.v0))
    out["delta_mv"] = out["delta"] + hes.rho * hes.xi / market.spot * dv
    return out


def test_heston_greeks_units_and_minimum_variance_delta() -> None:
    market = dataclasses.replace(ex.MARKET_NO_CREDIT, heston=TRUTH)
    small = BumpSizes(spot=1e-3, vol=1e-3, correlation=1e-3, vol_of_vol=1e-3)
    g = heston_greeks(_ClosedFormPricer(), ex.ZERO_COUPON_EUROPEAN, market, small)
    exact = _exact_sensitivities(market)
    h = g.heston
    assert h is not None
    assert h.vega_v0 == pytest.approx(exact["sqrt_v0"], rel=1e-4)
    assert h.vega_theta == pytest.approx(exact["sqrt_theta"], rel=1e-4)
    assert h.correlation == pytest.approx(exact["rho"], rel=1e-3)
    assert h.vol_of_vol == pytest.approx(exact["xi"], rel=1e-3)
    assert g.delta == pytest.approx(exact["delta"], rel=1e-5)
    assert h.delta_mv == pytest.approx(exact["delta_mv"], rel=1e-5)
    assert g.vega == pytest.approx(h.vega_v0 + h.vega_theta)
    # the parallel Vega matches a bump of √v0 and √θ together
    up = _ClosedFormPricer().price(None, market.bumped(volatility=1e-3)).price
    dn = _ClosedFormPricer().price(None, market.bumped(volatility=-1e-3)).price
    assert g.vega == pytest.approx((up - dn) / 2e-3 * 0.01, rel=1e-3)
    # ρ < 0 and a positive short Vega: the hedge holds fewer shares
    assert h.delta_mv < g.delta
    # zero spread: one-sided credit bump (the hazard models refuse a negative spread)
    b, r = ex.ZERO_COUPON_EUROPEAN, market.rate
    floor_rho = -b.maturity * b.face * math.exp(-r * b.maturity) * 1e-4
    assert g.credit_rho == pytest.approx(floor_rho, rel=1e-3)
    with pytest.raises(ValidationError, match="heston"):
        heston_greeks(_ClosedFormPricer(), ex.ZERO_COUPON_EUROPEAN, ex.MARKET_NO_CREDIT)


@pytest.mark.slow
def test_monte_carlo_heston_greeks_match_the_closed_form() -> None:
    market = dataclasses.replace(ex.MARKET_NO_CREDIT, heston=TRUTH)
    mc = MonteCarloPricer(n_paths=20_000, soft_call_days=None, coco_days=None)
    g = heston_greeks(mc, ex.ZERO_COUPON_EUROPEAN, market, BumpSizes(spot=0.02, vol=0.02))
    exact = _exact_sensitivities(market)
    h = g.heston
    assert h is not None
    assert g.delta == pytest.approx(exact["delta"], abs=0.02)
    assert h.delta_mv == pytest.approx(exact["delta_mv"], abs=0.02)
    assert h.vega_v0 == pytest.approx(exact["sqrt_v0"], rel=0.1)
    assert h.vega_theta == pytest.approx(exact["sqrt_theta"], rel=0.1)
    assert h.vol_of_vol == pytest.approx(exact["xi"], abs=0.01)
    assert h.correlation == pytest.approx(exact["rho"], abs=0.01)


def test_heston_mode_of_the_library_gui() -> None:
    from cbresearch.gui.library_service import (
        VOL_CHOICES,
        calibrate,
        heston_market,
        heston_rows,
        market_inputs,
        saved_snapshots,
        uses_heston,
    )
    from cbresearch.instruments.library import load_terms
    from cbresearch.market.yahoo import MarketSnapshot

    files = saved_snapshots("AMZN_0.75_2030")
    if not files:
        pytest.skip("no saved snapshot")
    snap = MarketSnapshot.load(files[0])
    if calibrate(snap).surface is None:
        pytest.skip("no calibrated surface in this snapshot")
    terms = load_terms("AMZN_0.75_2030")
    label = next(k for k, v in VOL_CHOICES.items() if v == "heston")
    assert uses_heston(snap, label)
    assert not uses_heston(None, label)
    form = market_inputs(snap, terms, "heston").to_market()
    market = heston_market(form, snap, terms)
    assert market.heston is not None
    bumped = heston_market(
        dataclasses.replace(form, volatility=form.volatility + 0.02), snap, terms
    )
    assert bumped.heston is not None
    assert math.sqrt(bumped.heston.v0) == pytest.approx(math.sqrt(market.heston.v0) + 0.02)
    rows = dict(heston_rows(snap))
    assert "vol pts" in rows["Heston fit (RMS, all expiries)"]

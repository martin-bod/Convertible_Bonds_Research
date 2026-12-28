"""Calibration: vanilla prices, put-call parity carry, volatility surface, implied inputs."""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cbresearch import examples as ex
from cbresearch.calibration import (
    VolSlice,
    VolSurface,
    american_price,
    convertible_horizon,
    convertible_volatility,
    european_parity_yield,
    european_price,
    implied_carry,
    implied_credit_spread,
    implied_hazard,
    implied_vol,
    implied_volatility,
    solve_bracket,
)
from cbresearch.calibration.vanilla import OptionKind
from cbresearch.core.exceptions import ValidationError
from cbresearch.gui.library_service import calibrate, market_inputs
from cbresearch.instruments.library import load_terms
from cbresearch.market.yahoo import MarketSnapshot, OptionQuote, pick_expiries
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer
from cbresearch.pricing.tsiveriotis_fernandes import TFPDEPricer

S, R, Y = 100.0, 0.045, 0.012
STRIKES = range(70, 141, 10)


def _skew(k: float) -> float:
    return 0.30 - 0.15 * math.log(k / S)


def _book(t: float, kind: OptionKind, n_steps: int = 100) -> dict[float, float]:
    return {
        float(k): american_price(kind, S, k, t, R, Y, _skew(k), n_steps=n_steps) for k in STRIKES
    }


# ------------------------------------------------------------------ vanilla


def test_american_tree_limits() -> None:
    # no dividend: the American call is European
    am = american_price("call", 100.0, 110.0, 2.0, 0.05, 0.0, 0.25, n_steps=400)
    assert am == pytest.approx(european_price("call", 100.0, 110.0, 2.0, 0.05, 0.0, 0.25), abs=0.01)
    # early exercise premium of the put
    am_put = american_price("put", 100.0, 110.0, 2.0, 0.05, 0.0, 0.25)
    assert am_put > european_price("put", 100.0, 110.0, 2.0, 0.05, 0.0, 0.25) + 0.3
    # tiny volatility stays a valid tree (drift-centred CRR)
    assert american_price("call", 100.0, 90.0, 1.0, 0.05, 0.0, 1e-3) > 10.0


@pytest.mark.parametrize("american", [True, False])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_implied_vol_round_trip(kind: OptionKind, american: bool) -> None:
    if american:
        price = american_price(kind, S, 95.0, 1.5, R, Y, 0.37)
    else:
        price = european_price(kind, S, 95.0, 1.5, R, Y, 0.37)
    vol = implied_vol(kind, price, S, 95.0, 1.5, R, Y, american=american)
    assert vol == pytest.approx(0.37, abs=1e-6)
    with pytest.raises(ValidationError):
        implied_vol(kind, 1e6, S, 95.0, 1.5, R, Y, american=american)


# ------------------------------------------------------------------ carry


def test_european_parity_is_exact() -> None:
    c = european_price("call", S, 105.0, 2.0, R, Y, 0.3)
    p = european_price("put", S, 105.0, 2.0, R, Y, 0.3)
    assert european_parity_yield(c, p, S, 105.0, 2.0, R) == pytest.approx(Y, abs=1e-12)


def test_american_parity_recovers_the_yield_where_european_is_biased() -> None:
    calls, puts = _book(1.5, "call"), _book(1.5, "put")
    carry = implied_carry(calls, puts, S, 1.5, R, n_steps=100)
    assert carry.equity_yield == pytest.approx(Y, abs=2e-5)
    assert carry.dispersion < 1e-4
    assert carry.forward == pytest.approx(S * math.exp((R - Y) * 1.5))
    assert carry.borrow_cost(0.01) == pytest.approx(Y - 0.01, abs=2e-5)
    biased = implied_carry(calls, puts, S, 1.5, R, american=False)
    assert biased.equity_yield - Y > 0.002  # early exercise read as carry
    with pytest.raises(ValidationError):
        implied_carry(calls, {}, S, 1.5, R)


# ------------------------------------------------------------------ surface


def test_surface_reproduces_the_skew_of_american_quotes() -> None:
    quotes = {t: (_book(t, "call"), _book(t, "put")) for t in (0.5, 1.5)}
    surf = VolSurface.from_quotes(quotes, S, R, Y, n_steps=100)
    assert surf.maturities == (0.5, 1.5)
    for k in (80.0, 100.0, 120.0):
        assert surf.vol(k, 1.5) == pytest.approx(_skew(k), abs=2e-3)
    assert surf.calendar_violations() == []


def test_deep_in_the_money_quotes_do_not_stand_in_for_missing_otm_ones() -> None:
    """As Amazon at 2 months: no call quote far above the forward, and the put there
    quoted well above its value. That strike is skipped, not read from the put; near
    the forward the in-the-money option still stands in for a missing quote."""
    t = 0.5
    calls, puts = _book(t, "call"), _book(t, "put")
    fwd = S * math.exp((R - Y) * t)
    deep, near = 140.0, 100.0
    assert math.log(deep / fwd) > 0.05
    assert 0.0 < math.log(fwd / near) < 0.05
    del calls[deep]
    puts[deep] += 15.0  # stale, wide quote
    del puts[near]  # out-of-the-money put missing near the forward: the call stands in
    surf = VolSurface.from_quotes({t: (calls, puts)}, S, R, Y, n_steps=100)
    vols = dict(zip(surf.slices[0].strikes.tolist(), surf.slices[0].vols.tolist(), strict=True))
    assert deep not in vols
    assert vols[near] == pytest.approx(_skew(near), abs=2e-3)
    assert max(vols.values()) < 0.40


def test_surface_interpolation_and_extrapolation() -> None:
    k = np.array([80.0, 100.0, 120.0])
    a = VolSlice(0.5, 100.0, k, np.array([0.30, 0.25, 0.22]))
    b = VolSlice(2.0, 100.0, k, np.array([0.28, 0.24, 0.22]))
    surf = VolSurface(100.0, 0.0, 0.0, (a, b))  # zero carry: forward = spot
    # total variance linear in T at fixed moneyness
    w = surf.total_variance(100.0, 1.25)
    assert w == pytest.approx(0.5 * (0.25**2 * 0.5 + 0.24**2 * 2.0))
    # flat volatility outside the expiries, flat in strike outside the quotes
    assert surf.vol(100.0, 0.1) == pytest.approx(0.25)
    assert surf.vol(100.0, 5.0) == pytest.approx(0.24)
    assert surf.vol(500.0, 2.0) == pytest.approx(0.22)
    assert surf.atm_vol(2.0) == pytest.approx(0.24)
    bad = VolSurface(100.0, 0.0, 0.0, (a, replace(b, vols=np.array([0.10, 0.10, 0.10]))))
    assert bad.calendar_violations()
    with pytest.raises(ValidationError):
        VolSurface(100.0, 0.0, 0.0, (b, a))


def test_convertible_horizon_and_volatility() -> None:
    assert convertible_horizon(ex.CALLABLE_PUTABLE) == pytest.approx(3.0)
    assert convertible_horizon(ex.CALLABLE) == pytest.approx(5.0)
    k = np.array([80.0, 100.0, 120.0])
    surf = VolSurface(100.0, 0.0, 0.0, (VolSlice(1.0, 100.0, k, np.array([0.3, 0.2, 0.1])),))
    assert convertible_volatility(surf, ex.CALLABLE) == pytest.approx(0.2)  # conversion price 100


# ------------------------------------------------------------------ implied inputs

PDE = TFPDEPricer(n_space=300, n_time=200)


def test_implied_volatility_and_spread_round_trip() -> None:
    target = PDE.price(ex.CALLABLE, replace(ex.MARKET, volatility=0.33)).clean_price
    vol = implied_volatility(PDE, ex.CALLABLE, ex.MARKET, target)
    assert vol == pytest.approx(0.33, abs=1e-5)
    target = PDE.price(ex.CALLABLE, replace(ex.MARKET, credit_spread=0.05)).price
    spread = implied_credit_spread(PDE, ex.CALLABLE, ex.MARKET, target, clean=False)
    assert spread == pytest.approx(0.05, abs=1e-6)
    # a price below the bond floor has no implied volatility
    assert implied_volatility(PDE, ex.CALLABLE, ex.MARKET, 10.0) is None


def test_implied_hazard_round_trip() -> None:
    pricer = HazardPDEPricer(n_space=300, n_time=200, model=HazardModel(eta=0.5, recovery=0.4))
    p_model = replace(pricer, model=replace(pricer.model, hazard=0.04))
    target = p_model.price(ex.CALLABLE, ex.MARKET).clean_price
    assert implied_hazard(pricer, ex.CALLABLE, ex.MARKET, target) == pytest.approx(0.04, abs=1e-6)


def test_solve_bracket_edges() -> None:
    assert solve_bracket(lambda x: x - 1.0, 1.0, 2.0) == 1.0
    assert solve_bracket(lambda x: x - 2.0, 1.0, 2.0) == 2.0
    assert solve_bracket(lambda x: x + 5.0, 1.0, 2.0) is None


# ------------------------------------------------------------------ snapshots


def _quotes(expiry: str, t: float, kind: OptionKind) -> list[OptionQuote]:
    book = _book(t, kind)
    return [OptionQuote(expiry, k, v - 0.05, v + 0.05, _skew(k)) for k, v in book.items()]


def _snapshot() -> MarketSnapshot:
    # 2026-12-11 + 182 and 547 days: 0.4986 and 1.4986 years (ACT/365F)
    return MarketSnapshot(
        ticker="TEST",
        as_of="2026-12-11",
        spot=S,
        dividend_yield=0.004,
        historical_vol=0.28,
        treasury_yields={"^FVX": 4.6},
        rate=R,
        rating="A",
        credit_spread=0.01,
        credit_source="test",
        option_expiry="2028-06-10",
        options=_quotes("2027-06-11", 182 / 365, "call") + _quotes("2028-06-10", 547 / 365, "call"),
        puts=_quotes("2027-06-11", 182 / 365, "put") + _quotes("2028-06-10", 547 / 365, "put"),
    )


def test_snapshot_calibration_and_round_trip(tmp_path: Path) -> None:
    snap = _snapshot()
    assert list(snap.quotes_by_expiry()) == pytest.approx([182 / 365, 547 / 365])
    carry = snap.implied_carry()
    assert carry is not None
    assert carry.maturity == pytest.approx(547 / 365)
    assert carry.equity_yield == pytest.approx(Y, abs=5e-4)
    assert snap.implied_borrow_cost(carry) == pytest.approx(Y - 0.004, abs=5e-4)
    surf = snap.vol_surface(carry)
    assert surf.vol(110.0, 547 / 365) == pytest.approx(_skew(110.0), abs=3e-3)
    assert snap.volatility("surface", 110.0, 547 / 365) == pytest.approx(surf.vol(110.0, 547 / 365))
    # the single-expiry choices use the longest expiry only
    assert snap.implied_vol_at(110.0) == pytest.approx(_skew(110.0))
    loaded = MarketSnapshot.load(snap.save(tmp_path / "s.json"))
    assert loaded == snap
    raw = json.loads((tmp_path / "s.json").read_text())
    del raw["puts"]  # file saved before puts were kept
    (tmp_path / "old.json").write_text(json.dumps(raw))
    old = MarketSnapshot.load(tmp_path / "old.json")
    assert old.puts == []
    assert old.implied_carry() is None
    assert old.implied_borrow_cost() is None


def test_negative_parity_carry_is_not_a_borrow_cost() -> None:
    snap = replace(_snapshot(), dividend_yield=0.05)
    assert snap.implied_borrow_cost() == 0.0


def test_gui_service_uses_the_calibration() -> None:
    snap = _snapshot()
    terms = load_terms("AMZN_0.75_2030")
    cal = calibrate(snap)
    assert calibrate(snap) is cal  # cached
    assert cal.borrow_cost == pytest.approx(Y - 0.004, abs=5e-4)
    m = market_inputs(snap, terms, "surface")
    assert cal.surface is not None
    horizon = convertible_horizon(terms.to_bond(snap.valuation_date))
    assert m.volatility == pytest.approx(cal.surface.vol(terms.conversion_price, horizon))
    assert m.borrow_cost == cal.borrow_cost


def test_pick_expiries_keeps_the_last() -> None:
    days = [f"2027-{m:02d}-15" for m in range(1, 13)]
    picked = pick_expiries(days, 4)
    assert len(picked) == 4
    assert picked[-1] == days[-1]
    assert picked[0] == days[0]
    assert pick_expiries(days[:3], 4) == days[:3]

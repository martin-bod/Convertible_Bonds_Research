"""Discrete dividends: schedule, jump condition, projection, dividend protection."""

import math
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from cbresearch import examples as ex
from cbresearch.core.exceptions import ValidationError
from cbresearch.gui.library_service import (
    discrete_dividends,
    market_inputs,
    uses_discrete_dividends,
)
from cbresearch.instruments.library import load_terms
from cbresearch.market.dividends import (
    CashDividend,
    DividendSchedule,
    escrowed_spot,
    ex_dividend_values,
)
from cbresearch.market.market_data import MarketData
from cbresearch.market.yahoo import MarketSnapshot
from cbresearch.pricing.time_grid import event_aligned_times

SCHED = DividendSchedule.from_pairs([(1.5, 2.0), (0.5, 1.0), (2.5, 0.0)])


def test_schedule_is_sorted_and_drops_zero_amounts() -> None:
    assert SCHED.times == (0.5, 1.5)
    assert SCHED.amounts == (1.0, 2.0)
    assert len(SCHED) == 2


def test_schedule_validation() -> None:
    with pytest.raises(ValidationError):
        DividendSchedule((CashDividend(1.0, 1.0), CashDividend(0.5, 1.0)))
    with pytest.raises(ValidationError):
        CashDividend(1.0, -0.1)


def test_schedule_windows_and_values() -> None:
    assert SCHED.within(0.5, 2.0).times == (1.5,)  # start excluded, end included
    assert SCHED.amount_at(1.5) == 2.0
    assert SCHED.amount_at(1.0) == 0.0
    pv = SCHED.present_value(0.05)
    assert pv == pytest.approx(math.exp(-0.025) + 2.0 * math.exp(-0.075))
    assert SCHED.present_value(0.05, 1.0) == pytest.approx(2.0 * math.exp(-0.025))
    assert SCHED.rolled(1.0).times == (0.5,)
    assert SCHED.capped(1.5).amounts == (1.0, 1.5)
    assert SCHED.scaled(2.0).amounts == (2.0, 4.0)
    assert SCHED.annual_yield(100.0) == pytest.approx(math.log1p(0.01))


def test_regular_schedule() -> None:
    q = DividendSchedule.regular(0.5, 0.25, 4, 2.0)
    assert q.times == pytest.approx((0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0))


def test_jump_condition_interpolates_at_s_minus_d() -> None:
    spots = np.array([10.0, 20.0, 30.0, 40.0])
    values = spots**2
    got = ex_dividend_values(spots, values, 5.0)
    # S - D = 5 (below the grid: first value), 15, 25, 35 (linear interpolation)
    np.testing.assert_allclose(got, [100.0, 250.0, 650.0, 1250.0])
    assert ex_dividend_values(spots, values, 0.0) is values


def test_escrowed_spot() -> None:
    assert escrowed_spot(100.0, SCHED, 0.0, 1.0) == pytest.approx(99.0)
    with pytest.raises(ValidationError):
        escrowed_spot(2.0, SCHED, 0.0, 5.0)


def test_market_keeps_dividends_and_bumps() -> None:
    m = MarketData(100.0, 0.2, 0.03, dividends=SCHED)
    assert m.bumped(spot=1.0).dividends == SCHED
    assert m.dividends_before(1.5).times == (0.5,)  # ex-date at the horizon excluded
    assert MarketData(100.0, 0.2, 0.03).dividends == DividendSchedule()


def test_ex_dates_are_on_the_pde_grid() -> None:
    times = event_aligned_times(ex.ZERO_COUPON_AMERICAN, 50, (0.333, 2.71828))
    for t in (0.333, 2.71828):
        assert np.min(np.abs(times - t)) < 1e-12


# ------------------------------------------------------------- dividend protection


def test_priced_dividends_follow_the_protection() -> None:
    amzn = load_terms("AMZN_0.75_2030")  # full protection
    assert len(amzn.priced_dividends(SCHED, 100.0)) == 0
    dg = load_terms("DG_0.70_2030")  # unknown: every dividend is priced
    assert dg.priced_dividends(SCHED, 100.0) == SCHED
    raw = dict(dg.raw, dividend_protection={"type": "threshold", "threshold_amount": 1.2})
    assert replace(dg, raw=raw).priced_dividends(SCHED, 100.0).amounts == (1.0, 1.2)
    raw = dict(dg.raw, dividend_protection={"type": "threshold", "threshold_yield": 0.01})
    # one payment in the first year: the whole yearly threshold, 1% of 100
    assert replace(dg, raw=raw).priced_dividends(SCHED, 100.0).amounts == (1.0, 1.0)


# --------------------------------------------------------------------- snapshot


def _snapshot(history: list[tuple[str, float]]) -> MarketSnapshot:
    return MarketSnapshot(
        ticker="DG.PA",
        as_of="2026-12-11",
        spot=120.0,
        dividend_yield=math.log1p(4.75 / 120.0),
        historical_vol=0.2,
        treasury_yields={},
        rate=0.025,
        rating="A",
        credit_spread=0.008,
        credit_source="test",
        option_expiry=None,
        currency="EUR",
        dividend_history=history,
    )


HISTORY = [("2025-04-23", 3.70), ("2025-10-15", 1.05), ("2026-04-22", 3.70), ("2026-10-14", 1.05)]


def test_projection_repeats_the_last_year() -> None:
    snap = _snapshot(HISTORY)
    proj = snap.projected_dividends(date(2028, 12, 31))
    # 2027-04-22, 2027-10-14, 2028-04-22, 2028-10-14 (interim and final kept apart)
    assert proj.amounts == (3.70, 1.05, 3.70, 1.05)
    assert proj.times[0] == pytest.approx((date(2027, 4, 22) - date(2026, 12, 11)).days / 365.0)
    assert len(snap.projected_dividends(date(2027, 1, 1))) == 0
    assert len(_snapshot([]).projected_dividends(date(2030, 1, 1))) == 0


def test_snapshot_round_trip_keeps_the_history(tmp_path) -> None:  # type: ignore[no-untyped-def]
    snap = _snapshot(HISTORY)
    back = MarketSnapshot.load(snap.save(tmp_path / "s.json"))
    assert back.dividend_history == HISTORY


def test_library_discrete_dividends() -> None:
    terms = load_terms("DG_0.70_2030")
    snap = _snapshot(HISTORY)
    sched = discrete_dividends(snap, terms)
    assert sched.amounts[:2] == (3.70, 1.05)
    later = discrete_dividends(snap, terms, date(2027, 6, 1))
    assert later.amounts[0] == 1.05  # April 2027 already gone ex
    assert uses_discrete_dividends(snap, "Discrete (last 12 months repeated)")
    assert not uses_discrete_dividends(_snapshot([]), "Discrete (last 12 months repeated)")
    assert not uses_discrete_dividends(snap, "Continuous yield (trailing 12 months)")
    q_yield = market_inputs(snap, terms, "historical").dividend_yield
    assert q_yield == pytest.approx(snap.dividend_yield)
    assert market_inputs(snap, terms, "historical", "discrete").dividend_yield == 0.0

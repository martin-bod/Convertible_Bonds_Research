import json
import math
from pathlib import Path

import pytest

from cbresearch.core import ValidationError
from cbresearch.market.options import implied_volatility
from cbresearch.market.yahoo import (
    MarketSnapshot,
    continuous_from_bond_equivalent,
    interpolate_rate,
    option_implied_vols,
)
from cbresearch.pricing.black_scholes.vanilla import call_price as black_scholes_call


def test_black_scholes_put_call_parity_and_round_trip() -> None:
    s, k, t, r, q, v = 100.0, 110.0, 2.0, 0.04, 0.01, 0.3
    call = black_scholes_call(s, k, t, r, q, v)
    put = call - s * math.exp(-q * t) + k * math.exp(-r * t)
    assert put > 0
    assert implied_volatility(call, s, k, t, r, q) == pytest.approx(v, abs=1e-8)
    with pytest.raises(ValidationError):
        implied_volatility(s * 1.01, s, k, t, r, q)


def test_rates() -> None:
    assert continuous_from_bond_equivalent(4.0) == pytest.approx(2 * math.log(1.02))
    yields = {"^IRX": 4.0, "^FVX": 5.0, "^TNX": 6.0}
    assert interpolate_rate(yields, 0.1) == pytest.approx(continuous_from_bond_equivalent(4.0))
    mid = interpolate_rate(yields, 7.5)
    assert continuous_from_bond_equivalent(5.0) < mid < continuous_from_bond_equivalent(6.0)


def test_option_filter_and_snapshot_round_trip(tmp_path: Path) -> None:
    s, t, r = 100.0, 1.0, 0.03
    good = black_scholes_call(s, 120.0, t, r, 0.0, 0.25)
    quotes = [
        (120.0, good - 0.05, good + 0.05),  # kept
        (130.0, 0.0, 1.0),  # no bid
        (140.0, 0.5, 2.0),  # spread too wide
    ]
    opts = option_implied_vols(quotes, "2027-12-17", s, t, r, 0.0)
    assert [o.strike for o in opts] == [120.0]
    assert opts[0].implied_vol == pytest.approx(0.25, abs=2e-3)

    snap = MarketSnapshot(
        ticker="TEST",
        as_of="2026-12-11",
        spot=s,
        dividend_yield=0.0,
        historical_vol=0.2,
        treasury_yields={"^IRX": 3.0},
        rate=r,
        rating="AA",
        credit_spread=0.007,
        credit_source="test",
        option_expiry="2027-12-17",
        options=opts,
    )
    loaded = MarketSnapshot.load(snap.save(tmp_path / "snap.json"))
    assert loaded == snap
    md = loaded.to_market_data(150.0)
    assert md.volatility == pytest.approx(opts[0].implied_vol)  # flat extrapolation
    assert loaded.to_market_data(150.0, "historical").volatility == 0.2
    assert loaded.to_market_data(150.0, 0.33).volatility == 0.33


def test_no_options_falls_back_to_historical_and_old_files_load(tmp_path: Path) -> None:
    snap = MarketSnapshot(
        ticker="DG.PA",
        as_of="2026-12-10",
        spot=118.0,
        dividend_yield=0.04,
        historical_vol=0.24,
        treasury_yields={},
        rate=0.03,
        rating="A",
        credit_spread=0.008,
        credit_source="test",
        option_expiry=None,
        currency="EUR",
        rate_source="ECB",
    )
    assert snap.volatility("conversion", 130.0) == 0.24
    assert snap.volatility("atm", 130.0) == 0.24
    raw = json.loads(snap.save(tmp_path / "s.json").read_text())
    del raw["currency"], raw["rate_source"]  # a snapshot saved before these fields
    (tmp_path / "old.json").write_text(json.dumps(raw))
    old = MarketSnapshot.load(tmp_path / "old.json")
    assert old.currency == "USD"

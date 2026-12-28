"""Credit spread curves from the FRED ICE BofA indices, in snapshots and the GUI."""

import dataclasses
import urllib.request
from datetime import date
from pathlib import Path

import pytest

from cbresearch.core.exceptions import ValidationError
from cbresearch.gui.library_service import (
    CONVERSION_MODES,
    RATE_MODE_ALIASES,
    RATE_MODES,
    bond_at,
    credit_curve_text,
    curve_market,
    market_inputs,
    snapshot_rows,
)
from cbresearch.instruments.library import load_terms
from cbresearch.market import yahoo
from cbresearch.market.yahoo import MarketSnapshot, credit_term_structure

BUCKETS = {2.0: 0.0070, 4.0: 0.0088, 6.0: 0.0101, 8.5: 0.0115, 12.5: 0.0114, 20.0: 0.0112}
BOND = "AMZN_0.75_2030"


def _snapshot(**changes: object) -> MarketSnapshot:
    snap = MarketSnapshot(
        ticker="AMZN",
        as_of="2026-12-11",
        spot=252.39,
        dividend_yield=0.0,
        historical_vol=0.34,
        treasury_yields={"^FVX": 4.7},
        rate=0.045,
        rating="AA",
        credit_spread=0.0069,
        credit_source="test",
        option_expiry=None,
    )
    return dataclasses.replace(snap, **changes)  # type: ignore[arg-type]


def test_investment_grade_curve_is_scaled_to_the_bucket() -> None:
    curve = credit_term_structure("BBB", 0.0122, 0.0097, BUCKETS)
    assert [t for t, _ in curve] == sorted(BUCKETS)
    for (t, s), b in zip(curve, BUCKETS.values(), strict=True):
        assert s == pytest.approx(0.0122 * b / 0.0097), t
    # the bucket level sits inside the curve, the curve slopes up to 10 years
    spreads = [s for _, s in curve]
    assert spreads[0] < 0.0122 < spreads[3]


def test_high_yield_curve_keeps_the_absolute_slope() -> None:
    curve = dict(credit_term_structure("B", 0.0409, 0.0097, BUCKETS))
    assert curve[2.0] == pytest.approx(0.0409 + 0.0070 - 0.0097)
    assert curve[8.5] - curve[2.0] == pytest.approx(0.0115 - 0.0070)
    tiny = dict(credit_term_structure("CCC", 0.0010, 0.0097, BUCKETS))
    assert tiny[2.0] == 0.0  # floored
    with pytest.raises(ValidationError):
        credit_term_structure("D", 0.1, 0.0097, BUCKETS)
    with pytest.raises(ValidationError):
        credit_term_structure("A", 0.01, 0.0, BUCKETS)


def test_fred_credit_curve_reads_the_level_and_the_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = {
        yahoo.FRED_OAS["A"]: 0.90,
        yahoo.FRED_OAS_ALL: 0.97,
        **{code: BUCKETS[t] * 100 for code, t in yahoo.FRED_OAS_TENORS.items()},
    }
    seen: list[date | None] = []

    def fake(series: str, on: date | None = None) -> tuple[str, float]:
        seen.append(on)
        return "2026-12-18", values[series]

    monkeypatch.setattr(yahoo, "fred_latest", fake)
    curve, source = yahoo.fred_credit_curve("A", date(2026, 12, 21))
    expected = credit_term_structure("A", 0.009, 0.0097, BUCKETS)
    assert [t for t, _ in curve] == [t for t, _ in expected]
    assert [z for _, z in curve] == pytest.approx([z for _, z in expected])
    assert source.startswith("FRED BAMLC0A3CA (2026-12-18)")
    assert set(seen) == {date(2026, 12, 21)}
    assert len(seen) == 8

    eur = _snapshot(currency="EUR", rating="A").with_credit_curve(date(2030, 6, 1))
    assert eur.credit_curve == curve
    assert eur.credit_source.endswith("US-dollar indices used as a proxy")
    t = 3.0 + 172 / 365
    assert eur.credit_spread == pytest.approx(eur.spread_curve().zero_rate(t), abs=2e-5)  # type: ignore[union-attr]
    with pytest.raises(ValidationError):
        _snapshot(rating=None).with_credit_curve(date(2030, 6, 1))


def test_fred_latest_picks_the_value_on_or_before_the_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    body = b"observation_date,X\n2026-12-17,1.10\n2026-12-18,.\n2026-12-21,1.30\n"

    class Response(io.BytesIO):
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_: object) -> None:
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: Response(body))
    assert yahoo.fred_latest("X") == ("2026-12-21", 1.30)
    assert yahoo.fred_latest("X", date(2026, 12, 20)) == ("2026-12-17", 1.10)
    with pytest.raises(ValidationError):
        yahoo.fred_latest("X", date(2026, 1, 1))


def test_snapshot_round_trip_and_display(tmp_path: Path) -> None:
    curve = credit_term_structure("AA", 0.0060, 0.0097, BUCKETS)
    snap = _snapshot(credit_curve=curve)
    loaded = MarketSnapshot.load(snap.save(tmp_path / "s.json"))
    assert loaded.credit_curve == curve
    assert loaded.spread_curve() is not None
    assert credit_curve_text(loaded).startswith("2y 0.43%")
    assert _snapshot().spread_curve() is None
    assert credit_curve_text(_snapshot()) == "not in this snapshot: flat 0.69%"
    rows = dict(snapshot_rows(loaded, load_terms(BOND)))
    assert rows["Credit curve"].startswith("2y")


def test_curve_mode_attaches_the_credit_curve_at_the_form_spread() -> None:
    snap = _snapshot(credit_curve=credit_term_structure("AA", 0.0060, 0.0097, BUCKETS))
    terms = load_terms(BOND)
    day = date(2027, 3, 1)
    bond = bond_at(terms, day, next(iter(CONVERSION_MODES)))
    form = dataclasses.replace(market_inputs(snap, terms, "historical"), credit_spread=0.0080)
    market = curve_market(form.to_market(), snap, bond.maturity, day)
    assert market.credit_curve is not None
    assert market.credit_spread == pytest.approx(0.0080)
    assert market.credit_curve.zero_rate(bond.maturity) == pytest.approx(0.0080)
    # the shape is kept: short spreads below long ones
    assert market.credit_curve.zero_rate(1.0) < market.credit_curve.zero_rate(8.0)
    # the old label of the curve mode maps to the new one
    for old, new in RATE_MODE_ALIASES.items():
        assert old not in RATE_MODES
        assert RATE_MODES[new] == "curve"

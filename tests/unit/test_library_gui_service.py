"""Back end of the library GUI: term sheets, snapshots, market comparison."""

import dataclasses
import math
from datetime import date
from pathlib import Path

import pytest

from cbresearch.gui.library_service import (
    CONVERSION_MODES,
    RATE_MODES,
    VOL_CHOICES,
    bond_at,
    bond_choices,
    clean_price,
    compare,
    credit_delta_rows,
    curve_market,
    curve_text,
    input_gaps,
    local_vol_market,
    market_inputs,
    saved_snapshots,
    snapshot_rows,
    term_rows,
    uses_local_vol,
    uses_rate_curve,
    verify_map,
)
from cbresearch.gui.service import Model, ModelSpec
from cbresearch.instruments.library import load_terms
from cbresearch.market.yahoo import MarketSnapshot, OptionQuote, snapshot_path

BOND = "AMZN_0.75_2030"
SPEC = ModelSpec(model=Model.TF_PDE, n_space=300, n_time=150)


def _snapshot() -> MarketSnapshot:
    return MarketSnapshot(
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
        option_expiry="2029-06-15",
        options=[
            OptionQuote("2029-06-15", 250.0, 70.0, 72.0, 0.39),
            OptionQuote("2029-06-15", 350.0, 40.0, 42.0, 0.37),
        ],
    )


def test_choices_and_terms() -> None:
    choices = bond_choices()
    assert BOND in choices.values()
    rows = dict(term_rows(load_terms(BOND)))
    assert rows["Conversion price"] == "341.23"
    assert rows["Ticker / currency"] == "AMZN / USD"
    mstr = term_rows(load_terms("MSTR_0_2030"))
    assert ("Put", "holder on 2028-03-01 at 100%") in mstr
    assert rows["Hazard exponent α"] == "fitted to the smile"


def test_credit_delta_rows() -> None:
    from cbresearch.examples import AFV_BOND, AFV_MARKET_TF

    market = dataclasses.replace(AFV_MARKET_TF, spot=50.0)
    spec = ModelSpec(model=Model.TF_PDE, n_space=300, n_time=150, eta=1.0, recovery=0.4)
    rows = dict(credit_delta_rows(AFV_BOND, market, dataclasses.replace(spec, alpha=-1.2)))
    assert rows["Hazard exponent α"] == "-1.20"

    def shares(label: str) -> float:
        return float(rows[label].split()[0])

    h_j = shares("Jump-to-default hedge h_J")
    h_mv = shares("Minimum-variance hedge h_MV (shares only)")
    delta = shares("Delta hedge model, α = -1.20")
    assert delta < h_mv < h_j
    assert shares("Jump left to hedge apart, h_J − Δ") == pytest.approx(h_j - delta, abs=2e-4)
    # no jump of the share: the jump-aware hedges are not defined
    calm = dict(credit_delta_rows(AFV_BOND, market, dataclasses.replace(spec, eta=0.0)))
    assert calm["Jump-aware hedges"] == "need η > 0 and a face recovery"


def test_market_from_snapshot(tmp_path: Path) -> None:
    terms, snap = load_terms(BOND), _snapshot()
    m = market_inputs(snap, terms, VOL_CHOICES["Implied at the conversion price"])
    assert m.spot == snap.spot
    assert m.volatility == pytest.approx(
        0.39 + (terms.conversion_price - 250) / 100 * (0.37 - 0.39)
    )
    assert market_inputs(snap, terms, "historical").volatility == 0.34
    assert dict(snapshot_rows(snap, terms))["Usable calls / puts"] == "2 / 0"
    # two quotes only: no surface, the surface choice falls back to the conversion price
    assert market_inputs(snap, terms, "surface").volatility == m.volatility
    assert m.borrow_cost == 0.0
    snap.save(tmp_path / f"{BOND}_2026-12-11.json")
    snap.save(tmp_path / f"{BOND}_2026-12-12.json")
    assert [p.stem[-10:] for p in saved_snapshots(BOND, tmp_path)] == ["2026-12-12", "2026-12-11"]


def test_compare_recovers_the_model_inputs() -> None:
    terms = load_terms(BOND)
    bond = bond_at(terms, date(2026, 12, 11), next(iter(CONVERSION_MODES)))
    market = market_inputs(_snapshot(), terms, "conversion").to_market()
    target_vol = market.volatility - 0.03
    target = clean_price(bond, dataclasses.replace(market, volatility=target_vol), SPEC)
    c = compare(bond, market, SPEC, target)
    assert c.richness < 0  # the market price embeds a lower vol: cheap
    assert c.implied_vol == pytest.approx(target_vol, abs=1e-4)
    assert c.implied_spread is not None
    assert c.implied_spread > market.credit_spread
    assert dict(c.rows(market))["Market − model"].endswith("cheap")
    hopeless = compare(bond, market, SPEC, 400.0)
    assert hopeless.implied_vol is None
    assert hopeless.implied_spread is None


def test_verify_map_points_at_rows_and_fields() -> None:
    vinci = verify_map(load_terms("DG_0.70_2030"))
    assert {"Call", "Put", "Coupon", "Dividend protection", "Rating bucket"} <= set(vinci.rows)
    assert {"credit_spread", "dividend_yield", "recovery", "conversion_mode"} <= set(vinci.fields)
    assert len(vinci.items) == len(load_terms("DG_0.70_2030").raw["to_verify"])
    labels = {label for label, _ in term_rows(load_terms("DG_0.70_2030"))}
    assert set(vinci.rows) <= labels  # every flagged row is shown
    amzn = verify_map(load_terms(BOND))
    assert "Call" not in amzn.rows
    assert "Coupon" in amzn.rows  # accrual start still to verify
    assert "dividend_yield" not in amzn.fields  # Section 14.04(d) read: full protection
    assert "dividend_yield" in verify_map(load_terms("BABA_0_2032")).fields


def test_input_gaps() -> None:
    snap = _snapshot()
    assert set(input_gaps(snap, "0", "")) == {"borrow_cost", "market_price"}
    assert input_gaps(snap, "0.25", "100") == {}
    no_options = dataclasses.replace(snap, options=[])
    assert "volatility" in input_gaps(no_options, "0.25", "100")


def test_risk_free_curve_from_the_snapshot() -> None:
    """The curve mode keeps the form's rate at maturity and changes the price."""
    snap = dataclasses.replace(_snapshot(), treasury_yields={"^IRX": 4.0, "^FVX": 4.7, "^TNX": 4.9})
    curve = snap.rate_curve()
    assert curve.times == (0.25, 5.0, 10.0)
    assert curve.zero_rate(5.0) == pytest.approx(2.0 * math.log1p(4.7 / 200.0))
    assert "0.25y" in curve_text(snap)
    assert curve_text(dataclasses.replace(snap, treasury_yields={})) == "not in this snapshot"
    eur = dataclasses.replace(snap, currency="EUR", treasury_yields={"1Y": 2.5, "10Y": 3.0})
    assert eur.rate_curve().zero_rate(10.0) == pytest.approx(0.03)

    label = next(k for k, v in RATE_MODES.items() if v == "curve")
    assert uses_rate_curve(snap, label)
    assert not uses_rate_curve(snap, next(iter(RATE_MODES)))
    assert not uses_rate_curve(None, label)

    terms = load_terms(BOND)
    day = date(2027, 3, 1)  # after the snapshot: the curve is rolled
    bond = bond_at(terms, day, next(iter(CONVERSION_MODES)))
    flat = market_inputs(snap, terms, "historical").to_market()
    market = curve_market(flat, snap, bond.maturity, day)
    assert market.rate_curve is not None
    assert market.rate == pytest.approx(flat.rate)
    assert market.rate_curve.zero_rate(bond.maturity) == pytest.approx(flat.rate)
    assert market.credit_curve is None
    assert clean_price(bond, market, SPEC) != pytest.approx(clean_price(bond, flat, SPEC), abs=1e-4)


def test_local_volatility_from_a_saved_snapshot() -> None:
    """Dupire local vol of the calibrated surface, shifted to the form's σ."""
    files = saved_snapshots(BOND)
    if not files:
        pytest.skip("no saved snapshot")
    snap = MarketSnapshot.load(files[-1])
    label = next(k for k, v in VOL_CHOICES.items() if v == "local")
    if not uses_local_vol(snap, label):
        pytest.skip("no calibrated surface in this snapshot")
    assert not uses_local_vol(snap, next(iter(VOL_CHOICES)))
    terms = load_terms(BOND)
    bond = bond_at(terms, snap.valuation_date, next(iter(CONVERSION_MODES)))
    flat = market_inputs(snap, terms, "local").to_market()
    assert flat.volatility == pytest.approx(market_inputs(snap, terms, "surface").volatility)
    market = local_vol_market(flat, snap, terms, bond)
    assert market.local_vol is not None
    assert market.local_vol.clipped == 0
    assert market.local_vol.shift == pytest.approx(0.0, abs=1e-12)
    bumped = local_vol_market(
        dataclasses.replace(flat, volatility=flat.volatility + 0.02), snap, terms, bond
    )
    assert bumped.local_vol is not None
    assert bumped.local_vol.shift == pytest.approx(0.02)
    assert clean_price(bond, market, SPEC) != pytest.approx(clean_price(bond, flat, SPEC), abs=1e-3)


def test_download_carries_the_spread_over_when_fred_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import urllib.error
    from email.message import Message

    import cbresearch.gui.library_service as ls

    terms = load_terms(BOND)
    old = dataclasses.replace(
        _snapshot(),
        as_of="2026-12-10",
        credit_spread=0.0123,
        credit_source="FRED X (2026-12-09)",
        credit_curve=[(2.0, 0.01), (8.5, 0.014)],
    )
    old.save(snapshot_path(BOND, old.as_of, tmp_path))
    calls: list[float | None] = []

    def fake_fetch(*_: object, credit_spread: float | None = None, **__: object) -> MarketSnapshot:
        calls.append(credit_spread)
        if credit_spread is None:
            url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=X"
            raise urllib.error.HTTPError(url, 403, "Forbidden", Message(), io.BytesIO())
        return dataclasses.replace(
            _snapshot(), as_of="2026-12-21", credit_spread=credit_spread, credit_source="user input"
        )

    monkeypatch.setattr(ls, "fetch_snapshot", fake_fetch)
    snap, path = ls.download_snapshot(terms, tmp_path)
    assert calls == [None, 0.0123]
    assert snap.credit_spread == 0.0123
    assert snap.credit_curve == [(2.0, 0.01), (8.5, 0.014)]
    assert path.exists()
    assert snap.credit_source == (
        "FRED X (2026-12-09), carried over from the 2026-12-10 snapshot (FRED refused)"
    )
    # a second carry-over keeps the original source, not a chain
    snap2, _ = ls.download_snapshot(terms, tmp_path)
    assert snap2.credit_source.count("carried over") == 1

    # without a saved snapshot the refusal is raised
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(urllib.error.HTTPError) as refused:
        ls.download_snapshot(terms, empty)
    refused.value.close()

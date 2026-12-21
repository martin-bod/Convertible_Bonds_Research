"""Official risk-free curves: Treasury par yield bootstrap and ECB Svensson (offline)."""

import dataclasses
import math
from datetime import date
from pathlib import Path

import pytest

from cbresearch.core.exceptions import ValidationError
from cbresearch.gui.library_service import curve_text
from cbresearch.market import yahoo
from cbresearch.market.curves import ZeroCurve
from cbresearch.market.rate_curves import (
    UST_PAR_TENORS,
    SvenssonParams,
    bootstrap_par_curve,
    parse_ecb_svensson_csv,
    parse_treasury_csv,
)
from cbresearch.market.yahoo import MarketSnapshot

UST_HEADER = ",".join(["Date", *(f'"{k}"' for k in UST_PAR_TENORS)])
UST_CSV = (
    UST_HEADER
    + """
12/18/2026,4.31,4.35,4.44,4.42,4.52,4.61,4.74,4.81,4.82,4.82,4.88,4.98,5.41,5.37
12/11/2026,4.29,4.32,4.38,4.37,4.47,4.55,4.69,4.74,4.72,4.73,4.80,4.88,5.30,5.26
12/10/2026,4.28,,4.37,4.36,N/A,4.54,4.68,4.73,4.71,4.72,4.79,4.87,5.29,5.25
"""
)

# ECB Svensson parameters of 2026-12-18 and the spot rates the ECB published that day
ECB_PARAMS = {
    "BETA0": 1.6057838735,
    "BETA1": 1.0269378373,
    "BETA2": 1.9307004448,
    "BETA3": 6.4456866655,
    "TAU1": 0.9212432806,
    "TAU2": 15.7197513912,
}
ECB_SPOT = {1.0: 2.9547165697, 10.0: 3.235353582, 30.0: 3.6171847559}


def _ecb_csv(days: dict[str, dict[str, float]]) -> str:
    lines = ["KEY,FREQ,TIME_PERIOD,OBS_VALUE"]
    for day, values in days.items():
        for k, v in values.items():
            lines.append(f"YC.B.U2.EUR.4F.G_N_A.SV_C_YM.{k},B,{day},{v}")
    return "\n".join(lines) + "\n"


def test_flat_par_curve_gives_flat_zero_rates() -> None:
    par = dict.fromkeys(("1 Mo", "3 Mo", "6 Mo", "1 Yr", "5 Yr", "10 Yr", "30 Yr"), 4.0)
    curve = bootstrap_par_curve(par)
    z = 2.0 * math.log1p(0.02)
    for t in (1 / 12, 0.25, 0.5, 1.0, 2.5, 7.0, 30.0):
        assert curve.zero_rate(t) == pytest.approx(z, abs=1e-12)
    assert curve.times[0] == pytest.approx(1 / 12)
    assert curve.times[-1] == 30.0


def test_par_bonds_reprice_at_par() -> None:
    _, par = parse_treasury_csv(UST_CSV, date(2026, 12, 11))
    curve = bootstrap_par_curve(par)
    for tenor, key in ((2.0, "2 Yr"), (5.0, "5 Yr"), (10.0, "10 Yr"), (30.0, "30 Yr")):
        c = par[key] / 200.0
        coupons = [0.5 * k for k in range(1, round(2 * tenor) + 1)]
        price = sum(c * curve.discount_factor(t) for t in coupons)
        assert price + curve.discount_factor(tenor) == pytest.approx(1.0, abs=1e-12)
    # bills: no coupon before maturity
    assert curve.zero_rate(0.25) == pytest.approx(2.0 * math.log1p(0.0437 / 2.0))
    with pytest.raises(ValidationError):
        bootstrap_par_curve({"unknown": 4.0})


def test_parse_treasury_csv() -> None:
    day, par = parse_treasury_csv(UST_CSV, date(2026, 12, 13))  # a Sunday
    assert day == date(2026, 12, 11)
    assert par["10 Yr"] == 4.88
    assert len(par) == 14
    day, par = parse_treasury_csv(UST_CSV, date(2026, 12, 10))
    assert day == date(2026, 12, 10)
    assert "1.5 Month" not in par  # blank and non-numeric cells are skipped
    assert "4 Mo" not in par
    with pytest.raises(ValidationError):
        parse_treasury_csv(UST_CSV, date(2026, 12, 1))


def test_svensson_reproduces_the_ecb_spot_rates() -> None:
    params = SvenssonParams.from_dict(ECB_PARAMS)
    for m, spot in ECB_SPOT.items():
        assert params.zero_rate(m) == pytest.approx(spot / 100.0, abs=1e-11)
    curve = params.to_curve()
    assert curve.times[0] == pytest.approx(1 / 12)
    assert curve.times[-1] == 30.0
    for m in (0.75, 3.5, 12.5, 27.3):  # between pillars: within a tenth of a basis point
        assert curve.zero_rate(m) == pytest.approx(params.zero_rate(m), abs=1e-5)
    assert params.as_dict() == ECB_PARAMS
    with pytest.raises(ValidationError):
        SvenssonParams.from_dict({"BETA0": 1.0})
    with pytest.raises(ValidationError):
        dataclasses.replace(params, tau1=0.0)


def test_parse_ecb_csv_takes_the_latest_complete_day() -> None:
    older = {k: v + 0.1 for k, v in ECB_PARAMS.items()}
    partial = {"BETA0": 9.0}
    text = _ecb_csv({"2026-12-17": older, "2026-12-18": ECB_PARAMS, "2026-12-19": partial})
    day, params = parse_ecb_svensson_csv(text)
    assert day == date(2026, 12, 18)
    assert params.beta3 == ECB_PARAMS["BETA3"]
    with pytest.raises(ValidationError):
        parse_ecb_svensson_csv(_ecb_csv({"2026-12-19": partial}))


def _snapshot() -> MarketSnapshot:
    return MarketSnapshot(
        ticker="TEST",
        as_of="2026-12-11",
        spot=100.0,
        dividend_yield=0.0,
        historical_vol=0.3,
        treasury_yields={"^IRX": 4.2, "^FVX": 4.7, "^TNX": 4.9},
        rate=0.045,
        rating="A",
        credit_spread=0.01,
        credit_source="test",
        option_expiry=None,
    )


def test_snapshot_stores_the_official_curve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _snapshot()
    assert old.rate_curve().times == (0.25, 5.0, 10.0)  # older snapshot: Yahoo points
    assert curve_text(old).startswith("0.25y")

    def fake_par_yields(on: date) -> tuple[date, dict[str, float]]:
        return parse_treasury_csv(UST_CSV, on)

    monkeypatch.setattr(yahoo, "treasury_par_yields", fake_par_yields)
    new = old.with_official_curve(date(2029, 12, 11))
    assert new.rate_source.startswith("US Treasury par yield curve (2026-12-11)")
    assert new.treasury_yields["30 Yr"] == 5.26
    curve = new.rate_curve()
    assert isinstance(curve, ZeroCurve)
    assert curve.times[-1] == 30.0
    assert new.rate == pytest.approx(curve.zero_rate(3.0), abs=2e-5)
    assert curve_text(new) == ", ".join(
        f"{t:g}y {curve.zero_rate(t):.2%}" for t in (0.25, 1.0, 2.0, 5.0, 10.0, 30.0)
    )
    loaded = MarketSnapshot.load(new.save(tmp_path / "snap.json"))
    assert loaded == new

    def fake_svensson(on: date | None = None) -> tuple[date, SvenssonParams]:
        return date(2026, 12, 10), SvenssonParams.from_dict(ECB_PARAMS)

    monkeypatch.setattr(yahoo, "ecb_svensson", fake_svensson)
    eur = dataclasses.replace(old, currency="EUR").with_official_curve(date(2030, 12, 11))
    assert eur.rate_source == "ECB AAA Svensson curve (2026-12-10)"
    assert eur.treasury_yields == ECB_PARAMS
    with pytest.raises(ValidationError):
        dataclasses.replace(old, currency="CHF").with_official_curve(date(2030, 1, 1))

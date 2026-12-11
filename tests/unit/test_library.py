import dataclasses
from datetime import date

import pytest

from cbresearch.core import ValidationError
from cbresearch.instruments.library import (
    available_terms,
    default_recovery,
    load_terms,
    thirty_360,
)
from cbresearch.market import MarketData
from cbresearch.pricing.tsiveriotis_fernandes import TFPDEPricer


def test_thirty_360() -> None:
    assert thirty_360(date(2027, 1, 15), date(2027, 7, 15)) == pytest.approx(0.5)
    assert thirty_360(date(2026, 12, 4), date(2027, 7, 15)) == pytest.approx(221 / 360)
    assert thirty_360(date(2027, 1, 31), date(2027, 7, 31)) == pytest.approx(0.5)


def test_amazon_term_sheet() -> None:
    assert "AMZN_0.75_2030" in available_terms()
    terms = load_terms("AMZN_0.75_2030")
    assert terms.conversion_price == pytest.approx(341.23, abs=0.01)
    dates = terms.coupon_dates()
    assert dates[0] == date(2027, 7, 15)
    assert dates[-1] == date(2030, 1, 15)
    assert len(dates) == 6


def test_amazon_bond_from_valuation_date() -> None:
    terms = load_terms("AMZN_0.75_2030")
    bond = terms.to_bond(date(2026, 12, 11))
    assert bond.conversion_ratio == pytest.approx(0.29306)
    assert bond.conversion_price == pytest.approx(341.23, abs=0.01)
    assert bond.maturity == pytest.approx((date(2030, 1, 15) - date(2026, 12, 11)).days / 365)
    amounts = bond.coupons.amounts
    assert amounts[0] == pytest.approx(0.75 * 221 / 360)  # long first coupon
    assert all(a == pytest.approx(0.375) for a in amounts[1:])
    assert bond.accrued_interest(0.0) == pytest.approx(0.75 * 7 / 360, rel=0.05)
    # after the first coupon, the schedule starts at the current period
    later = terms.to_bond(date(2027, 8, 1))
    assert len(later.coupons.periods) == 5
    late = terms.to_bond(date(2026, 12, 11), conversion="free_period")
    assert late.conversion_window.start == pytest.approx(
        (date(2029, 10, 15) - date(2026, 12, 11)).days / 365
    )
    with pytest.raises(ValidationError):
        terms.to_bond(date(2030, 2, 1))


def test_amazon_bond_prices() -> None:
    bond = load_terms("AMZN_0.75_2030").to_bond(date(2026, 12, 4))
    market = MarketData(spot=262.48, volatility=0.30, rate=0.04, credit_spread=0.005)
    price = TFPDEPricer(n_space=400, n_time=200).price(bond, market).price
    assert bond.parity(262.48) < price < 130.0


def test_default_recovery_by_seniority() -> None:
    assert default_recovery("senior unsecured") == 0.40
    assert default_recovery("Senior Secured") == 0.60
    assert default_recovery("junior subordinated") == 0.20
    assert default_recovery(None) == 0.40
    assert load_terms("AMZN_0.75_2030").default_recovery == 0.40


def test_library_bonds_build() -> None:
    day = date(2026, 12, 11)
    for bond_id in available_terms():
        bond = load_terms(bond_id).to_bond(day)
        assert bond.maturity > 0
        assert bond.conversion_ratio > 0


def test_soft_call_and_put_from_the_term_sheet() -> None:
    terms = load_terms("MSTR_0_2030")
    day = date(2026, 12, 11)
    bond = terms.to_bond(day)
    assert not bond.coupons.periods  # zero coupon
    (call,) = bond.calls.periods
    assert call.trigger == 1.3
    assert call.price == 100.0
    assert call.start == pytest.approx((date(2027, 3, 5) - day).days / 365)
    (put,) = bond.puts.periods
    assert put.start == put.end == pytest.approx((date(2028, 3, 1) - day).days / 365)
    # after the put date the put disappears; the call window starts at 0
    later = terms.to_bond(date(2028, 6, 1))
    assert not later.puts.periods
    assert later.calls.periods[0].start == 0.0


def test_euro_bond_act_act_and_denomination() -> None:
    terms = load_terms("DG_0.70_2030")
    assert terms.currency == "EUR"
    assert terms.conversion_price == pytest.approx(130.1281, abs=1e-3)
    bond = terms.to_bond(date(2026, 12, 11))
    assert bond.conversion_ratio == pytest.approx(100 / 130.1281, rel=1e-5)
    assert all(a == pytest.approx(0.35) for a in bond.coupons.amounts)


def test_dividend_protection() -> None:
    assert load_terms("ASTS_1.625_2034").priced_dividend_yield(0.03) == 0.0
    assert load_terms("DG_0.70_2030").priced_dividend_yield(0.04) == 0.04
    terms = load_terms("AMZN_0.75_2030")
    raw = {**terms.raw, "dividend_protection": {"type": "threshold", "threshold_yield": 0.01}}
    capped = dataclasses.replace(terms, raw=raw)
    assert capped.priced_dividend_yield(0.03) == 0.01
    assert capped.priced_dividend_yield(0.005) == 0.005

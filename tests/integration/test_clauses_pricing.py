"""Contingent conversion and make-whole priced by the trees and both PDE models."""

from dataclasses import replace
from datetime import date

import pytest

from cbresearch import examples as ex
from cbresearch.instruments import ContingentConversion, ConversionWindow, MakeWholeTable
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.instruments.library import load_terms
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer
from cbresearch.pricing.trees import CRRPricer
from cbresearch.pricing.tsiveriotis_fernandes import TFPDEPricer

# a high dividend yield makes early conversion valuable, so the trigger matters
MARKET = MarketData(spot=100.0, volatility=0.25, rate=0.03, dividend_yield=0.06, credit_spread=0.02)
BOND = ex.AMERICAN_NO_CALL
FREE_AT = 3.0
TRIGGER = 2.0  # early conversion is optimal well above 130% of the conversion price
PRICERS: dict[str, TFPDEPricer | HazardPDEPricer | CRRPricer] = {
    "tf_pde": TFPDEPricer(400, 400),
    "hazard_pde": HazardPDEPricer(400, 400, model=HazardModel(eta=0.5, recovery=0.4)),
    "crr": CRRPricer(800),
}


def _price(name: str, bond: ConvertibleBond, market: MarketData = MARKET) -> float:
    return PRICERS[name].price(bond, market).price


@pytest.mark.parametrize("name", list(PRICERS))
def test_contingent_conversion_sits_between_anytime_and_free_period(name: str) -> None:
    anytime = _price(name, BOND)
    contingent = _price(
        name, replace(BOND, contingent_conversion=ContingentConversion(TRIGGER, FREE_AT))
    )
    free_period = _price(name, replace(BOND, conversion=ConversionWindow(FREE_AT, BOND.maturity)))
    assert free_period < contingent - 0.1
    assert contingent < anytime - 0.1


@pytest.mark.parametrize("name", list(PRICERS))
def test_trigger_limits(name: str) -> None:
    """A tiny trigger is free conversion; a huge one is conversion only from ``until``.

    The trigger level is added to the grid, hence the 1e-3 tolerance on the PDEs.
    """
    anytime = _price(name, BOND)
    free_period = _price(name, replace(BOND, conversion=ConversionWindow(FREE_AT, BOND.maturity)))
    tiny = _price(name, replace(BOND, contingent_conversion=ContingentConversion(1e-6, FREE_AT)))
    huge = _price(name, replace(BOND, contingent_conversion=ContingentConversion(1e3, FREE_AT)))
    assert tiny == pytest.approx(anytime, abs=1e-3)
    assert huge == pytest.approx(free_period, abs=0.05)


def test_contingent_pricers_agree() -> None:
    bond = replace(BOND, contingent_conversion=ContingentConversion(TRIGGER, FREE_AT))
    no_credit = replace(MARKET, credit_spread=0.0)
    tf = TFPDEPricer(800, 800).price(bond, no_credit).price
    crr = CRRPricer(2000).price(bond, no_credit).price
    assert tf == pytest.approx(crr, abs=0.05)


TABLE = MakeWholeTable(
    stock_prices=(80.0, 100.0, 150.0, 250.0),
    times=(0.0, 5.0),
    additional_shares=((0.25, 0.2, 0.1, 0.0), (0.1, 0.05, 0.0, 0.0)),
)


@pytest.mark.parametrize("name", list(PRICERS))
def test_make_whole_on_call_raises_the_value(name: str) -> None:
    market = replace(MARKET, dividend_yield=0.0)
    base = _price(name, ex.CALLABLE, market)
    on_call = _price(name, replace(ex.CALLABLE, make_whole=replace(TABLE, on_call=True)), market)
    not_on_call = _price(name, replace(ex.CALLABLE, make_whole=TABLE), market)
    assert not_on_call == pytest.approx(base, abs=1e-9)
    assert on_call > base + 0.1
    # bounded by the bond without the call
    assert on_call < _price(name, ex.AMERICAN_NO_CALL, market) + 1e-6


@pytest.mark.parametrize("bond_id", ["AMZN_0.75_2030", "ASTS_1.625_2034", "MSTR_0_2030"])
def test_library_contingent_mode_prices(bond_id: str) -> None:
    terms = load_terms(bond_id)
    vd = date(2026, 12, 18)
    market = MarketData(terms.conversion_price * 0.8, 0.4, 0.04, 0.03, credit_spread=0.02)
    pricer = TFPDEPricer(400, 400)
    prices = {
        mode: pricer.price(terms.to_bond(vd, conversion=mode), market).price
        for mode in ("anytime", "contingent", "free_period")
    }
    assert prices["free_period"] <= prices["contingent"] + 1e-3
    assert prices["contingent"] <= prices["anytime"] + 1e-3

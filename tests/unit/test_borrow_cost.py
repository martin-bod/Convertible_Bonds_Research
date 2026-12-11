"""The stock borrow cost b enters the share drift r − q − b like a dividend yield."""

import dataclasses

import pytest

from cbresearch import examples as ex
from cbresearch.market import MarketData
from cbresearch.pricing.black_scholes import BlackScholesApproximation
from cbresearch.pricing.bond import bond_floor
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer
from cbresearch.pricing.trees import CRRPricer, Discounting
from cbresearch.pricing.tsiveriotis_fernandes import (
    TFBinomialPricer,
    TFEuropeanClosedForm,
    TFPDEPricer,
)

BASE = MarketData(spot=100.0, volatility=0.25, rate=0.04, dividend_yield=0.0, credit_spread=0.03)
PRICERS = [
    BlackScholesApproximation(strict=False),
    CRRPricer(200, Discounting.BLENDED),
    TFBinomialPricer(200),
    TFPDEPricer(200, 100),
    HazardPDEPricer(200, 100, model=HazardModel(eta=1.0, recovery=0.4)),
]


def test_market_data_borrow() -> None:
    m = dataclasses.replace(BASE, dividend_yield=0.01, borrow_cost=0.02)
    assert m.equity_yield == pytest.approx(0.03)
    assert m.bumped(borrow_cost=0.01).borrow_cost == pytest.approx(0.03)


@pytest.mark.parametrize("pricer", PRICERS, ids=lambda p: type(p).__name__)
def test_borrow_equals_dividend_and_lowers_the_price(pricer: object) -> None:
    bond = ex.CALLABLE_PUTABLE
    with_borrow = dataclasses.replace(BASE, borrow_cost=0.02)
    with_div = dataclasses.replace(BASE, dividend_yield=0.02)
    p_b = pricer.price(bond, with_borrow).price  # type: ignore[attr-defined]
    p_q = pricer.price(bond, with_div).price  # type: ignore[attr-defined]
    p_0 = pricer.price(bond, BASE).price  # type: ignore[attr-defined]
    assert p_b == pytest.approx(p_q, rel=1e-12)
    assert p_b < p_0


def test_closed_form_and_bond_floor() -> None:
    bond = ex.COUPON_EUROPEAN
    with_borrow = dataclasses.replace(BASE, borrow_cost=0.02)
    cf = TFEuropeanClosedForm()
    assert cf.price(bond, with_borrow).price < cf.price(bond, BASE).price
    assert bond_floor(bond, with_borrow) == bond_floor(bond, BASE)

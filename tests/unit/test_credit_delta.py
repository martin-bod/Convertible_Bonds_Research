"""Credit part of the Delta in the hedge model (:mod:`cbresearch.risk.credit`)."""

from dataclasses import replace

import pytest

from cbresearch.examples import AFV_BOND, AFV_MARKET_TF
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.credit.default_model import HazardModel
from cbresearch.risk import CreditDelta
from cbresearch.risk import credit_delta as _credit_delta


def credit_delta(bond: ConvertibleBond, market: MarketData, model: HazardModel) -> CreditDelta:
    """The split on a coarse grid (enough for the comparisons below)."""
    return _credit_delta(bond, market, model, n_space=300, n_time=150)


def test_alpha_zero_has_no_alpha_part() -> None:
    c = credit_delta(AFV_BOND, AFV_MARKET_TF, HazardModel(eta=1.0, recovery=0.4))
    assert c.alpha_part == 0.0
    assert c.price == c.price_flat


def test_without_credit_the_three_deltas_agree() -> None:
    market = replace(AFV_MARKET_TF, credit_spread=0.0)
    model = HazardModel(eta=1.0, recovery=0.4, alpha=-1.2)
    c = credit_delta(AFV_BOND, market, model)
    assert c.delta == pytest.approx(c.delta_tf, abs=1e-6)
    assert c.delta_flat == pytest.approx(c.delta_tf, abs=1e-6)
    assert c.alpha_slope == pytest.approx(0.0, abs=1e-9)


def test_a_falling_share_raises_the_default_risk_and_the_delta() -> None:
    """Out of the money the bond floor sinks with the share: short more shares."""
    market = replace(AFV_MARKET_TF, spot=40.0)
    mild = credit_delta(AFV_BOND, market, HazardModel(eta=1.0, recovery=0.4, alpha=-0.5))
    steep = credit_delta(AFV_BOND, market, HazardModel(eta=1.0, recovery=0.4, alpha=-1.2))
    assert 0.0 < mild.alpha_part < steep.alpha_part
    assert steep.delta > 5.0 * steep.delta_tf
    assert steep.alpha_slope < 0.0  # a lower α raises the Delta
    assert steep.price < steep.price_flat  # and lowers the value
    # the slope matches the change between the two α
    slope = (steep.delta - mild.delta) / (steep.alpha - mild.alpha)
    assert slope == pytest.approx(0.5 * (mild.alpha_slope + steep.alpha_slope), rel=0.15)


def test_deep_in_the_money_the_credit_barely_moves_the_delta() -> None:
    market = replace(AFV_MARKET_TF, spot=130.0)
    c = credit_delta(AFV_BOND, market, HazardModel(eta=1.0, recovery=0.4, alpha=-1.2))
    assert abs(c.alpha_part) < 0.02
    rows = dict(c.rows())
    assert rows["Hazard exponent α"] == "-1.20"
    assert "%" in rows["Credit part from α (sliding put)"]

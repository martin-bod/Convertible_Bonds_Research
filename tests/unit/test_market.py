import numpy as np
import pytest

from cbresearch.core import ValidationError
from cbresearch.market import DiscountCurve, FlatCurve, MarketData


def test_flat_curve() -> None:
    c = FlatCurve(0.05)
    assert isinstance(c, DiscountCurve)
    assert c.discount_factor(2.0) == pytest.approx(np.exp(-0.1))
    np.testing.assert_allclose(c.discount_factor(np.array([0.0, 1.0])), [1.0, np.exp(-0.05)])


def test_market_data_properties_and_bumps() -> None:
    m = MarketData(100.0, 0.2, 0.03, 0.01, 0.02)
    assert m.risky_rate == pytest.approx(0.05)
    assert m.risky_curve.zero_rate(1.0) == pytest.approx(0.05)
    assert m.risk_free_curve.zero_rate(1.0) == pytest.approx(0.03)
    b = m.bumped(volatility=0.01, credit_spread=-0.005)
    assert b.volatility == pytest.approx(0.21)
    assert b.credit_spread == pytest.approx(0.015)
    assert b.spot == m.spot


@pytest.mark.parametrize(
    "args",
    [(0.0, 0.2, 0.03), (100.0, 0.0, 0.03), (100.0, 0.2, float("inf")), (-1.0, 0.2, 0.0)],
)
def test_invalid_market_raises(args: tuple[float, float, float]) -> None:
    with pytest.raises(ValidationError):
        MarketData(*args)

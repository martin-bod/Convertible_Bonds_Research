import pytest

from cbresearch.analytics import breakeven_spot, conversion_premium, investment_premium, parity
from tests.fixtures import contracts as fx


def test_metrics() -> None:
    b = fx.CALLABLE
    assert parity(b, 120.0) == pytest.approx(120.0)
    assert conversion_premium(132.0, b, 120.0) == pytest.approx(0.1)
    assert investment_premium(110.0, 100.0) == pytest.approx(0.1)
    assert breakeven_spot(b, 130.0) == pytest.approx(130.0)

import pytest

from cbresearch.pricing.base import PricingResult


def test_premiums_and_clean_price() -> None:
    r = PricingResult(price=110.0, model="x", bond_floor=100.0, parity=100.0, accrued_interest=1.0)
    assert r.clean_price == pytest.approx(109.0)
    assert r.conversion_premium == pytest.approx(0.10)
    assert r.investment_premium == pytest.approx(0.10)


def test_tf_decomposition_must_add_up() -> None:
    PricingResult(110.0, "tf", 100.0, 100.0, 0.0, cash_component=60.0, equity_component=50.0)
    with pytest.raises(ValueError, match="cash"):
        PricingResult(110.0, "tf", 100.0, 100.0, 0.0, cash_component=60.0, equity_component=40.0)
    with pytest.raises(ValueError, match="together"):
        PricingResult(110.0, "tf", 100.0, 100.0, 0.0, cash_component=60.0)

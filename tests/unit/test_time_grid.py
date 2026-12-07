import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cbresearch.pricing.time_grid import (
    build_contract_terms,
    event_aligned_times,
    event_times,
    uniform_times,
)
from tests.fixtures import contracts as fx


@given(st.integers(1, 400))
def test_coupons_are_conserved_on_any_uniform_grid(n: int) -> None:
    b = fx.CALLABLE_PUTABLE
    terms = build_contract_terms(b, uniform_times(b.maturity, n))
    assert terms.coupon.sum() == pytest.approx(sum(b.coupons.amounts))


@given(st.integers(1, 400))
def test_single_put_date_is_active_at_exactly_one_node(n: int) -> None:
    b = fx.CALLABLE_PUTABLE
    terms = build_contract_terms(b, uniform_times(b.maturity, n))
    assert np.isfinite(terms.put_price).sum() == 1


def test_aligned_terms_on_uniform_grid() -> None:
    b = fx.CALLABLE_PUTABLE
    terms = build_contract_terms(b, uniform_times(b.maturity, 100))
    assert terms.n_steps == 100
    # coupons every 10 steps of 0.05
    assert np.flatnonzero(terms.coupon).tolist() == list(range(10, 101, 10))
    # call from t = 2 (step 40), dirty = 110 + accrued; exercise is ex-coupon on a
    # coupon date (accrued 0 there), the coupon being added after the decision
    assert np.isnan(terms.call_price[39])
    assert terms.call_price[40] == pytest.approx(110.0)
    assert terms.call_price[45] == pytest.approx(111.0)
    assert terms.call_price[49] == pytest.approx(111.8)
    # put at t = 3 only (step 60), on a coupon date: clean price
    assert np.flatnonzero(np.isfinite(terms.put_price)).tolist() == [60]
    assert terms.put_price[60] == pytest.approx(105.0)
    # at maturity the final coupon belongs to the redemption amount
    assert terms.accrued[100] == pytest.approx(2.0)
    assert terms.call_price[100] == pytest.approx(112.0)
    assert terms.can_convert.all()
    assert (terms.call_trigger == 0.0).all()


def test_european_conversion_only_at_last_node() -> None:
    b = fx.COUPON_EUROPEAN
    terms = build_contract_terms(b, uniform_times(b.maturity, 7))
    assert np.flatnonzero(terms.can_convert).tolist() == [7]


def test_soft_call_trigger_level() -> None:
    from cbresearch.instruments import CallSchedule, ConvertibleBond, ExercisePeriod

    b = ConvertibleBond(5.0, 2.0, calls=CallSchedule((ExercisePeriod(1.0, 5.0, 100.0, 1.3),)))
    terms = build_contract_terms(b, uniform_times(5.0, 10))
    assert terms.call_trigger[-1] == pytest.approx(1.3 * 50.0)


def test_event_aligned_grid_contains_all_events() -> None:
    b = fx.CALLABLE_PUTABLE
    ev = event_times(b)
    assert ev[0] == 0.0
    assert ev[-1] == b.maturity
    for n in (7, 33, 100):
        grid = event_aligned_times(b, n)
        assert np.all(np.diff(grid) > 0)
        assert np.all(np.diff(grid) <= b.maturity / n + 1e-12)
        for e in ev:
            assert np.min(np.abs(grid - e)) < 1e-12


def test_invalid_grid_raises() -> None:
    with pytest.raises(ValueError, match="start at 0"):
        build_contract_terms(fx.CALLABLE, np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="increasing"):
        build_contract_terms(fx.CALLABLE, np.array([0.0, 3.0, 2.0, 5.0]))

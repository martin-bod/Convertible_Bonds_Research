from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cbresearch.core import ValidationError
from cbresearch.instruments import (
    CallSchedule,
    ConversionWindow,
    CouponPeriod,
    CouponSchedule,
    ExercisePeriod,
    PutSchedule,
    year_fraction,
)


def test_year_fraction_act365f() -> None:
    assert year_fraction(date(2026, 1, 1), date(2027, 1, 1)) == pytest.approx(365 / 365)
    assert year_fraction(date(2028, 1, 1), date(2029, 1, 1)) == pytest.approx(366 / 365)
    assert year_fraction(date(2027, 1, 1), date(2026, 1, 1)) < 0


def test_regular_schedule_on_coupon_date() -> None:
    s = CouponSchedule.regular(5.0, 0.04, 2, 100.0)
    assert len(s.periods) == 10
    assert s.payment_times == pytest.approx([0.5 * k for k in range(1, 11)])
    assert all(a == pytest.approx(2.0) for a in s.amounts)
    assert s.accrued_interest(0.0) == 0.0


def test_regular_schedule_mid_period_has_accrued_at_valuation() -> None:
    s = CouponSchedule.regular(4.75, 0.04, 2, 100.0)
    assert s.periods[0].start == pytest.approx(-0.25)
    assert s.accrued_interest(0.0) == pytest.approx(1.0)  # half of a 2.0 coupon


def test_accrued_is_full_coupon_on_payment_date_and_zero_just_after() -> None:
    s = CouponSchedule.regular(2.0, 0.06, 1, 100.0)
    assert s.accrued_interest(1.0) == pytest.approx(6.0)
    assert s.accrued_interest(1.0 + 1e-9) == pytest.approx(0.0, abs=1e-6)
    assert s.accrued_interest(1.5) == pytest.approx(3.0)
    assert s.coupon_at(1.0) == 6.0
    assert s.coupon_at(1.2) == 0.0


def test_zero_rate_gives_empty_schedule() -> None:
    assert CouponSchedule.regular(5.0, 0.0, 2).periods == ()


def test_rolled_schedule_drops_paid_coupons() -> None:
    s = CouponSchedule.regular(5.0, 0.04, 2).rolled(0.5)
    assert len(s.periods) == 9
    assert s.payment_times[0] == pytest.approx(0.5)
    assert s.periods[0].start == pytest.approx(0.0)


@given(st.floats(0.01, 30.0), st.floats(0.0, 0.2), st.sampled_from([1, 2, 4, 12]))
def test_regular_schedule_invariants(maturity: float, rate: float, freq: int) -> None:
    s = CouponSchedule.regular(maturity, rate, freq)
    if rate == 0.0:
        assert s.periods == ()
        return
    assert s.payment_times[-1] == pytest.approx(maturity)
    assert all(t > 0 for t in s.payment_times)
    assert 0.0 <= s.accrued_interest(0.0) <= s.amounts[0] + 1e-12


@pytest.mark.parametrize(
    "build",
    [
        lambda: CouponPeriod(1.0, 1.0, 1.0),
        lambda: CouponPeriod(0.0, 1.0, -1.0),
        lambda: CouponSchedule((CouponPeriod(0.5, 1.0, 1.0), CouponPeriod(0.0, 0.5, 1.0))),
        lambda: CouponSchedule((CouponPeriod(-1.0, 0.0, 1.0),)),
        lambda: ExercisePeriod(2.0, 1.0, 100.0),
        lambda: ExercisePeriod(1.0, 2.0, 0.0),
        lambda: ExercisePeriod(1.0, 2.0, 100.0, trigger=-1.0),
        lambda: CallSchedule((ExercisePeriod(0.0, 2.0, 100.0), ExercisePeriod(1.0, 3.0, 100.0))),
        lambda: PutSchedule((ExercisePeriod(1.0, 1.0, 100.0, trigger=1.3),)),
        lambda: ConversionWindow(2.0, 1.0),
        lambda: CouponSchedule.regular(5.0, 0.04, 0),
        lambda: CouponPeriod(float("nan"), 1.0, 1.0),
    ],
)
def test_invalid_schedules_raise(build: object) -> None:
    with pytest.raises(ValidationError):
        build()  # type: ignore[operator]


def test_exercise_periods_activity_and_roll() -> None:
    calls = CallSchedule((ExercisePeriod(1.0, 2.0, 110.0), ExercisePeriod(3.0, 4.0, 105.0)))
    assert calls.active_period(0.5) is None
    assert calls.active_period(1.0) is not None
    assert calls.active_period(3.5).price == 105.0  # type: ignore[union-attr]
    rolled = calls.rolled(2.5)
    assert len(rolled.periods) == 1
    assert rolled.periods[0].start == pytest.approx(0.5)
    rolled_inside = calls.rolled(1.5)
    assert rolled_inside.periods[0].start == 0.0
    assert ConversionWindow(1.0, 3.0).rolled(2.0) == ConversionWindow(0.0, 1.0)

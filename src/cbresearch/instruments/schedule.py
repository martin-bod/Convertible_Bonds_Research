"""Contract schedules: coupons, call and put periods, conversion window.

Time convention
---------------
Every time is a **year fraction measured from the valuation date** (``t = 0``).
Times before the valuation date are negative; this is only needed for the start
of the current coupon period, which drives the accrued interest at ``t = 0``.
Use :func:`year_fraction` to convert calendar dates (ACT/365F).
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.validation import (
    require_finite,
    require_int_at_least,
    require_non_negative,
    require_positive,
    require_strictly_increasing,
)

_TIME_TOL = 1e-12


def year_fraction(start: date, end: date) -> float:
    """Return the ACT/365F year fraction between two dates (negative if ``end < start``)."""
    return (end - start).days / 365.0


# --------------------------------------------------------------------------- coupons


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    """One coupon period ``(start, end]`` paying ``amount`` at ``end``.

    Interest accrues linearly in time over the period.
    """

    start: float
    end: float
    amount: float

    def __post_init__(self) -> None:
        require_finite("CouponPeriod.start", self.start)
        require_finite("CouponPeriod.end", self.end)
        require_non_negative("CouponPeriod.amount", self.amount)
        if self.end <= self.start:
            raise ValidationError("CouponPeriod.end must be after CouponPeriod.start")


@dataclass(frozen=True, slots=True)
class CouponSchedule:
    """Ordered, contiguous-or-not list of coupon periods with payment dates > 0."""

    periods: tuple[CouponPeriod, ...] = ()

    def __post_init__(self) -> None:
        require_strictly_increasing("coupon payment times", [p.end for p in self.periods])
        for prev, nxt in zip(self.periods, self.periods[1:], strict=False):
            if nxt.start < prev.end - _TIME_TOL:
                raise ValidationError("coupon periods must not overlap")
        if self.periods and self.periods[0].end <= 0.0:
            raise ValidationError("coupon payment times must be > 0 (after valuation date)")

    @classmethod
    def regular(
        cls, maturity: float, annual_rate: float, frequency: int, face: float = 100.0
    ) -> "CouponSchedule":
        """Build a regular fixed-rate schedule rolled backward from ``maturity``.

        Payments are ``face · annual_rate / frequency`` at ``maturity − k/frequency``
        for every ``k`` such that the payment time is ``> 0``. The first period may
        start before the valuation date (accrued interest at ``t = 0``).
        """
        require_positive("maturity", maturity)
        require_non_negative("annual_rate", annual_rate)
        require_int_at_least("frequency", frequency, 1)
        require_positive("face", face)
        if annual_rate == 0.0:
            return cls(())
        tau = 1.0 / frequency
        amount = face * annual_rate / frequency
        ends: list[float] = []
        k = 0
        while True:
            t = maturity - k * tau
            if t <= _TIME_TOL:
                break
            ends.append(t)
            k += 1
        ends.reverse()
        return cls(tuple(CouponPeriod(e - tau, e, amount) for e in ends))

    @property
    def payment_times(self) -> tuple[float, ...]:
        """Payment times of the coupons."""
        return tuple(p.end for p in self.periods)

    @property
    def amounts(self) -> tuple[float, ...]:
        """Coupon amounts."""
        return tuple(p.amount for p in self.periods)

    def accrued_interest(self, t: float) -> float:
        """Interest accrued at time ``t``.

        The period ``(start, end]`` containing ``t`` is used, so at a payment time
        the accrued interest equals the full coupon (the coupon is still attached).
        Returns 0 if ``t`` is in no period.
        """
        for p in self.periods:
            if p.start < t <= p.end + _TIME_TOL:
                return p.amount * min(1.0, (t - p.start) / (p.end - p.start))
        return 0.0

    def coupon_at(self, t: float) -> float:
        """Amount of the coupon paid exactly at ``t`` (0 if none)."""
        for p in self.periods:
            if abs(p.end - t) <= _TIME_TOL:
                return p.amount
        return 0.0

    def rolled(self, dt: float) -> "CouponSchedule":
        """Age the schedule by ``dt``: shift times and drop coupons paid at or before ``dt``."""
        return CouponSchedule(
            tuple(
                CouponPeriod(p.start - dt, p.end - dt, p.amount)
                for p in self.periods
                if p.end - dt > _TIME_TOL
            )
        )


# --------------------------------------------------------------------------- call / put


@dataclass(frozen=True, slots=True)
class ExercisePeriod:
    """A closed interval ``[start, end]`` during which a call or put can be exercised.

    ``start == end`` describes a single exercise date (typical for puts).

    Parameters
    ----------
    start, end
        Exercise window, in years from the valuation date.
    price
        **Clean** exercise price per bond. The cash actually paid is
        ``price + accrued interest``.
    trigger
        Calls only. Soft-call trigger as a fraction of the conversion price
        (e.g. ``1.3`` means callable only if ``S >= 1.3 · face / κ``). Version 1
        applies it as an instantaneous condition on ``S``; the usual "20 out of 30
        days" path dependence is **not** modelled.
    """

    start: float
    end: float
    price: float
    trigger: float | None = None

    def __post_init__(self) -> None:
        require_finite("ExercisePeriod.start", self.start)
        require_finite("ExercisePeriod.end", self.end)
        require_positive("ExercisePeriod.price", self.price)
        if self.end < self.start:
            raise ValidationError("ExercisePeriod.end must be >= start")
        if self.trigger is not None:
            require_positive("ExercisePeriod.trigger", self.trigger)

    def is_active(self, t: float) -> bool:
        """Whether ``t`` lies in ``[start, end]``."""
        return self.start - _TIME_TOL <= t <= self.end + _TIME_TOL


def _check_periods(name: str, periods: Sequence[ExercisePeriod]) -> None:
    for prev, nxt in itertools.pairwise(periods):
        if nxt.start <= prev.end + _TIME_TOL:
            raise ValidationError(f"{name} periods must be sorted and non-overlapping")


@dataclass(frozen=True, slots=True)
class CallSchedule:
    """Issuer call periods."""

    periods: tuple[ExercisePeriod, ...] = ()

    def __post_init__(self) -> None:
        _check_periods("call", self.periods)

    def active_period(self, t: float) -> ExercisePeriod | None:
        """Return the call period active at ``t``, if any."""
        return next((p for p in self.periods if p.is_active(t)), None)

    def rolled(self, dt: float) -> "CallSchedule":
        """Age by ``dt``: shift times and drop periods that ended before ``dt``."""
        return CallSchedule(_roll_periods(self.periods, dt))


@dataclass(frozen=True, slots=True)
class PutSchedule:
    """Holder put periods (single dates when ``start == end``)."""

    periods: tuple[ExercisePeriod, ...] = ()

    def __post_init__(self) -> None:
        _check_periods("put", self.periods)
        if any(p.trigger is not None for p in self.periods):
            raise ValidationError("puts do not support a trigger")

    def active_period(self, t: float) -> ExercisePeriod | None:
        """Return the put period active at ``t``, if any."""
        return next((p for p in self.periods if p.is_active(t)), None)

    def rolled(self, dt: float) -> "PutSchedule":
        """Age by ``dt``: shift times and drop periods that ended before ``dt``."""
        return PutSchedule(_roll_periods(self.periods, dt))


def _roll_periods(periods: Sequence[ExercisePeriod], dt: float) -> tuple[ExercisePeriod, ...]:
    out = []
    for p in periods:
        if p.end - dt < -_TIME_TOL:
            continue
        out.append(ExercisePeriod(max(p.start - dt, 0.0), max(p.end - dt, 0.0), p.price, p.trigger))
    return tuple(out)


# --------------------------------------------------------------------------- conversion


@dataclass(frozen=True, slots=True)
class ConversionWindow:
    """Closed interval ``[start, end]`` during which the holder may convert.

    ``ConversionWindow(T, T)`` gives a European conversion right.
    """

    start: float
    end: float

    def __post_init__(self) -> None:
        require_finite("ConversionWindow.start", self.start)
        require_finite("ConversionWindow.end", self.end)
        if self.end < self.start:
            raise ValidationError("ConversionWindow.end must be >= start")

    def is_active(self, t: float) -> bool:
        """Whether conversion is allowed at ``t``."""
        return self.start - _TIME_TOL <= t <= self.end + _TIME_TOL

    def rolled(self, dt: float) -> "ConversionWindow":
        """Shift the window by ``dt`` (clipped at 0)."""
        return ConversionWindow(max(self.start - dt, 0.0), max(self.end - dt, 0.0))


__all__ = [
    "CallSchedule",
    "ConversionWindow",
    "CouponPeriod",
    "CouponSchedule",
    "ExercisePeriod",
    "PutSchedule",
    "year_fraction",
]

r"""Discrete cash dividends.

A :class:`DividendSchedule` lists cash dividends per share, each with its ex-dividend
time in years from the valuation date. Across an ex-date the share drops by the
amount, so a contract written on the share satisfies the jump condition

.. math::

    V(S, t_d^-) = V(S - D, t_d^+),

with the exercise rights applied on both sides: at ``t_d^+`` on the ex-dividend
share and at ``t_d^-`` on the cum-dividend one, which is when converting to collect
the dividend pays. The share price after the drop is floored at 0 (a dividend larger
than the share price is not paid in full).

The trees use instead the **escrowed dividend** model: the lattice is built on
``S* = S − PV(future dividends)`` and every node adds back the present value of the
dividends still to come (see :func:`escrowed_spot`).
"""

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.market.curves import DiscountCurve

_TIME_TOL = 1e-10


@dataclass(frozen=True, slots=True)
class CashDividend:
    """Cash dividend per share ``amount`` going ex at ``time`` (years)."""

    time: float
    amount: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.time):
            raise ValidationError("dividend time must be finite")
        if not (math.isfinite(self.amount) and self.amount >= 0.0):
            raise ValidationError("dividend amount must be finite and >= 0")


@dataclass(frozen=True, slots=True)
class DividendSchedule:
    """Cash dividends sorted by ex-date (empty by default)."""

    dividends: tuple[CashDividend, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        times = [d.time for d in self.dividends]
        if any(b <= a for a, b in itertools.pairwise(times)):
            raise ValidationError("dividend ex-dates must be strictly increasing")

    @classmethod
    def from_pairs(cls, pairs: list[tuple[float, float]]) -> "DividendSchedule":
        """Build from ``(time, amount)`` pairs (sorted here; zero amounts dropped)."""
        items = sorted((float(t), float(a)) for t, a in pairs if a > 0.0)
        return cls(tuple(CashDividend(t, a) for t, a in items))

    @classmethod
    def regular(
        cls, amount: float, first: float, frequency: int, horizon: float
    ) -> "DividendSchedule":
        """``amount`` every ``1/frequency`` years from ``first`` up to ``horizon``."""
        if frequency < 1:
            raise ValidationError("dividend frequency must be >= 1")
        out, t = [], first
        while t <= horizon + _TIME_TOL:
            if t > _TIME_TOL:
                out.append(CashDividend(t, amount))
            t += 1.0 / frequency
        return cls(tuple(out))

    def __len__(self) -> int:
        return len(self.dividends)

    @property
    def times(self) -> tuple[float, ...]:
        """Ex-dividend times."""
        return tuple(d.time for d in self.dividends)

    @property
    def amounts(self) -> tuple[float, ...]:
        """Cash amounts per share."""
        return tuple(d.amount for d in self.dividends)

    def within(self, start: float, end: float) -> "DividendSchedule":
        """Dividends with ``start < time <= end``."""
        return DividendSchedule(
            tuple(d for d in self.dividends if start + _TIME_TOL < d.time <= end + _TIME_TOL)
        )

    def amount_at(self, t: float) -> float:
        """Total amount going ex at ``t`` (0 if none)."""
        return sum(d.amount for d in self.dividends if abs(d.time - t) <= 1e-9)

    def present_value(
        self, rate: float | DiscountCurve, start: float = 0.0, end: float = math.inf
    ) -> float:
        """Value at ``start`` of the dividends with ``start < time <= end``.

        ``rate`` is a flat continuously compounded rate or a discount curve.
        """
        if not isinstance(rate, (int, float)):
            d0 = rate.discount_factor(start)
            return sum(
                d.amount * rate.discount_factor(d.time) / d0
                for d in self.within(start, end).dividends
            )
        return sum(
            d.amount * math.exp(-rate * (d.time - start)) for d in self.within(start, end).dividends
        )

    def scaled(self, factor: float) -> "DividendSchedule":
        """Every amount multiplied by ``factor``."""
        return DividendSchedule(
            tuple(CashDividend(d.time, d.amount * factor) for d in self.dividends)
        )

    def capped(self, cap: float) -> "DividendSchedule":
        """Every amount capped at ``cap`` (threshold dividend protection)."""
        return DividendSchedule(
            tuple(CashDividend(d.time, min(d.amount, cap)) for d in self.dividends)
        )

    def rolled(self, dt: float) -> "DividendSchedule":
        """Shift by ``dt`` and drop the dividends already gone ex."""
        return DividendSchedule(
            tuple(
                CashDividend(d.time - dt, d.amount)
                for d in self.dividends
                if d.time - dt > _TIME_TOL
            )
        )

    def annual_yield(self, spot: float, horizon: float = 1.0) -> float:
        """Continuous yield equivalent to the dividends of the first ``horizon`` years."""
        paid = sum(self.within(0.0, horizon).amounts)
        return math.log1p(paid / spot) / horizon


def ex_dividend_values(spots: FloatArray, values: FloatArray, amount: float) -> FloatArray:
    """Jump condition ``V(S, t⁻) = V(S − D, t⁺)`` on a grid of increasing ``spots``.

    ``values`` holds ``V(·, t⁺)``. The value at ``S − D`` is interpolated linearly in
    ``S``; below the first node (and for ``S <= D``) it is the first node's value.
    """
    if amount <= 0.0:
        return values
    target = np.maximum(spots - amount, 0.0)
    out: FloatArray = np.interp(target, spots, values)
    return out


def escrowed_spot(
    spot: float, dividends: DividendSchedule, rate: float | DiscountCurve, horizon: float
) -> float:
    """``S − PV(dividends up to horizon)``, the spot of the escrowed dividend model.

    ``rate`` is a flat rate or the risk-free discount curve.
    """
    s = spot - dividends.present_value(rate, 0.0, horizon)
    if s <= 0.0:
        raise ValidationError("present value of the dividends exceeds the spot")
    return s


__all__ = [
    "CashDividend",
    "DividendSchedule",
    "escrowed_spot",
    "ex_dividend_values",
]

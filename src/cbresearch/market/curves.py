r"""Discount curves and term structures.

All rates are continuously compounded. A curve is described by its integrated
short rate ``I(t) = ∫₀ᵗ f(u) du = z(t)·t``, which gives

* the discount factor ``P(0, t) = e^{−I(t)}``,
* the zero rate ``z(t) = I(t)/t``,
* the forward rate over ``[t₀, t₁]``: ``(I(t₁) − I(t₀))/(t₁ − t₀)``.

:class:`FlatCurve` has ``I(t) = r·t``. :class:`ZeroCurve` interpolates ``I``
linearly between its pillars (``(0, 0)`` included), which makes the forward rate
piecewise flat between pillars ("raw" interpolation: no spurious forward
oscillations). The zero rate is flat before the first pillar and after the last.

The same classes describe a **credit spread** term structure: the "rate" is then
the zero spread ``s(t)``, and the risky discount factor is
``P(0, t)·e^{−s(t)·t}`` (:class:`SpreadedCurve`). The pricers step through time with
the forward rate and forward spread of each time step (see
:meth:`cbresearch.market.market_data.MarketData.forward_rates`).

Times before 0 (the extra lattice levels used for Greeks) extend the first
forward rate backwards.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, overload, runtime_checkable

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_finite

_TINY = 1e-12


@runtime_checkable
class DiscountCurve(Protocol):
    """Anything that returns discount factors for times in years."""

    @overload
    def discount_factor(self, t: float) -> float: ...
    @overload
    def discount_factor(self, t: FloatArray) -> FloatArray: ...
    def discount_factor(self, t: float | FloatArray) -> float | FloatArray:
        """Return the discount factor ``P(0, t)``."""
        ...


@runtime_checkable
class TermStructure(DiscountCurve, Protocol):
    """A rate (or spread) curve the pricers can step through."""

    def integrated(self, t: FloatArray) -> FloatArray:
        """Return ``I(t) = z(t)·t``, the integral of the forward rate from 0 to ``t``."""
        ...

    def zero_rate(self, t: float) -> float:
        """Return the zero rate ``z(t)``."""
        ...

    def forward_rate(self, t0: float, t1: float) -> float:
        """Return the forward rate over ``[t0, t1]``."""
        ...

    def forward_rates(self, times: FloatArray) -> FloatArray:
        """Return the forward rate over each interval of ``times``."""
        ...

    def shifted(self, shift: float) -> "TermStructure":
        """Return the curve with every zero rate moved by ``shift``."""
        ...

    def rolled(self, dt: float) -> "TermStructure":
        """Return the curve seen ``dt`` years later (same forward rates)."""
        ...


class _Integrated:
    """Shared methods of the curves defined by :meth:`integrated`."""

    __slots__ = ()

    def integrated(self, t: FloatArray) -> FloatArray:  # pragma: no cover - overridden
        raise NotImplementedError

    @overload
    def discount_factor(self, t: float) -> float: ...
    @overload
    def discount_factor(self, t: FloatArray) -> FloatArray: ...
    def discount_factor(self, t: float | FloatArray) -> float | FloatArray:
        """Return ``exp(−I(t))``."""
        if isinstance(t, np.ndarray):
            out: FloatArray = np.exp(-self.integrated(t))
            return out
        return float(np.exp(-self.integrated(np.array([float(t)]))[0]))

    def zero_rate(self, t: float) -> float:
        """Return ``I(t)/t`` (the short rate at ``t = 0``)."""
        if t <= _TINY:
            return self.forward_rate(0.0, _TINY)
        return float(self.integrated(np.array([t]))[0]) / t

    def forward_rate(self, t0: float, t1: float) -> float:
        """Return ``(I(t1) − I(t0))/(t1 − t0)``."""
        if t1 - t0 <= _TINY:
            t1 = t0 + 1e-6
        i0, i1 = self.integrated(np.array([t0, t1]))
        return float((i1 - i0) / (t1 - t0))

    def forward_rates(self, times: FloatArray) -> FloatArray:
        """Return the forward rate over each interval of ``times`` (``len − 1`` values)."""
        t = np.asarray(times, dtype=np.float64)
        dt = np.diff(t)
        if np.any(dt <= 0.0):
            raise ValidationError("times must be strictly increasing")
        out: FloatArray = np.diff(self.integrated(t)) / dt
        return out


@dataclass(frozen=True, slots=True)
class FlatCurve(_Integrated):
    """Flat curve with continuously compounded rate ``rate``: ``P(0, t) = exp(-rate·t)``."""

    rate: float

    def __post_init__(self) -> None:
        require_finite("rate", self.rate)

    def integrated(self, t: FloatArray) -> FloatArray:
        """Return ``rate·t``."""
        out: FloatArray = self.rate * np.asarray(t, dtype=np.float64)
        return out

    @overload
    def discount_factor(self, t: float) -> float: ...
    @overload
    def discount_factor(self, t: FloatArray) -> FloatArray: ...
    def discount_factor(self, t: float | FloatArray) -> float | FloatArray:
        """Return ``exp(-rate·t)``."""
        if isinstance(t, np.ndarray):
            return np.exp(-self.rate * t)
        return float(np.exp(-self.rate * float(t)))

    def zero_rate(self, t: float) -> float:
        """Return ``rate``."""
        return self.rate

    def forward_rate(self, t0: float, t1: float) -> float:
        """Return ``rate``."""
        return self.rate

    def forward_rates(self, times: FloatArray) -> FloatArray:
        """Return ``rate`` for each interval of ``times``."""
        return np.full(len(times) - 1, self.rate)

    def shifted(self, shift: float) -> "FlatCurve":
        """Return the flat curve at ``rate + shift``."""
        return FlatCurve(self.rate + shift)

    def rolled(self, dt: float) -> "FlatCurve":
        """Return the same curve (a flat curve does not roll)."""
        return self


@dataclass(frozen=True, slots=True)
class ZeroCurve(_Integrated):
    """Zero-rate curve on pillars ``times`` (years, increasing) with zero rates ``rates``.

    ``I(t) = z(t)·t`` is linear between pillars (piecewise-flat forwards), the zero
    rate is flat before the first pillar and after the last one.
    """

    times: tuple[float, ...]
    rates: tuple[float, ...]

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=np.float64)
        z = np.asarray(self.rates, dtype=np.float64)
        if t.ndim != 1 or len(t) == 0 or t.shape != z.shape:
            raise ValidationError("a zero curve needs as many rates as pillars (at least 1)")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(z))):
            raise ValidationError("zero curve pillars and rates must be finite")
        if t[0] <= 0.0 or np.any(np.diff(t) <= 0.0):
            raise ValidationError("zero curve pillars must be positive and increasing")
        object.__setattr__(self, "times", tuple(float(x) for x in t))
        object.__setattr__(self, "rates", tuple(float(x) for x in z))

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[float, float]]) -> "ZeroCurve":
        """Build from ``(time, zero rate)`` pairs in any order."""
        ordered = sorted(pairs)
        if not ordered:
            raise ValidationError("a zero curve needs at least one pillar")
        times, rates = zip(*ordered, strict=True)
        return cls(tuple(times), tuple(rates))

    def integrated(self, t: FloatArray) -> FloatArray:
        """Return ``I(t)``, linear between ``(0, 0)`` and the pillars ``(tᵢ, zᵢtᵢ)``."""
        x = np.asarray(t, dtype=np.float64)
        T = np.asarray(self.times)
        Z = np.asarray(self.rates)
        inside = np.interp(x, np.concatenate(([0.0], T)), np.concatenate(([0.0], Z * T)))
        out: FloatArray = np.where(x < 0.0, Z[0] * x, np.where(x > T[-1], Z[-1] * x, inside))
        return out

    def shifted(self, shift: float) -> "ZeroCurve":
        """Return the curve with every zero rate moved by ``shift`` (parallel shift)."""
        return ZeroCurve(self.times, tuple(z + shift for z in self.rates))

    def rolled(self, dt: float) -> "ZeroCurve":
        """Curve seen ``dt`` years later: ``I'(t) = I(t + dt) − I(dt)`` on the pillars left."""
        if dt == 0.0:
            return self
        T = np.asarray(self.times)
        live = T - dt > _TINY
        if not np.any(live):
            return ZeroCurve((1.0,), (self.rates[-1],))
        t_new = T[live] - dt
        i_dt = float(self.integrated(np.array([dt]))[0])
        z_new = (self.integrated(T[live]) - i_dt) / t_new
        return ZeroCurve(tuple(t_new), tuple(z_new))


@dataclass(frozen=True, slots=True)
class SpreadedCurve(_Integrated):
    """Risky curve: a risk-free curve plus a zero-spread curve, ``I = I_r + I_s``."""

    base: TermStructure
    spread: TermStructure

    def integrated(self, t: FloatArray) -> FloatArray:
        """Return ``I_r(t) + I_s(t)``."""
        out: FloatArray = self.base.integrated(t) + self.spread.integrated(t)
        return out

    def shifted(self, shift: float) -> "SpreadedCurve":
        """Shift the spread part."""
        return SpreadedCurve(self.base, self.spread.shifted(shift))

    def rolled(self, dt: float) -> "SpreadedCurve":
        """Roll both parts."""
        return SpreadedCurve(self.base.rolled(dt), self.spread.rolled(dt))


__all__ = ["DiscountCurve", "FlatCurve", "SpreadedCurve", "TermStructure", "ZeroCurve"]

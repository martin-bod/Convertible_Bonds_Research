r"""Contingent conversion and make-whole clauses.

Contingent conversion (CoCo)
    Most US convertibles may only be converted before a *free conversion date* if a
    market condition holds, typically the share closing at or above 130% (or 150%)
    of the conversion price on 20 of the last 30 trading days of the previous
    quarter. :class:`ContingentConversion` applies the price condition
    **instantaneously**: before ``until``, voluntary conversion needs
    ``S >= trigger · conversion price``. The averaging window, the quarterly
    look-back and the parity (98%) and corporate-event conditions are not modelled.
    A bond called for redemption can always be converted.

Make-whole
    On a *make-whole fundamental change* (takeover, delisting, and in many recent
    deals the issuer's own call notice), a holder who converts gets **additional
    shares** per bond, read in a table of stock prices against effective dates
    (indenture "make-whole" table). Between two prices or two dates the number is
    interpolated linearly; above the highest or below the lowest stock price of the
    table no shares are added. :class:`MakeWholeTable` holds the table per bond of
    the pricing face; ``on_call`` says whether a call notice is a make-whole event.
"""

from dataclasses import dataclass

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_finite, require_positive


@dataclass(frozen=True, slots=True)
class ContingentConversion:
    """Share price condition on voluntary conversion before ``until``.

    Parameters
    ----------
    trigger
        Fraction of the conversion price (``1.3`` for 130%).
    until
        Time (years from the valuation date) from which conversion is free.
    quarter_start
        A calendar quarter boundary (years, may be negative). The Monte Carlo
        pricer tests the condition over the last trading days of each quarter
        ``quarter_start + k/4``; the other pricers ignore it.
    """

    trigger: float
    until: float
    quarter_start: float = 0.0

    def __post_init__(self) -> None:
        require_positive("ContingentConversion.trigger", self.trigger)
        require_finite("ContingentConversion.until", self.until)
        require_finite("ContingentConversion.quarter_start", self.quarter_start)

    def is_active(self, t: float) -> bool:
        """Whether the condition applies at ``t`` (strictly before ``until``)."""
        return t < self.until - 1e-12

    def rolled(self, dt: float) -> "ContingentConversion":
        """Shift by ``dt``."""
        return ContingentConversion(self.trigger, self.until - dt, self.quarter_start - dt)


@dataclass(frozen=True, slots=True)
class MakeWholeTable:
    """Additional shares per bond on a make-whole event (see the module docstring).

    Parameters
    ----------
    stock_prices
        Column headings, increasing.
    times
        Effective dates as years from the valuation date (may be negative), increasing.
    additional_shares
        ``additional_shares[i][j]``: shares per bond at ``times[i]`` and
        ``stock_prices[j]``.
    on_call
        Whether the issuer's call notice is a make-whole event for the called bonds.
    """

    stock_prices: tuple[float, ...]
    times: tuple[float, ...]
    additional_shares: tuple[tuple[float, ...], ...]
    on_call: bool = False

    def __post_init__(self) -> None:
        p, t = np.array(self.stock_prices), np.array(self.times)
        if len(p) < 1 or np.any(np.diff(p) <= 0.0) or np.any(p <= 0.0):
            raise ValidationError("make-whole stock prices must be positive and increasing")
        if len(t) < 1 or np.any(np.diff(t) <= 0.0):
            raise ValidationError("make-whole dates must be increasing")
        a = np.array(self.additional_shares, dtype=np.float64)
        if a.shape != (len(t), len(p)) or np.any(a < 0.0):
            raise ValidationError("make-whole table must be (dates × prices) and >= 0")

    def additional(self, t: float, spots: FloatArray | float) -> FloatArray:
        """Additional shares per bond at time ``t`` for each share price."""
        s = np.atleast_1d(np.asarray(spots, dtype=np.float64))
        p = np.array(self.stock_prices)
        rows = np.array(self.additional_shares, dtype=np.float64)
        times = np.array(self.times)
        if t <= times[0]:
            row = rows[0]
        elif t >= times[-1]:
            row = rows[-1]
        else:
            i = int(np.searchsorted(times, t))
            w = (t - times[i - 1]) / (times[i] - times[i - 1])
            row = (1.0 - w) * rows[i - 1] + w * rows[i]
        out: FloatArray = np.where((s < p[0]) | (s > p[-1]), 0.0, np.interp(s, p, row))
        return out

    def rolled(self, dt: float) -> "MakeWholeTable":
        """Shift the effective dates by ``dt``."""
        return MakeWholeTable(
            self.stock_prices,
            tuple(x - dt for x in self.times),
            self.additional_shares,
            self.on_call,
        )


__all__ = ["ContingentConversion", "MakeWholeTable"]

r"""Implied volatility surface from listed options, and the volatility of a convertible.

Construction
------------
For each expiry ``T_i`` the forward is ``F_i = S e^{(r − y)T_i}`` (``y = q + b``, see
:mod:`cbresearch.calibration.carry`). Each strike is read from its out-of-the-money
option (puts below the forward, calls above), which are the liquid ones and, for
American options, the ones with the smallest early-exercise premium. When the
out-of-the-money quote is missing, the in-the-money one stands in only near the
forward (``|ln(K/F)| ≤ itm_band``, 5% by default): deep in the money, quotes are
wide and stale and their implied volatility meaningless (a 2-month Amazon put 40%
in the money, quoted 16 above its intrinsic value, read as a 107% volatility). The
implied volatility comes from the American tree (or Black–Scholes for European quotes).

Interpolation (in total variance ``w = σ²T`` against log-moneyness ``k = ln(K/F)``)
    * within an expiry: ``σ`` linear in ``k``, flat beyond the outermost strikes;
    * across expiries: ``w`` linear in ``T`` at fixed ``k``; before the first expiry
      the first slice's volatility, after the last one the last slice's volatility
      (flat extrapolation in volatility).

Linear total variance in ``T`` is free of calendar arbitrage whenever the slices
are; :meth:`VolSurface.calendar_violations` lists the points where the quotes
themselves make ``w`` decrease.

Volatility of a convertible
---------------------------
The pricers take one flat volatility. :func:`convertible_volatility` reads the
surface at the **conversion price** (the strike of the embedded option) and at the
bond's **horizon**: the first holder put date if there is one (the option is then
effectively shorter), else the maturity. Listed options rarely go beyond two or
three years, so long-dated convertibles use the last slice's volatility.
"""

import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from cbresearch.calibration.vanilla import OptionKind, implied_vol
from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_positive
from cbresearch.instruments.convertible import ConvertibleBond


@dataclass(frozen=True, slots=True)
class VolSlice:
    """Implied volatilities of one expiry, against log-moneyness ``k = ln(K/F)``."""

    maturity: float
    forward: float
    strikes: FloatArray
    vols: FloatArray

    def __post_init__(self) -> None:
        require_positive("maturity", self.maturity)
        if len(self.strikes) == 0 or len(self.strikes) != len(self.vols):
            raise ValidationError("a slice needs as many vols as strikes, at least one")
        if np.any(np.diff(self.strikes) <= 0.0):
            raise ValidationError("slice strikes must be increasing")

    @property
    def log_moneyness(self) -> FloatArray:
        """``ln(K/F)`` of the quoted strikes."""
        out: FloatArray = np.log(self.strikes / self.forward)
        return out

    def vol_at_k(self, k: float) -> float:
        """Volatility at log-moneyness ``k`` (linear, flat outside the quotes)."""
        return float(np.interp(k, self.log_moneyness, self.vols))

    def vol(self, strike: float) -> float:
        """Volatility at ``strike``."""
        return self.vol_at_k(math.log(strike / self.forward))


@dataclass(frozen=True, slots=True)
class VolSurface:
    """Implied volatility surface (see the module docstring)."""

    spot: float
    rate: float
    equity_yield: float
    slices: tuple[VolSlice, ...]

    def __post_init__(self) -> None:
        if not self.slices:
            raise ValidationError("a surface needs at least one slice")
        times = [s.maturity for s in self.slices]
        if any(b <= a for a, b in itertools.pairwise(times)):
            raise ValidationError("slices must have increasing maturities")

    @classmethod
    def from_quotes(
        cls,
        quotes: Mapping[float, tuple[Mapping[float, float], Mapping[float, float]]],
        spot: float,
        rate: float,
        equity_yield: float,
        *,
        american: bool = True,
        n_steps: int = 200,
        min_points: int = 3,
        itm_band: float = 0.05,
    ) -> "VolSurface":
        """Build the surface from option mids.

        ``quotes`` maps each maturity (years) to ``(calls, puts)``, each a mapping
        ``strike → mid``. Each strike is read from its out-of-the-money option; the
        in-the-money one is used instead only within ``itm_band`` of the forward in
        log-moneyness. Expiries with fewer than ``min_points`` usable strikes are
        dropped.
        """
        slices = []
        for t in sorted(quotes):
            calls, puts = quotes[t]
            fwd = spot * math.exp((rate - equity_yield) * t)
            points: dict[float, float] = {}
            for strike in sorted(set(calls) | set(puts)):
                otm_put = strike < fwd
                use_put = otm_put
                if strike not in (puts if otm_put else calls):
                    if abs(math.log(strike / fwd)) > itm_band:
                        continue  # deep in the money: no reliable quote
                    use_put = not otm_put
                kind: OptionKind = "put" if use_put else "call"
                book = puts if use_put else calls
                try:
                    points[strike] = implied_vol(
                        kind, book[strike], spot, strike, t, rate, equity_yield,
                        american=american, n_steps=n_steps,
                    )  # fmt: skip
                except ValidationError:
                    continue
            if len(points) >= min_points:
                ks = np.array(sorted(points))
                slices.append(VolSlice(t, fwd, ks, np.array([points[k] for k in ks])))
        if not slices:
            raise ValidationError("no expiry with enough usable quotes")
        return cls(spot, rate, equity_yield, tuple(slices))

    @property
    def maturities(self) -> tuple[float, ...]:
        """Expiries of the slices (years)."""
        return tuple(s.maturity for s in self.slices)

    def forward(self, t: float) -> float:
        """Forward price for maturity ``t``."""
        return self.spot * math.exp((self.rate - self.equity_yield) * t)

    def total_variance(self, strike: float, t: float) -> float:
        """``w(K, t) = σ²(K, t)·t``."""
        require_positive("t", t)
        k = math.log(strike / self.forward(t))
        times = self.maturities
        if t <= times[0]:
            return self.slices[0].vol_at_k(k) ** 2 * t
        if t >= times[-1]:
            return self.slices[-1].vol_at_k(k) ** 2 * t
        i = int(np.searchsorted(times, t))
        a, b = self.slices[i - 1], self.slices[i]
        wa, wb = a.vol_at_k(k) ** 2 * a.maturity, b.vol_at_k(k) ** 2 * b.maturity
        x = (t - a.maturity) / (b.maturity - a.maturity)
        return (1.0 - x) * wa + x * wb

    def vol(self, strike: float, t: float) -> float:
        """Implied volatility at ``(strike, t)``."""
        return math.sqrt(self.total_variance(strike, t) / t)

    def atm_vol(self, t: float) -> float:
        """At-the-forward volatility at ``t``."""
        return self.vol(self.forward(t), t)

    def calendar_violations(
        self, log_moneyness: Iterable[float] = (-0.3, -0.15, 0.0, 0.15, 0.3)
    ) -> list[tuple[float, float, float]]:
        """``(k, T_i, T_{i+1})`` where the total variance of the quotes decreases."""
        out = []
        for k in log_moneyness:
            for a, b in itertools.pairwise(self.slices):
                if b.vol_at_k(k) ** 2 * b.maturity < a.vol_at_k(k) ** 2 * a.maturity - 1e-12:
                    out.append((float(k), a.maturity, b.maturity))
        return out


def convertible_horizon(bond: ConvertibleBond) -> float:
    """Horizon of the embedded option: first holder put date, else maturity."""
    puts = [p.start for p in bond.puts.periods if p.start > 0.0]
    return min(puts) if puts else bond.maturity


def convertible_volatility(surface: VolSurface, bond: ConvertibleBond) -> float:
    """Surface volatility at the conversion price and the bond's horizon."""
    return surface.vol(bond.conversion_price, convertible_horizon(bond))


__all__ = [
    "VolSlice",
    "VolSurface",
    "convertible_horizon",
    "convertible_volatility",
]

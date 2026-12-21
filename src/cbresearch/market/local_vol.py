r"""Local volatility surface ``σ(S, t)`` on a grid of log-moneyness and time.

The surface is stored against the log-moneyness ``k = ln(S/F(t))``, with the
forward ``F(t) = S0 e^{(r − y)t}`` of the options it was calibrated from, so that it
moves with the forward rather than staying at fixed share prices. Values between
grid points are bilinear (linear in ``k`` within a time row, linear in ``t`` between
rows) and flat outside the grid.

It is built by :func:`cbresearch.calibration.local_vol.dupire_local_vol` and
attached to :attr:`cbresearch.market.market_data.MarketData.local_vol`. The PDEs
and Monte Carlo then use ``σ(S, t)``; the trees and closed forms keep the flat
``MarketData.volatility``.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_positive


@dataclass(frozen=True, slots=True, eq=False)
class LocalVolSurface:
    """``σ(S, t)`` from a grid ``sigma[i, j]`` at ``(times[i], log_moneyness[j])``."""

    spot: float
    rate: float
    equity_yield: float
    times: FloatArray
    log_moneyness: FloatArray
    sigma: FloatArray
    clipped: int = 0
    """Grid points where the Dupire formula was floored or capped."""
    shift: float = field(default=0.0)
    """Parallel shift already added to ``sigma`` (see :meth:`shifted`)."""

    def __post_init__(self) -> None:
        require_positive("spot", self.spot)
        t = np.asarray(self.times, dtype=np.float64)
        k = np.asarray(self.log_moneyness, dtype=np.float64)
        s = np.asarray(self.sigma, dtype=np.float64)
        if t.ndim != 1 or k.ndim != 1 or s.shape != (len(t), len(k)) or len(t) == 0:
            raise ValidationError("local vol grid: sigma must have shape (times, strikes)")
        if np.any(np.diff(t) <= 0.0) or np.any(np.diff(k) <= 0.0):
            raise ValidationError("local vol grid axes must be increasing")
        if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
            raise ValidationError("local volatilities must be finite and positive")
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "log_moneyness", k)
        object.__setattr__(self, "sigma", s)

    def forward(self, t: float) -> float:
        """Forward ``F(t)`` of the options the surface comes from."""
        return self.spot * math.exp((self.rate - self.equity_yield) * t)

    def _row(self, i: int, k: FloatArray) -> FloatArray:
        out: FloatArray = np.interp(k, self.log_moneyness, self.sigma[i])
        return out

    def vol(self, spots: FloatArray, t: float) -> FloatArray:
        """``σ(S, t)`` at the share prices ``spots`` (bilinear, flat outside the grid)."""
        s = np.asarray(spots, dtype=np.float64)
        k = np.log(np.maximum(s, 1e-300) / self.forward(t))
        times = self.times
        if t <= times[0]:
            return self._row(0, k)
        if t >= times[-1]:
            return self._row(len(times) - 1, k)
        i = int(np.searchsorted(times, t))
        x = (t - times[i - 1]) / (times[i] - times[i - 1])
        out: FloatArray = (1.0 - x) * self._row(i - 1, k) + x * self._row(i, k)
        return out

    def shifted(self, shift: float) -> "LocalVolSurface":
        """Every local volatility moved by ``shift`` (floored at 1%): Vega bumps."""
        if shift == 0.0:
            return self
        return LocalVolSurface(
            self.spot,
            self.rate,
            self.equity_yield,
            self.times,
            self.log_moneyness,
            np.maximum(self.sigma + shift, 0.01),
            self.clipped,
            self.shift + shift,
        )


__all__ = ["LocalVolSurface"]

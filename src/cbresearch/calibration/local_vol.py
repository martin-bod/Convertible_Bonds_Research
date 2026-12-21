r"""Dupire local volatility from the calibrated implied volatility surface.

Formula
-------
With the total implied variance ``w(k, T) = σ_imp²(k, T)·T`` against the forward
log-moneyness ``k = ln(K/F(T))``, the local variance is (Gatheral 2006, eq. 1.10)

.. math::

    σ_{loc}^2(k, T) = \frac{∂_T w}
        {1 − \frac{k}{w} ∂_k w + \frac14\Big(−\frac14 − \frac1w + \frac{k^2}{w^2}\Big)
         (∂_k w)^2 + \frac12 ∂_{kk} w}.

The numerator is positive without calendar arbitrage, the denominator without
butterfly arbitrage.

Smoothing
---------
The surface of :mod:`cbresearch.calibration.vol_surface` is linear in ``k`` between
quoted strikes: its second derivative is zero between strikes and infinite on them,
useless for Dupire. Each expiry is therefore replaced by a **quadratic smile**
``σ_i(k) = a + bk + ck²`` fitted by least squares to its quotes (a line with two
strikes, flat with one). Outside the quoted range the smile levels off smoothly,
``σ(k) = σ_e + σ'_e L \tanh((k − k_e)/L)`` from the edge ``k_e``: value and slope
are continuous and the wing stays bounded. The width ``L = max(0.25, 2σ_e|σ'_e|T)``
grows with the slope and the total variance at the edge, which keeps the curvature
the wing adds to ``∂_{kk} w`` small enough for the Dupire denominator. (Holding ``σ`` flat, as
the raw surface does, leaves a kink that no local volatility reproduces: on a
3-year option struck 20% in the money it cost 1.4% of the price.) The
total variance is linear in ``T`` between expiries, ``σ_1(k)²T`` before the first
one. After the last expiry ``T_n`` the smile is held in **standardised moneyness**
``k/√T``: ``w = σ_n(k√(T_n/T))²T``. Holding it in ``k`` instead (as the raw surface
does) makes the curvature ``∂_{kk} w`` grow like ``T`` and the Dupire denominator
cross zero within a few years (butterfly arbitrage); in standardised moneyness the
smile flattens with the horizon, as observed. All derivatives are analytic.

Local variances that come out negative or above the cap (arbitrage in the quotes,
or wings beyond any quote) are clipped to ``[floor, cap]``; the number of clipped
grid points is kept in :attr:`LocalVolSurface.clipped`.
"""

import math
from dataclasses import dataclass

import numpy as np

from cbresearch.calibration.vol_surface import VolSlice, VolSurface
from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_positive
from cbresearch.market.local_vol import LocalVolSurface

_WING = 0.25
"""Smallest width ``L`` (in log-moneyness) over which the smile levels off."""
_MIN_SMILE_VOL = 0.01


@dataclass(frozen=True, slots=True)
class SmoothSmile:
    """Quadratic smile ``σ(k) = a + bk + ck²`` on ``[k_lo, k_hi]``, levelling off outside."""

    maturity: float
    coefficients: tuple[float, float, float]
    k_lo: float
    k_hi: float
    wing_lo: float = _WING
    wing_hi: float = _WING
    """Widths ``L`` of the lower and upper wings."""

    @classmethod
    def fit(cls, vol_slice: VolSlice) -> "SmoothSmile":
        """Least-squares fit to the quotes of one expiry."""
        k = vol_slice.log_moneyness
        v = np.asarray(vol_slice.vols, dtype=np.float64)
        degree = min(2, len(k) - 1)
        poly = np.polyfit(k, v, degree) if degree > 0 else np.array([v[0]])
        c = np.zeros(3)
        c[: degree + 1] = poly[::-1]  # increasing powers
        coef = (float(c[0]), float(c[1]), float(c[2]))

        def wing(edge: float) -> float:
            sig = coef[0] + coef[1] * edge + coef[2] * edge**2
            slope = coef[1] + 2.0 * coef[2] * edge
            return max(_WING, 2.0 * abs(sig * slope) * vol_slice.maturity)

        k_lo, k_hi = float(k[0]), float(k[-1])
        return cls(vol_slice.maturity, coef, k_lo, k_hi, wing(k_lo), wing(k_hi))

    def derivatives(self, k: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``σ(k), σ'(k), σ''(k)``, with the ``tanh`` wings outside the quoted range."""
        a, b, c = self.coefficients
        kc = np.clip(k, self.k_lo, self.k_hi)
        sig_e = a + b * kc + c * kc**2
        slope_e = b + 2.0 * c * kc
        width = np.where(k < self.k_lo, self.wing_lo, self.wing_hi)
        th = np.tanh((k - kc) / width)
        sech2 = 1.0 - th**2
        sig = sig_e + slope_e * width * th
        d1 = slope_e * sech2
        d2 = np.where(k == kc, 2.0 * c, -2.0 * slope_e / width * th * sech2)
        return np.maximum(sig, _MIN_SMILE_VOL), d1, d2

    def total_variance(self, k: FloatArray, t: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``w = σ²t`` and its first two ``k`` derivatives at time ``t``."""
        sig, d1, d2 = self.derivatives(k)
        return sig**2 * t, 2.0 * sig * d1 * t, 2.0 * (d1**2 + sig * d2) * t


@dataclass(frozen=True, slots=True)
class SmoothSurface:
    """Implied surface with quadratic smiles (see the module docstring)."""

    spot: float
    rate: float
    equity_yield: float
    smiles: tuple[SmoothSmile, ...]

    @classmethod
    def from_surface(cls, surface: VolSurface) -> "SmoothSurface":
        """Fit every expiry of ``surface``."""
        smiles = tuple(SmoothSmile.fit(s) for s in surface.slices)
        return cls(surface.spot, surface.rate, surface.equity_yield, smiles)

    def forward(self, t: float) -> float:
        """Forward of the options."""
        return self.spot * math.exp((self.rate - self.equity_yield) * t)

    def variance_and_derivatives(
        self, k: FloatArray, t: float
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """``(w, ∂_k w, ∂_kk w, ∂_T w)`` at log-moneyness ``k`` and time ``t > 0``."""
        smiles = self.smiles
        times = [s.maturity for s in smiles]
        if t >= times[-1]:
            # smile held in k/√T: σ(k, t) = σ_n(a k) with a = √(T_n/t)
            last = smiles[-1]
            a_ = math.sqrt(last.maturity / t)
            sig, d1, d2 = last.derivatives(a_ * k)
            w = sig**2 * t
            wk = 2.0 * sig * d1 * a_ * t
            wkk = 2.0 * (d1**2 + sig * d2) * a_**2 * t
            wt = sig**2 - sig * d1 * a_ * k  # ∂_t (σ(a k)² t), with da/dt = −a/(2t)
            return w, wk, wkk, wt
        if t <= times[0]:
            first = smiles[0]
            w, wk, wkk = first.total_variance(k, t)
            sig = first.derivatives(k)[0]
            return w, wk, wkk, sig**2
        i = int(np.searchsorted(times, t, side="right"))
        a, b = smiles[i - 1], smiles[i]
        x = (t - a.maturity) / (b.maturity - a.maturity)
        wa, wka, wkka = a.total_variance(k, a.maturity)
        wb, wkb, wkkb = b.total_variance(k, b.maturity)
        w = (1.0 - x) * wa + x * wb
        return (
            w,
            (1.0 - x) * wka + x * wkb,
            (1.0 - x) * wkka + x * wkkb,
            (wb - wa) / (b.maturity - a.maturity),
        )

    def implied_vol(self, strike: float, t: float) -> float:
        """Smoothed implied volatility at ``(strike, t)``."""
        require_positive("t", t)
        k = np.array([math.log(strike / self.forward(t))])
        w = self.variance_and_derivatives(k, t)[0]
        return math.sqrt(float(w[0]) / t)


def dupire_local_vol(
    surface: VolSurface,
    horizon: float,
    *,
    n_strikes: int = 161,
    steps_per_year: int = 24,
    floor: float = 0.03,
    cap: float = 2.0,
) -> LocalVolSurface:
    """Local volatility grid up to ``horizon`` years from the implied ``surface``.

    The log-moneyness grid spans ``±min(max(1.5, 4·σ_atm·√horizon), 4)`` (flat
    beyond), the time grid has about ``steps_per_year`` rows a year plus every expiry.
    """
    require_positive("horizon", horizon)
    if not 0.0 < floor < cap:
        raise ValidationError("need 0 < floor < cap")
    smooth = SmoothSurface.from_surface(surface)
    t_end = max(horizon, smooth.smiles[-1].maturity)
    atm = smooth.implied_vol(smooth.forward(t_end), t_end)
    k_max = min(max(1.5, 4.0 * atm * math.sqrt(t_end)), 4.0)
    k = np.linspace(-k_max, k_max, n_strikes)
    n_t = max(8, math.ceil(t_end * steps_per_year))
    grid = np.linspace(0.0, t_end, n_t + 1)
    grid[0] = min(1e-4, 0.5 * grid[1])
    # each expiry on the grid, and just after it (the slope ∂_T w jumps there)
    extra = [m for s in smooth.smiles for m in (s.maturity, s.maturity + 1e-6) if m < t_end]
    times = np.unique(np.concatenate((grid, extra)))

    rows = []
    clipped = 0
    for t in times:
        w, wk, wkk, wt = smooth.variance_and_derivatives(k, float(t))
        denom = 1.0 - k / w * wk + 0.25 * (-0.25 - 1.0 / w + k**2 / w**2) * wk**2 + 0.5 * wkk
        with np.errstate(divide="ignore", invalid="ignore"):
            local_var = np.where(denom > 0.0, wt / denom, np.nan)
        bad = ~np.isfinite(local_var) | (local_var < floor**2) | (local_var > cap**2)
        clipped += int(np.sum(bad))
        local_var = np.where(np.isfinite(local_var), local_var, floor**2)
        rows.append(np.sqrt(np.clip(local_var, floor**2, cap**2)))
    return LocalVolSurface(
        surface.spot,
        surface.rate,
        surface.equity_yield,
        times,
        k,
        np.array(rows),
        clipped,
    )


__all__ = ["SmoothSmile", "SmoothSurface", "dupire_local_vol"]

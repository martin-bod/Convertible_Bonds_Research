r"""Heston model: European prices and calibration to the implied volatility surface.

European calls
--------------
With ``X = ln(S_T / F)`` (``F`` the forward) the characteristic function of the
Heston model is ``ψ(u) = exp(C(u) + D(u) v0)``, written in the "little trap" form of
Albrecher et al. (2007), which has no branch cut problem:

.. math::

    β = κ - ρξiu, \quad d = \sqrt{β^2 + ξ^2(iu + u^2)}, \quad g = \frac{β - d}{β + d},

    C = \frac{κθ}{ξ^2}\Big[(β - d)T - 2\ln\frac{1 - g e^{-dT}}{1 - g}\Big], \qquad
    D = \frac{β - d}{ξ^2}\,\frac{1 - e^{-dT}}{1 - g e^{-dT}} .

Calls follow from Lewis's (2001) single integral, with ``k = ln(F/K)``:

.. math::

    C(K) = e^{-rT}\Big[F - \frac{\sqrt{FK}}{π}\int_0^∞
           \frac{\mathrm{Re}\big(e^{iuk}\,ψ(u - i/2)\big)}{u^2 + 1/4}\,du\Big].

The integral is a trapezoid sum on ``0 ≤ u ≤ 200`` (step 0.05), vectorised over
the strikes.

Calibration
-----------
:func:`calibrate_heston` fits ``(v0, κ, θ, ξ, ρ)`` by least squares on the implied
volatilities of every slice of a :class:`~cbresearch.calibration.vol_surface.VolSurface`
(whose volatilities are de-Americanised): one set of parameters for the whole
surface, term structure included, unlike a flat or one-expiry volatility. The
surface's rate and equity yield are used.

Heston with default
-------------------
With ``credit_spread`` given, the share also defaults, with a constant intensity
``p`` and a jump to zero (the hedge model with ``η = 1``, ``α = 0``). Pre-default it
drifts at ``r − y + p``, and a call pays only without default, so

.. math:: C = e^{-rT}\,\mathbb{E}\big[(S_T - K)^+\mathbf 1_{τ > T}\big]
            = C^{Heston}(K;\ r + p,\ y),

the Heston call at the rate ``r + p``; puts follow by parity. ``p`` is fitted with
the five Heston parameters, anchored to the spread as in
:mod:`cbresearch.calibration.joint`: the objective adds
``n w² (p(1 − R) − s)²`` (``credit_weight = w``; 0: the options alone). Without this
joint fit, a Heston calibrated without default and priced with the hedge model's
default counts the default risk twice.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from cbresearch.calibration.joint import black_scholes_call_vols
from cbresearch.calibration.vol_surface import VolSurface
from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_positive
from cbresearch.market.heston import HestonParameters

_U = np.linspace(0.0, 200.0, 4001)
_W = np.full(len(_U), float(_U[1] - _U[0]))
_W[[0, -1]] *= 0.5
"""Trapezoid nodes and weights of the Lewis integral."""

BOUNDS = ((1e-4, 0.05, 1e-4, 0.01, -0.99), (4.0, 10.0, 4.0, 5.0, 0.99))
"""Bounds of ``(v0, κ, θ, ξ, ρ)``."""


ComplexArray = npt.NDArray[np.complex128]


def characteristic_function(
    params: HestonParameters, u: FloatArray | ComplexArray | complex, maturity: float
) -> ComplexArray:
    """``ψ(u) = E[e^{iuX}]`` of ``X = ln(S_T/F)`` (complex ``u`` allowed)."""
    u = np.asarray(u, dtype=np.complex128)
    kappa, theta, xi, rho = params.kappa, params.theta, params.xi, params.rho
    iu = 1j * u
    beta = kappa - rho * xi * iu
    d = np.sqrt(beta**2 + xi**2 * (iu + u**2))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * maturity)
    c = kappa * theta / xi**2 * ((beta - d) * maturity - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    dd = (beta - d) / xi**2 * (1.0 - e) / (1.0 - g * e)
    out: ComplexArray = np.exp(c + dd * params.v0)
    return out


def heston_call_prices(
    params: HestonParameters,
    spot: float,
    strikes: Sequence[float] | FloatArray,
    maturity: float,
    rate: float,
    equity_yield: float,
) -> FloatArray:
    """European call prices in the Heston model (module docstring)."""
    require_positive("spot", spot)
    require_positive("maturity", maturity)
    k = np.asarray(strikes, dtype=np.float64)
    if k.ndim != 1 or len(k) == 0 or np.any(k <= 0.0):
        raise ValidationError("strikes must be a non-empty list of positive numbers")
    fwd = spot * math.exp((rate - equity_yield) * maturity)
    psi = characteristic_function(params, (_U - 0.5j).astype(np.complex128), maturity)
    logm = np.log(fwd / k)
    integrand = np.real(np.exp(1j * np.outer(logm, _U)) * psi) / (_U**2 + 0.25)
    integral = integrand @ _W
    out: FloatArray = math.exp(-rate * maturity) * (fwd - np.sqrt(fwd * k) / math.pi * integral)
    return out


def heston_smile(
    params: HestonParameters,
    surface: VolSurface,
    maturity: float,
    strikes: Sequence[float] | FloatArray,
    hazard: float = 0.0,
) -> FloatArray:
    """Black–Scholes implied volatilities of the model (spot, rate, yield of ``surface``).

    ``hazard`` is a constant default intensity with a jump to zero (module docstring).
    """
    k = np.asarray(strikes, dtype=np.float64)
    calls = heston_call_prices(
        params, surface.spot, k, maturity, surface.rate + hazard, surface.equity_yield
    )
    return black_scholes_call_vols(
        calls, surface.spot, k, maturity, surface.rate, surface.equity_yield
    )


@dataclass(frozen=True, slots=True)
class HestonCalibration:
    """Result of :func:`calibrate_heston`."""

    params: HestonParameters
    maturities: tuple[float, ...]
    strikes: tuple[FloatArray, ...]
    market_vols: tuple[FloatArray, ...]
    model_vols: tuple[FloatArray, ...]
    rmse: float
    """Root mean square vol error over all the fitted strikes (0.01 = 1 point)."""
    slice_rmse: tuple[float, ...]
    """The same per expiry."""
    hazard: float = 0.0
    """Constant default intensity fitted with the Heston parameters (0: none)."""
    recovery: float = 0.0
    market_spread: float | None = None
    """Credit spread the hazard was anchored to (``None``: pure Heston)."""

    @property
    def implied_spread(self) -> float:
        """Spread of the fitted hazard, ``p (1 − R)``."""
        return self.hazard * (1.0 - self.recovery)


def calibrate_heston(
    surface: VolSurface,
    *,
    maturities: Sequence[float] | None = None,
    start: HestonParameters | None = None,
    credit_spread: float | None = None,
    recovery: float = 0.4,
    credit_weight: float = 1.0,
) -> HestonCalibration:
    """Fit the Heston parameters to the slices of ``surface`` (default: all).

    With ``credit_spread`` a constant default intensity is fitted too, anchored to
    the spread (module docstring).
    """
    with_default = credit_spread is not None
    if with_default and not 0.0 <= recovery < 1.0:
        raise ValidationError("recovery must lie in [0, 1)")
    chosen = [
        s
        for s in surface.slices
        if maturities is None or any(abs(s.maturity - t) < 1e-9 for t in maturities)
    ]
    if not chosen:
        raise ValidationError("no slice of the surface matches the maturities")
    market = [np.asarray(s.vols, dtype=np.float64) for s in chosen]
    strikes = [np.asarray(s.strikes, dtype=np.float64) for s in chosen]
    if sum(len(v) for v in market) < 5:
        raise ValidationError("at least five quotes are needed for five parameters")

    n_quotes = sum(len(v) for v in market)

    def smiles(p: HestonParameters, hazard: float) -> list[FloatArray]:
        return [
            heston_smile(p, surface, s.maturity, k, hazard)
            for s, k in zip(chosen, strikes, strict=True)
        ]

    def residuals(x: FloatArray) -> FloatArray:
        p = HestonParameters(*(float(v) for v in x[:5]))
        hazard = float(x[5]) if with_default else 0.0
        model = smiles(p, hazard)
        gaps = [np.nan_to_num(m - q, nan=0.5) for m, q in zip(model, market, strict=True)]
        if credit_spread is not None:
            gap = hazard * (1.0 - recovery) - credit_spread
            gaps.append(np.array([math.sqrt(n_quotes) * credit_weight * gap]))
        return np.concatenate(gaps)

    if start is None:
        atm = float(np.median(np.concatenate(market)))
        start = HestonParameters(atm**2, 2.0, atm**2, min(1.0, 2.0 * atm), -0.5)
    x0 = [start.v0, start.kappa, start.theta, start.xi, start.rho]
    lo, hi = list(BOUNDS[0]), list(BOUNDS[1])
    scale = [0.02, 1.0, 0.02, 0.2, 0.2]
    if credit_spread is not None:
        x0.append(credit_spread / (1.0 - recovery))
        lo.append(0.0)
        hi.append(2.0)
        scale.append(0.02)
    x0 = [min(max(v, a), b) for v, a, b in zip(x0, lo, hi, strict=True)]
    fit = least_squares(residuals, np.array(x0), bounds=(lo, hi), x_scale=scale)
    params = HestonParameters(*(float(v) for v in fit.x[:5]))
    hazard = float(fit.x[5]) if with_default else 0.0
    model = smiles(params, hazard)
    errs = [m - q for m, q in zip(model, market, strict=True)]
    rmse = float(np.sqrt(np.nanmean(np.concatenate(errs) ** 2)))
    return HestonCalibration(
        params=params,
        maturities=tuple(s.maturity for s in chosen),
        strikes=tuple(strikes),
        market_vols=tuple(market),
        model_vols=tuple(model),
        rmse=rmse,
        slice_rmse=tuple(float(np.sqrt(np.nanmean(e**2))) for e in errs),
        hazard=hazard,
        recovery=recovery if with_default else 0.0,
        market_spread=credit_spread,
    )


__all__ = [
    "BOUNDS",
    "HestonCalibration",
    "calibrate_heston",
    "characteristic_function",
    "heston_call_prices",
    "heston_smile",
]

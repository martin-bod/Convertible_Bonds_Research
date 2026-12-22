r"""Joint calibration of volatility and credit in the hedge model.

In the hedge model with **total default** (``η = 1``) the share follows

.. math::

    \frac{dS}{S} = (r - y + p(S))\,dt + σ\,dW - dN,
    \qquad p(S) = p_0 \left(\frac{S}{S_{ref}}\right)^{α},

and drops to zero on default (``y = q + b``, the equity yield of the options). The
same default process prices the convertible (:class:`~cbresearch.pricing.credit.HazardPDEPricer`)
and the listed options. A default makes out-of-the-money puts pay their full strike,
so ``p0`` lifts the low strikes of the smile, and ``α < 0`` (default more likely when
the share falls) steepens the skew. The option smile therefore carries information
on the credit, and the credit spread on the smile: this module fits ``(σ, p0, α)``
to both at once.

European calls
--------------
A call is worth nothing after default, so its value solves, in ``x = ln S`` and time
to expiry ``τ``,

.. math:: V_τ = \tfrac12 σ^2 V_{xx} + (r - y + p - \tfrac12σ^2) V_x - (r + p) V,

with ``V = 0`` at the bottom of the grid and ``V = S e^{-yτ} - K e^{-(r + p)τ}`` at the
top. All strikes of an expiry share the operator and are solved at once (one
right-hand-side column per strike), with two fully implicit (Rannacher) steps then
Crank–Nicolson. Puts follow from put-call parity, which holds in this model (the
discounted share is still a martingale). The model prices are read as Black–Scholes
implied volatilities and compared with the calibrated surface
(:class:`~cbresearch.calibration.vol_surface.VolSurface`, whose volatilities are
de-Americanised).

Objective
---------
Least squares over the quoted strikes of the chosen expiries,

.. math:: \sum_{i=1}^{n} \big(σ^{model}_i - σ^{market}_i\big)^2
          + n\,w^2 \big(p_0(1 - R) - s\big)^2 ,

where ``s`` is the market credit spread and ``p0(1 − R)`` the spread of the
calibrated hazard at ``S_ref`` (the link used by the hedge model, AFV 2003 eq. 3.6).
With ``credit_weight = w = 1`` a spread gap of 100 bp costs as much as a 1 vol point
error on every one of the ``n`` strikes. ``w = 0`` reads the hazard from the options
alone (the equity-implied credit); a large ``w`` pins ``p0`` to the spread and fits
``σ`` and ``α`` to the smile.

Prior on α
----------
The smile alone pins ``α`` poorly: a lower ``α`` and a higher ``σ`` or ``p0`` give
close smiles, so the objective has a flat valley along ``α``. An optional prior adds

.. math:: n\,(0.01\,w_α)^2 \big(α - α_{prior}\big)^2 ,

so that with ``alpha_weight = w_α = 1`` a gap of 1 in ``α`` costs as much as a 1 vol
point error on every strike. The default :data:`ALPHA_WEIGHT` = 0.2 lets the smile
move ``α`` away from the prior where it asks for it, and holds ``α`` near the prior
along the flat valley. The default prior :data:`ALPHA_PRIOR` = −1 is the middle of the
range found for equity–credit links (about −2 to −0.5). ``fix_alpha`` (a desk value,
for instance) removes ``α`` from the fit altogether.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import least_squares
from scipy.special import ndtr

from cbresearch.calibration.vol_surface import VolSurface
from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_int_at_least, require_non_negative, require_positive
from cbresearch.pricing.credit.default_model import HazardModel

BOUNDS = ((0.01, 0.0, -5.0), (3.0, 2.0, 1.0))
"""Bounds of ``(σ, p0, α)``."""

ALPHA_PRIOR = -1.0
"""Default prior of ``α`` (middle of the usual −2 to −0.5 range)."""

ALPHA_WEIGHT = 0.2
"""Default weight of the prior: a gap of 1 in ``α`` costs 0.2 vol point per strike.

On the library snapshots of 2026-12-11 it leaves ``α`` where the smile asks
clearly for it (AMZN about −2.5, free −4.5) and close to the free fit elsewhere; a
weight of 1 pulls every ``α`` to about −1."""


@dataclass(frozen=True, slots=True)
class HazardParameters:
    """``(σ, p0, α)`` of the hedge model with total default, and ``S_ref``."""

    sigma: float
    hazard: float
    alpha: float
    reference_spot: float

    def __post_init__(self) -> None:
        require_positive("sigma", self.sigma)
        require_non_negative("hazard", self.hazard)
        require_positive("reference_spot", self.reference_spot)

    def intensity(self, spots: FloatArray) -> FloatArray:
        """``p(S)`` at the given share prices."""
        out: FloatArray = self.hazard * (np.asarray(spots) / self.reference_spot) ** self.alpha
        return out


def _bs_call(
    spot: float, strikes: FloatArray, t: float, rate: float, y: float, vol: FloatArray
) -> FloatArray:
    sd = vol * math.sqrt(t)
    d1 = (math.log(spot) - np.log(strikes) + (rate - y) * t) / sd + 0.5 * sd
    out: FloatArray = spot * math.exp(-y * t) * ndtr(d1) - strikes * math.exp(-rate * t) * ndtr(
        d1 - sd
    )
    return out


def black_scholes_call_vols(
    prices: FloatArray, spot: float, strikes: FloatArray, t: float, rate: float, y: float
) -> FloatArray:
    """Black–Scholes implied volatilities of European calls, by bisection (NaN outside)."""
    k = np.asarray(strikes, dtype=np.float64)
    c = np.asarray(prices, dtype=np.float64)
    lo, hi = np.full(k.shape, 1e-3), np.full(k.shape, 5.0)
    reachable = (_bs_call(spot, k, t, rate, y, lo) < c) & (c < _bs_call(spot, k, t, rate, y, hi))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        above = _bs_call(spot, k, t, rate, y, mid) > c
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    out: FloatArray = np.where(reachable, 0.5 * (lo + hi), np.nan)
    return out


def hazard_call_prices(
    params: HazardParameters,
    spot: float,
    strikes: Sequence[float] | FloatArray,
    maturity: float,
    rate: float,
    equity_yield: float,
    *,
    n_space: int = 300,
    n_time: int = 100,
) -> FloatArray:
    """European call prices in the hedge model with total default (module docstring)."""
    require_positive("spot", spot)
    require_positive("maturity", maturity)
    require_int_at_least("n_space", n_space, 20)
    require_int_at_least("n_time", n_time, 4)
    k = np.asarray(strikes, dtype=np.float64)
    if k.ndim != 1 or len(k) == 0 or np.any(k <= 0.0):
        raise ValidationError("strikes must be a non-empty list of positive numbers")
    width = 6.0 * params.sigma * math.sqrt(maturity) + 0.5
    x_lo = min(math.log(spot), math.log(float(k.min()))) - width
    x_hi = max(math.log(spot), math.log(float(k.max()))) + width
    x = np.linspace(x_lo, x_hi, n_space)
    s = np.exp(x)
    p = np.minimum(params.intensity(s), 50.0)
    sig2 = params.sigma**2
    dx = float(x[1] - x[0])
    nu = rate - equity_yield + p - 0.5 * sig2
    a = sig2 / (2 * dx**2) - nu / (2 * dx)
    b = -sig2 / dx**2 - (rate + p)
    c = sig2 / (2 * dx**2) + nu / (2 * dx)
    # upwind where the hazard drift dominates the diffusion
    up = np.abs(nu) * dx / sig2 > 1.0
    flux = np.abs(nu) / dx
    d = sig2 / (2 * dx**2)
    a = np.where(up & (nu < 0.0), d + flux, np.where(up, d, a))
    c = np.where(up & (nu > 0.0), d + flux, np.where(up, d, c))
    b = np.where(up, -2 * d - flux - (rate + p), b)
    ai, bi, ci = a[1:-1], b[1:-1], c[1:-1]
    m = n_space - 2

    v = np.maximum(s[:, None] - k[None, :], 0.0)
    p_top = float(p[-1])
    dtau = maturity / n_time
    for n in range(1, n_time + 1):
        theta = 1.0 if n <= 2 else 0.5
        tau = n * dtau
        upper = s[-1] * math.exp(-equity_yield * tau) - k * math.exp(-(rate + p_top) * tau)
        upper = np.maximum(upper, 0.0)
        lv = ai[:, None] * v[:-2] + bi[:, None] * v[1:-1] + ci[:, None] * v[2:]
        rhs = v[1:-1] + (1.0 - theta) * dtau * lv
        rhs[-1] += theta * dtau * ci[-1] * upper  # lower boundary value is 0
        bands = np.zeros((3, m))
        bands[0, 1:] = -theta * dtau * ci[:-1]
        bands[1, :] = 1.0 - theta * dtau * bi
        bands[2, :-1] = -theta * dtau * ai[1:]
        new = np.empty_like(v)
        new[0], new[-1] = 0.0, upper
        new[1:-1] = solve_banded((1, 1), bands, rhs, check_finite=False)
        v = new
    x0 = math.log(spot)
    out: FloatArray = np.array([np.interp(x0, x, v[:, j]) for j in range(len(k))])
    return out


def hazard_smile(
    params: HazardParameters,
    surface: VolSurface,
    maturity: float,
    strikes: Sequence[float] | FloatArray,
    *,
    n_space: int = 300,
    n_time: int = 100,
) -> FloatArray:
    """Black–Scholes implied volatilities of the model at ``strikes`` and ``maturity``.

    Rate, equity yield and spot are those of ``surface``.
    """
    k = np.asarray(strikes, dtype=np.float64)
    calls = hazard_call_prices(
        params,
        surface.spot,
        k,
        maturity,
        surface.rate,
        surface.equity_yield,
        n_space=n_space,
        n_time=n_time,
    )
    return black_scholes_call_vols(
        calls, surface.spot, k, maturity, surface.rate, surface.equity_yield
    )


@dataclass(frozen=True, slots=True)
class JointCalibration:
    """Result of :func:`calibrate_hazard_model`."""

    params: HazardParameters
    recovery: float
    market_spread: float
    """Credit spread the hazard was anchored to."""
    credit_weight: float
    alpha_prior: float | None
    """Prior of ``α`` (``None``: no prior, or ``α`` fixed)."""
    alpha_weight: float
    alpha_fixed: bool
    """``α`` was given, not fitted."""
    maturities: tuple[float, ...]
    """Expiries fitted."""
    strikes: tuple[FloatArray, ...]
    market_vols: tuple[FloatArray, ...]
    model_vols: tuple[FloatArray, ...]
    rmse: float
    """Root mean square vol error over the fitted strikes (decimal: 0.01 = 1 point)."""
    flat_rmse: float
    """Same for the best flat volatility without default (the gain of the model)."""

    @property
    def implied_spread(self) -> float:
        """Spread of the calibrated hazard at ``S_ref``, ``p0 (1 − R)``."""
        return self.params.hazard * (1.0 - self.recovery)

    def hazard_model(self) -> HazardModel:
        """Return the calibrated default model (total default, face recovery, ``p0`` fixed)."""
        return HazardModel(
            eta=1.0,
            recovery=self.recovery,
            alpha=self.params.alpha,
            hazard=self.params.hazard,
            reference_spot=self.params.reference_spot,
        )


def calibrate_hazard_model(
    surface: VolSurface,
    credit_spread: float,
    reference_spot: float,
    *,
    recovery: float = 0.4,
    credit_weight: float = 1.0,
    maturities: Sequence[float] | None = None,
    fix_alpha: float | None = None,
    alpha_prior: float | None = None,
    alpha_weight: float = ALPHA_WEIGHT,
    n_space: int = 200,
    n_time: int = 60,
) -> JointCalibration:
    """Fit ``(σ, p0, α)`` to the smile of ``surface`` and to ``credit_spread``.

    ``maturities`` selects the slices to fit (default: all). ``reference_spot`` is
    ``S_ref`` (the conversion price for a convertible). ``fix_alpha`` keeps ``α``
    fixed (``0``: constant hazard). ``alpha_prior`` pulls a fitted ``α`` towards it
    with ``alpha_weight`` (ignored when ``α`` is fixed). See the module docstring
    for the objective.
    """
    require_non_negative("credit_spread", credit_spread)
    require_non_negative("credit_weight", credit_weight)
    require_non_negative("alpha_weight", alpha_weight)
    if fix_alpha is not None:
        alpha_prior = None
    if not 0.0 <= recovery < 1.0:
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
    n_quotes = sum(len(v) for v in market)
    if n_quotes < 3:
        raise ValidationError("at least three quotes are needed")

    def unpack(theta: FloatArray) -> HazardParameters:
        alpha = float(theta[2]) if fix_alpha is None else fix_alpha
        return HazardParameters(float(theta[0]), float(theta[1]), alpha, reference_spot)

    def smiles(params: HazardParameters) -> list[FloatArray]:
        return [
            hazard_smile(params, surface, s.maturity, k, n_space=n_space, n_time=n_time)
            for s, k in zip(chosen, strikes, strict=True)
        ]

    def residuals(theta: FloatArray) -> FloatArray:
        params = unpack(theta)
        gaps = [np.nan_to_num(m - q, nan=0.5) for m, q in zip(smiles(params), market, strict=True)]
        spread_gap = params.hazard * (1.0 - recovery) - credit_spread
        extra = [math.sqrt(n_quotes) * credit_weight * spread_gap]
        if alpha_prior is not None:
            extra.append(math.sqrt(n_quotes) * 0.01 * alpha_weight * (params.alpha - alpha_prior))
        return np.concatenate([*gaps, extra])

    atm = float(np.median(np.concatenate(market)))
    p0 = credit_spread / (1.0 - recovery)
    lo, hi = BOUNDS
    start = [
        min(max(atm, lo[0]), hi[0]),
        min(p0, hi[1]),
        ALPHA_PRIOR if alpha_prior is None else min(max(alpha_prior, lo[2]), hi[2]),
    ]
    lower, upper = list(lo), list(hi)
    if fix_alpha is not None:
        start, lower, upper = start[:2], lower[:2], upper[:2]
    fit = least_squares(
        residuals, np.array(start), bounds=(lower, upper), x_scale=[0.05, 0.02, 0.5][: len(start)]
    )
    params = unpack(fit.x)
    model = smiles(params)
    all_market = np.concatenate(market)
    err = np.concatenate(model) - all_market
    rmse = float(np.sqrt(np.nanmean(err**2)))
    flat = float(np.mean(all_market))
    flat_rmse = float(np.sqrt(np.mean((all_market - flat) ** 2)))
    return JointCalibration(
        params=params,
        recovery=recovery,
        market_spread=credit_spread,
        credit_weight=credit_weight,
        alpha_prior=alpha_prior,
        alpha_weight=alpha_weight if alpha_prior is not None else 0.0,
        alpha_fixed=fix_alpha is not None,
        maturities=tuple(s.maturity for s in chosen),
        strikes=tuple(strikes),
        market_vols=tuple(market),
        model_vols=tuple(model),
        rmse=rmse,
        flat_rmse=flat_rmse,
    )


__all__ = [
    "ALPHA_PRIOR",
    "ALPHA_WEIGHT",
    "BOUNDS",
    "HazardParameters",
    "JointCalibration",
    "black_scholes_call_vols",
    "calibrate_hazard_model",
    "hazard_call_prices",
    "hazard_smile",
]

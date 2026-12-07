r"""Black–Scholes–Merton formulas for European options on a dividend-paying share.

The share follows :math:`dS = (r - q) S\,dt + \sigma S\,dW` under the risk-neutral
measure, with constant ``r``, ``q`` and ``σ``.

.. math::

    d_{1,2} = \frac{\ln(S/K) + (r - q \pm \tfrac12\sigma^2)T}{\sigma\sqrt{T}}, \qquad
    C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)

Greeks returned by :func:`call_greeks` are in **raw units** (per unit σ, per unit r,
per year); unit scaling is done by the callers (see :mod:`cbresearch.risk.greeks`).
"""

import math
from dataclasses import dataclass

from scipy.special import ndtr

from cbresearch.core.validation import require_finite, require_positive

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _cdf(x: float) -> float:
    return float(ndtr(x))


def d1_d2(
    spot: float, strike: float, maturity: float, rate: float, div_yield: float, vol: float
) -> tuple[float, float]:
    """Return ``(d1, d2)``."""
    require_positive("spot", spot)
    require_positive("strike", strike)
    require_positive("maturity", maturity)
    require_positive("vol", vol)
    require_finite("rate", rate)
    require_finite("div_yield", div_yield)
    s = vol * math.sqrt(maturity)
    d1 = (math.log(spot / strike) + (rate - div_yield + 0.5 * vol * vol) * maturity) / s
    return d1, d1 - s


def call_price(
    spot: float, strike: float, maturity: float, rate: float, div_yield: float, vol: float
) -> float:
    """European call price."""
    d1, d2 = d1_d2(spot, strike, maturity, rate, div_yield, vol)
    return spot * math.exp(-div_yield * maturity) * _cdf(d1) - strike * math.exp(
        -rate * maturity
    ) * _cdf(d2)


def put_price(
    spot: float, strike: float, maturity: float, rate: float, div_yield: float, vol: float
) -> float:
    """European put price."""
    d1, d2 = d1_d2(spot, strike, maturity, rate, div_yield, vol)
    return strike * math.exp(-rate * maturity) * _cdf(-d2) - spot * math.exp(
        -div_yield * maturity
    ) * _cdf(-d1)


@dataclass(frozen=True, slots=True)
class RawGreeks:
    """Greeks in raw units: ∂/∂S, ∂²/∂S², ∂/∂σ, ∂/∂t (per year, time passing), ∂/∂r."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def call_greeks(
    spot: float, strike: float, maturity: float, rate: float, div_yield: float, vol: float
) -> RawGreeks:
    """Analytic Greeks of a European call."""
    d1, d2 = d1_d2(spot, strike, maturity, rate, div_yield, vol)
    sqrt_t = math.sqrt(maturity)
    dq = math.exp(-div_yield * maturity)
    dr = math.exp(-rate * maturity)
    n1 = _pdf(d1)
    delta = dq * _cdf(d1)
    gamma = dq * n1 / (spot * vol * sqrt_t)
    vega = spot * dq * n1 * sqrt_t
    theta = (
        -spot * dq * n1 * vol / (2.0 * sqrt_t)
        - rate * strike * dr * _cdf(d2)
        + div_yield * spot * dq * _cdf(d1)
    )
    rho = strike * maturity * dr * _cdf(d2)
    return RawGreeks(delta, gamma, vega, theta, rho)

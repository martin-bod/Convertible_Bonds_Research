r"""Vanilla option prices and implied volatilities, European or American.

Listed US equity options are American. A put can be worth exercising early, so
reading their quotes with European formulas biases both the implied volatility and
the carry implied by put-call parity. Here American prices come from a Cox–Ross–
Rubinstein tree with the continuous yield ``y = q + b`` (dividends plus borrow cost),
centred on the drift so that the probability stays in ``(0, 1)`` for any volatility:

.. math::

    u = e^{(r - y)Δt + σ\sqrt{Δt}}, \quad d = e^{(r - y)Δt - σ\sqrt{Δt}}, \quad
    p = \frac{e^{(r - y)Δt} - d}{u - d}.

With ``n_steps = 200`` the tree error is a few cents of a dollar on a 100 strike, well
inside listed bid-ask spreads. Implied volatilities are found by Brent's method.
"""

import math
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.validation import require_int_at_least, require_positive
from cbresearch.pricing.black_scholes.vanilla import call_price, put_price

OptionKind = Literal["call", "put"]

VOL_BOUNDS = (1e-3, 5.0)


def american_price(
    kind: OptionKind,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    equity_yield: float,
    vol: float,
    *,
    n_steps: int = 200,
) -> float:
    """CRR price of an American call or put (continuous yield ``equity_yield``)."""
    require_positive("spot", spot)
    require_positive("strike", strike)
    require_positive("maturity", maturity)
    require_positive("vol", vol)
    require_int_at_least("n_steps", n_steps, 1)
    dt = maturity / n_steps
    mu, h = (rate - equity_yield) * dt, vol * math.sqrt(dt)
    u, d = math.exp(mu + h), math.exp(mu - h)
    p = (math.exp(mu) - d) / (u - d)  # = 1 / (1 + e^h), in (0, 1)
    disc = math.exp(-rate * dt)
    sign = 1.0 if kind == "call" else -1.0
    j = np.arange(n_steps + 1)
    v = np.maximum(sign * (spot * np.exp(n_steps * mu + (n_steps - 2 * j) * h) - strike), 0.0)
    for n in range(n_steps - 1, -1, -1):
        s = spot * np.exp(n * mu + (n - 2 * j[: n + 1]) * h)
        v = np.maximum(disc * (p * v[:-1] + (1.0 - p) * v[1:]), sign * (s - strike))
    return float(v[0])


def european_price(
    kind: OptionKind,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    equity_yield: float,
    vol: float,
) -> float:
    """Black–Scholes price of a European call or put."""
    f = call_price if kind == "call" else put_price
    return f(spot, strike, maturity, rate, equity_yield, vol)


def option_price(
    kind: OptionKind,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    equity_yield: float,
    vol: float,
    *,
    american: bool = True,
    n_steps: int = 200,
) -> float:
    """American (CRR) or European (Black–Scholes) price."""
    if american:
        return american_price(
            kind, spot, strike, maturity, rate, equity_yield, vol, n_steps=n_steps
        )
    return european_price(kind, spot, strike, maturity, rate, equity_yield, vol)


def implied_vol(
    kind: OptionKind,
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    equity_yield: float,
    *,
    american: bool = True,
    n_steps: int = 200,
) -> float:
    """Volatility at which the model price equals ``price``.

    Raises :class:`ValidationError` when ``price`` is outside the prices reachable
    with a volatility in :data:`VOL_BOUNDS`.
    """

    def gap(v: float) -> float:
        return (
            option_price(
                kind, spot, strike, maturity, rate, equity_yield, v,
                american=american, n_steps=n_steps,
            )
            - price
        )  # fmt: skip

    lo, hi = VOL_BOUNDS
    g_lo, g_hi = gap(lo), gap(hi)
    if not g_lo < 0.0 < g_hi:
        raise ValidationError(f"{kind} price {price:.4g} outside the reachable range")
    return float(brentq(gap, lo, hi, xtol=1e-8))


__all__ = [
    "VOL_BOUNDS",
    "OptionKind",
    "american_price",
    "european_price",
    "implied_vol",
    "option_price",
]

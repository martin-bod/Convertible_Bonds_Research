"""Implied volatility of listed call options."""

import math

from scipy.optimize import brentq

from cbresearch.core.exceptions import ValidationError
from cbresearch.pricing.black_scholes.vanilla import call_price


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend_yield: float = 0.0,
    *,
    low: float = 1e-4,
    high: float = 5.0,
) -> float:
    """Volatility at which the Black–Scholes call price matches ``price``.

    Raises :class:`ValidationError` if the price is outside the no-arbitrage
    bounds ``(forward intrinsic, discounted spot)``.
    """
    upper = spot * math.exp(-dividend_yield * maturity)
    lower = max(upper - strike * math.exp(-rate * maturity), 0.0)
    if not lower < price < upper:
        raise ValidationError("call price outside the no-arbitrage bounds")

    def gap(v: float) -> float:
        return call_price(spot, strike, maturity, rate, dividend_yield, v) - price

    return float(brentq(gap, low, high, xtol=1e-10))


__all__ = ["implied_volatility"]

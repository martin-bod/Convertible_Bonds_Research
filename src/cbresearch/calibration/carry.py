r"""Equity carry implied by put-call parity: forward, ``q + b`` and the borrow cost.

The hedger of a convertible is short the share, so the share drifts at
``r − q − b`` for him (dividends ``q`` and the stock borrow fee ``b``). Option
market makers hedge with the same shares, so listed options price the same carry.

European options
    Put-call parity ``C − P = S e^{−yT} − K e^{−rT}`` gives the equity yield at each
    strike in closed form: ``y = −ln((C − P + K e^{−rT}) / S) / T``.
American options (listed US equities)
    Parity is only an inequality. For each strike with a call and a put quote,
    ``y`` is the yield at which the American (CRR) implied volatilities of the call
    and of the put agree: the call vol rises with ``y`` and the put vol falls, so
    the root is unique.

The equity yield of the expiry is the median over the near-the-money strikes
(``moneyness`` band, where both quotes are liquid); the spread of the per-strike
values measures how well the quotes agree. The borrow cost is ``b = y − q`` with
``q`` the expected dividend yield.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from cbresearch.calibration.vanilla import implied_vol
from cbresearch.core.exceptions import ValidationError
from cbresearch.core.validation import require_positive

_YIELD_SEARCH = 0.15
"""Half-width of the bracket around the European estimate for the American search."""


@dataclass(frozen=True, slots=True)
class ImpliedCarry:
    """Equity yield ``y = q + b`` implied by the call and put quotes of one expiry."""

    maturity: float
    equity_yield: float
    """Median over the strikes used."""
    strikes: tuple[float, ...]
    yields: tuple[float, ...]
    """Per-strike implied yields."""
    rate: float
    spot: float
    american: bool

    @property
    def dispersion(self) -> float:
        """Median absolute deviation of the per-strike yields."""
        y = np.array(self.yields)
        return float(np.median(np.abs(y - self.equity_yield)))

    @property
    def forward(self) -> float:
        """Forward price of the share for the expiry, ``S e^{(r − y)T}``."""
        return self.spot * math.exp((self.rate - self.equity_yield) * self.maturity)

    def borrow_cost(self, dividend_yield: float) -> float:
        """Implied borrow cost ``b = y − q`` for an expected dividend yield ``q``."""
        return self.equity_yield - dividend_yield


def european_parity_yield(
    call: float, put: float, spot: float, strike: float, maturity: float, rate: float
) -> float:
    """Equity yield of one strike from European put-call parity."""
    pv = call - put + strike * math.exp(-rate * maturity)
    if pv <= 0.0:
        raise ValidationError("put-call parity gives a non-positive share forward")
    return -math.log(pv / spot) / maturity


def american_parity_yield(
    call: float,
    put: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    *,
    n_steps: int = 200,
) -> float:
    """Equity yield at which the American call and put implied volatilities agree."""
    guess = european_parity_yield(call, put, spot, strike, maturity, rate)

    def gap(y: float) -> float:
        vc = implied_vol("call", call, spot, strike, maturity, rate, y, n_steps=n_steps)
        vp = implied_vol("put", put, spot, strike, maturity, rate, y, n_steps=n_steps)
        return vc - vp

    lo, hi = guess - _YIELD_SEARCH, guess + _YIELD_SEARCH
    # shrink the bracket where a quote is out of reach of any volatility
    for _ in range(40):
        try:
            g_lo = gap(lo)
            break
        except ValidationError:
            lo = 0.5 * (lo + guess)
    else:
        raise ValidationError("no admissible lower yield")
    for _ in range(40):
        try:
            g_hi = gap(hi)
            break
        except ValidationError:
            hi = 0.5 * (hi + guess)
    else:
        raise ValidationError("no admissible upper yield")
    if g_lo * g_hi > 0.0:
        raise ValidationError("call and put implied vols do not cross")
    return float(brentq(gap, lo, hi, xtol=1e-7))


def implied_carry(
    calls: dict[float, float],
    puts: dict[float, float],
    spot: float,
    maturity: float,
    rate: float,
    *,
    american: bool = True,
    moneyness: tuple[float, float] = (0.8, 1.25),
    n_steps: int = 200,
) -> ImpliedCarry:
    """Equity yield implied by the call and put mids (``strike → mid``) of one expiry.

    Only strikes quoted on both sides within ``moneyness × spot`` are used; a strike
    whose quotes admit no consistent yield is skipped.
    """
    require_positive("spot", spot)
    require_positive("maturity", maturity)
    lo, hi = moneyness[0] * spot, moneyness[1] * spot
    strikes, yields = [], []
    for k in sorted(set(calls) & set(puts)):
        if not lo <= k <= hi:
            continue
        try:
            if american:
                y = american_parity_yield(
                    calls[k], puts[k], spot, k, maturity, rate, n_steps=n_steps
                )
            else:
                y = european_parity_yield(calls[k], puts[k], spot, k, maturity, rate)
        except ValidationError:
            continue
        strikes.append(float(k))
        yields.append(y)
    if not yields:
        raise ValidationError("no strike with usable call and put quotes")
    return ImpliedCarry(
        maturity=maturity,
        equity_yield=float(np.median(yields)),
        strikes=tuple(strikes),
        yields=tuple(yields),
        rate=rate,
        spot=spot,
        american=american,
    )


__all__ = [
    "ImpliedCarry",
    "american_parity_yield",
    "european_parity_yield",
    "implied_carry",
]

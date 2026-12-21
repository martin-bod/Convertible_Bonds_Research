r"""Bond floor (investment value) of a convertible bond.

The bond floor is the value of the convertible **stripped of its conversion right**:
the present value of all contractual coupons and the redemption amount, discounted
at the issuer's risky rate ``y = r + r_c``:

.. math::

    B = \sum_i a_i \, e^{-y\,t_i}

It does not depend on the share price, and it is **not** a component of the
convertible price in the Tsiveriotis–Fernandes decomposition (see
:class:`cbresearch.pricing.base.PricingResult`).

With term structures (:attr:`MarketData.risky_curve`) each flow is discounted with
the risky discount factor of its date, ``B = Σ a_i P_r(0, t_i) e^{−s(t_i) t_i}``.

With continuous compounding and flat rates, the yield to maturity of the floor is
``y`` itself and the modified duration equals the Macaulay duration.
"""

import math
from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq

from cbresearch.core.exceptions import ConvergenceError
from cbresearch.core.validation import require_finite, require_positive
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData

_TIME_TOL = 1e-12


def present_value(times: Sequence[float], amounts: Sequence[float], rate: float) -> float:
    """Present value of cash flows at a flat continuously compounded ``rate``."""
    t = np.asarray(times, dtype=np.float64)
    a = np.asarray(amounts, dtype=np.float64)
    return float(np.sum(a * np.exp(-rate * t)))


def bond_floor(bond: ConvertibleBond, market: MarketData) -> float:
    """Straight-bond value of ``bond`` discounted at ``r + r_c`` (dirty), or on the curves."""
    times, amounts = bond.cash_flows()
    if not market.has_term_structure:
        return present_value(times, amounts, market.risky_rate)
    df = market.risky_curve.discount_factor(np.asarray(times, dtype=np.float64))
    return float(np.sum(np.asarray(amounts, dtype=np.float64) * df))


def put_adjusted_bond_floor(bond: ConvertibleBond, market: MarketData) -> float:
    """Bond floor including the holder's put option (dirty).

    Rates are deterministic, so the put is exercised on the first put opportunity
    where the dirty put price exceeds the value of holding the straight bond.
    Exercise is tested at the start and end of each put period and at every
    coupon date inside it (just before the coupon is paid). Between those times the
    holding value grows at the risky rate while the put price is constant (up to
    accrued interest), so these points capture the exercise decision for
    non-negative rates.
    """
    curve = market.risky_curve
    times, amounts = bond.cash_flows()

    def disc(a: float, b: float) -> float:
        """Risky discount factor from ``b`` back to ``a``."""
        return curve.discount_factor(b) / curve.discount_factor(a)

    def pv_between(t0: float, a: float, b: float) -> float:
        """Value at ``t0`` of the cash flows paid in ``[a, b)``."""
        return sum(
            amt * disc(t0, ti)
            for ti, amt in zip(times, amounts, strict=True)
            if a - _TIME_TOL <= ti < b - _TIME_TOL
        )

    dates: dict[float, float] = {}  # exercise time -> dirty put price
    for p in bond.puts.periods:
        for t in {p.start, p.end, *(c for c in times if p.start <= c <= p.end)}:
            dates[t] = p.price + bond.accrued_interest(t)
    if not dates:
        return bond_floor(bond, market)

    # W(t_k) = max(put_k, PV of flows in [t_k, t_{k+1}) + W(t_{k+1}) discounted),
    # with W after the last exercise date given by all remaining flows.
    ordered = sorted(dates)
    t_next = math.inf
    w_next = 0.0
    for t in reversed(ordered):
        hold = pv_between(t, t, t_next)
        if math.isfinite(t_next):
            hold += w_next * disc(t, t_next)
        w_next = max(hold, dates[t])
        t_next = t
    return pv_between(0.0, 0.0, t_next) + w_next * curve.discount_factor(t_next)


def yield_to_maturity(bond: ConvertibleBond, dirty_price: float) -> float:
    """Continuously compounded yield ``y`` such that the straight-bond PV equals the price."""
    require_positive("dirty_price", dirty_price)
    times, amounts = bond.cash_flows()

    def f(y: float) -> float:
        return present_value(times, amounts, y) - dirty_price

    lo, hi = -0.5, 2.0
    if f(lo) * f(hi) > 0.0:
        raise ConvergenceError("yield not bracketed in [-50%, 200%]")
    root = brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200)
    return float(root)


def macaulay_duration(bond: ConvertibleBond, rate: float) -> float:
    """Macaulay duration at a continuously compounded ``rate``.

    With continuous compounding it equals the modified duration ``−(1/B)·dB/dy``.
    """
    require_finite("rate", rate)
    times, amounts = bond.cash_flows()
    t = np.asarray(times)
    pv = np.asarray(amounts) * np.exp(-rate * t)
    return float(np.sum(t * pv) / np.sum(pv))

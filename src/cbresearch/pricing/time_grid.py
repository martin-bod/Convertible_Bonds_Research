"""Mapping of contract events onto a discrete time grid.

Lattices use a uniform grid, so event dates generally fall *between* nodes. Each
grid node ``t_n`` owns the cell ``[mid(t_{n-1}, t_n), mid(t_n, t_{n+1}))`` (the
first cell starts at ``t_0``, the last one is closed at ``t_N``). The cells
partition ``[t_0, t_N]``, so:

* each coupon is paid at exactly one node, the one whose cell contains it;
* an exercise period ``[s, e]`` is active at every node whose cell intersects it,
  so a single exercise date (``s == e``) is never missed nor counted twice.

Snapping introduces an ``O(Δt)`` error that vanishes when event dates lie on grid
nodes. The PDE grid (:func:`event_aligned_times`) places every event date on a
node, so the mapping is exact there.

Coupon dates (Ayache, Forsyth and Vetzal, 2003, eq. 6.4)
-------------------------------------------------------
Before maturity, rights are exercised **ex-coupon** at a coupon date: the
accrued interest there is 0, the call and put prices are clean, and pricers add
the coupon *after* applying the exercise policy, ``V(t_i^-) = V(t_i^+) + K_i``.
The holder therefore always receives a coupon that falls due, and the issuer
cannot call an instant before a payment to avoid it. At maturity the payoff is
``max(κS, F + K_last)``: the final coupon is only paid on redemption.
"""

import itertools
import math
from dataclasses import dataclass

import numpy as np

from cbresearch.core.types import BoolArray, FloatArray
from cbresearch.core.validation import require_int_at_least
from cbresearch.instruments.convertible import ConvertibleBond

_TIME_TOL = 1e-10


@dataclass(frozen=True, slots=True)
class ContractTerms:
    """Contract features evaluated at each node of a time grid (arrays of length N+1).

    Attributes
    ----------
    times
        Grid times ``t_0 = 0 < … < t_N = T``.
    coupon
        Coupon cash paid at each node (0 if none).
    accrued
        Accrued interest at each node: 0 at a coupon node before maturity
        (ex-coupon), the final coupon at maturity.
    can_convert
        Whether conversion is allowed at each node.
    call_price
        **Dirty** call price (clean + accrued), ``NaN`` where not callable.
    call_trigger
        Share price above which the call can be exercised (0 if no trigger).
    put_price
        **Dirty** put price (clean + accrued), ``NaN`` where not putable.
    conversion_trigger
        Share price needed for **voluntary** conversion (contingent conversion),
        0 where conversion is free.
    """

    times: FloatArray
    coupon: FloatArray
    accrued: FloatArray
    can_convert: BoolArray
    call_price: FloatArray
    call_trigger: FloatArray
    put_price: FloatArray
    conversion_trigger: FloatArray

    @property
    def n_steps(self) -> int:
        """Number of time steps ``N``."""
        return len(self.times) - 1


def uniform_times(maturity: float, n_steps: int) -> FloatArray:
    """Return ``N + 1`` equally spaced times from 0 to ``maturity``."""
    require_int_at_least("n_steps", n_steps, 1)
    return np.linspace(0.0, maturity, n_steps + 1)


def event_times(bond: ConvertibleBond) -> FloatArray:
    """Sorted unique contract event times in ``[0, T]`` (always including 0 and T).

    Events are coupon payments, call/put period bounds and conversion window bounds.
    """
    T = bond.maturity
    pts = [0.0, T, *bond.coupons.payment_times]
    for p in (*bond.calls.periods, *bond.puts.periods):
        pts += [p.start, p.end]
    w = bond.conversion_window
    pts += [w.start, w.end]
    arr = np.array(sorted(min(max(x, 0.0), T) for x in pts), dtype=np.float64)
    keep = np.concatenate(([True], np.diff(arr) > _TIME_TOL))
    out = arr[keep]
    out[-1] = T
    return out


def event_aligned_times(
    bond: ConvertibleBond, n_steps: int, extra: tuple[float, ...] = ()
) -> FloatArray:
    """Grid with every event date on a node and step size close to ``T / n_steps``.

    Each interval between consecutive events is split into
    ``ceil(length / (T / n_steps))`` equal steps. ``extra`` adds event times in
    ``(0, T)``, such as ex-dividend dates.
    """
    require_int_at_least("n_steps", n_steps, 1)
    dt = bond.maturity / n_steps
    ev = event_times(bond)
    if extra:
        inner = [t for t in extra if _TIME_TOL < t < bond.maturity - _TIME_TOL]
        ev = np.unique(np.concatenate((ev, inner)))
        ev = ev[np.concatenate(([True], np.diff(ev) > _TIME_TOL))]
    pieces = [ev[:1]]
    for a, b in itertools.pairwise(ev):
        m = max(1, math.ceil((b - a) / dt - 1e-9))
        pieces.append(np.linspace(a, b, m + 1)[1:])
    return np.concatenate(pieces)


def build_contract_terms(bond: ConvertibleBond, times: FloatArray) -> ContractTerms:
    """Evaluate the contract features on the grid ``times`` (see module docstring)."""
    t = np.asarray(times, dtype=np.float64)
    n = len(t) - 1
    if n < 1 or abs(t[0]) > _TIME_TOL or abs(t[-1] - bond.maturity) > _TIME_TOL:
        raise ValueError("times must start at 0 and end at the maturity")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times must be strictly increasing")

    mids = 0.5 * (t[:-1] + t[1:])
    lo = np.concatenate(([t[0]], mids))
    hi = np.concatenate((mids, [np.inf]))  # last cell closed at T

    # coupons: each payment goes to the node whose cell contains it
    coupon = np.zeros(n + 1)
    paid_at = np.full(n + 1, -1, dtype=np.int64)
    for k, (p, c) in enumerate(zip(bond.coupons.payment_times, bond.coupons.amounts, strict=True)):
        idx = int(np.searchsorted(mids, p, side="right"))
        coupon[idx] += c
        paid_at[idx] = k

    accrued = np.array([bond.accrued_interest(float(x)) for x in t])
    has_coupon = paid_at >= 0
    accrued[has_coupon] = 0.0  # exercise decisions are taken ex-coupon
    accrued[n] = coupon[n]  # at maturity the final coupon is part of the redemption

    def active(s: float, e: float) -> BoolArray:
        out: BoolArray = (s < hi - _TIME_TOL) & (e >= lo - _TIME_TOL)
        return out

    w = bond.conversion_window
    can_convert = active(w.start, w.end)

    call_price = np.full(n + 1, np.nan)
    call_trigger = np.zeros(n + 1)
    for cp in bond.calls.periods:
        m = active(cp.start, cp.end)
        call_price[m] = cp.price + accrued[m]
        if cp.trigger is not None:
            call_trigger[m] = cp.trigger * bond.conversion_price

    put_price = np.full(n + 1, np.nan)
    for pp in bond.puts.periods:
        m = active(pp.start, pp.end)
        put_price[m] = pp.price + accrued[m]

    conversion_trigger = np.array([bond.conversion_trigger(float(x)) for x in t])
    return ContractTerms(
        t, coupon, accrued, can_convert, call_price, call_trigger, put_price, conversion_trigger
    )

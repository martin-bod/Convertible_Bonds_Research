r"""Value surface ``V(t, S)`` of a convertible bond from one backward PDE solve.

A hedge simulation needs the model value and Delta at many dates and share prices.
Rather than re-pricing at each date, the PDE is solved once with
``keep_history=True`` and the whole surface is kept.

Time convention
---------------
Row ``n`` of the PDE history is the value just **after** ``t_n``: exercise applied,
coupon paid at ``t_n`` excluded (ex-coupon). Between two nodes the value is
interpolated linearly between the ex-coupon value at ``t_n`` and the cum-coupon value
at ``t_{n+1}`` (ex-coupon value plus the coupon paid there), so that the coupon
accretes into the price and drops out on its payment date, when the holder receives
it in cash. The last row is the maturity payoff ``max(κS + c_conv, R + c_N)``.

Between grid nodes the value is interpolated linearly in ``S`` (so that exercise
values such as ``κS`` are reproduced exactly); Delta and Gamma come from centred
differences in ``x = ln S`` on the grid, interpolated linearly in ``x``,
``Δ = V_x / S`` and ``Γ = (V_xx − V_x) / S²``. Outside the grid the values of the
first or last node are used.
"""

import math
from dataclasses import dataclass

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import BoolArray, FloatArray
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.dividends import ex_dividend_values
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.credit.hazard_pde import HazardPDEPricer
from cbresearch.pricing.finite_difference.contract import conversion_cash, dividend_amounts
from cbresearch.pricing.time_grid import build_contract_terms
from cbresearch.pricing.tsiveriotis_fernandes.tf_pde import TFPDEPricer

_TIME_TOL = 1e-10


@dataclass(frozen=True, slots=True)
class SurfacePoint:
    """Model value and Greeks at one date for a set of share prices."""

    value: FloatArray
    delta: FloatArray
    gamma: FloatArray


@dataclass(frozen=True, slots=True)
class ExerciseTerms:
    """Contract rights at one PDE time node (dirty prices, ``NaN`` when not available)."""

    can_convert: bool
    conversion_trigger: float
    conversion_cash: float
    call_price: float
    call_trigger: float
    put_price: float


@dataclass(frozen=True, slots=True)
class ValueSurface:
    """Model value of a convertible over ``[0, T]`` and the PDE grid.

    Build it with :meth:`from_pde`. ``values[n]`` is the ex-coupon value just after
    ``times[n]`` (see the module docstring) and ``coupons[n]`` the coupon paid at
    ``times[n]`` (0 at maturity, whose row already includes the final coupon).
    """

    model: str
    times: FloatArray
    x: FloatArray
    values: FloatArray
    coupons: FloatArray
    can_convert: BoolArray
    conversion_trigger: FloatArray
    conversion_cash: FloatArray
    call_price: FloatArray
    call_trigger: FloatArray
    put_price: FloatArray
    conversion_ratio: float
    dividends: FloatArray | None = None
    """Cash dividend going ex at each node (``None``: none)."""

    def __post_init__(self) -> None:
        if self.values.shape != (len(self.times), len(self.x)):
            raise ValidationError("values must have shape (len(times), len(x))")

    @classmethod
    def from_pde(
        cls,
        bond: ConvertibleBond,
        market: MarketData,
        pricer: TFPDEPricer | HazardPDEPricer | None = None,
    ) -> "ValueSurface":
        """Solve ``bond`` once with ``pricer`` (TF PDE by default) and keep every level."""
        p = pricer if pricer is not None else TFPDEPricer()
        sol = p.solve(bond, market, keep_history=True)
        if sol.history is None:  # pragma: no cover - keep_history always fills it
            raise RuntimeError("the PDE solver did not return its history")
        terms = build_contract_terms(bond, sol.times)
        coupons = terms.coupon.copy()
        coupons[-1] = 0.0
        n = len(sol.times)
        return cls(
            model=p.name,
            times=sol.times,
            x=sol.grid.x,
            values=sol.history,
            coupons=coupons,
            can_convert=terms.can_convert.copy(),
            conversion_trigger=terms.conversion_trigger.copy(),
            conversion_cash=np.array([conversion_cash(bond, terms, k) for k in range(n)]),
            call_price=terms.call_price.copy(),
            call_trigger=terms.call_trigger.copy(),
            put_price=terms.put_price.copy(),
            conversion_ratio=bond.conversion_ratio,
            dividends=dividend_amounts(sol.times, market, bond.maturity),
        )

    @property
    def maturity(self) -> float:
        """Last time of the surface."""
        return float(self.times[-1])

    def node_index(self, t: float) -> int:
        """Index of the first time node at or after ``t``."""
        if not -_TIME_TOL <= t <= self.maturity + _TIME_TOL:
            raise ValidationError(f"t = {t} outside [0, {self.maturity}]")
        return min(
            int(np.searchsorted(self.times, t - _TIME_TOL, side="left")), len(self.times) - 1
        )

    def row(self, t: float) -> FloatArray:
        """Ex-coupon value just after ``t`` on the spatial grid."""
        n = self.node_index(t)
        if n == 0 or abs(self.times[n] - t) <= _TIME_TOL:
            exact: FloatArray = self.values[n]
            return exact
        t0, t1 = float(self.times[n - 1]), float(self.times[n])
        w = (t - t0) / (t1 - t0)
        nxt = self.values[n]
        if self.dividends is not None and self.dividends[n] > 0.0:
            # before the ex-date the share is cum-dividend: V(S, t_n-) = V(S - D, t_n+)
            nxt = ex_dividend_values(np.exp(self.x), nxt, float(self.dividends[n]))
        out: FloatArray = (1.0 - w) * self.values[n - 1] + w * (nxt + self.coupons[n])
        return out

    def exercise_terms(self, t: float) -> ExerciseTerms:
        """Rights of the first time node at or after ``t``."""
        n = self.node_index(t)
        return ExerciseTerms(
            can_convert=bool(self.can_convert[n]),
            conversion_trigger=float(self.conversion_trigger[n]),
            conversion_cash=float(self.conversion_cash[n]),
            call_price=float(self.call_price[n]),
            call_trigger=float(self.call_trigger[n]),
            put_price=float(self.put_price[n]),
        )

    def at(self, t: float, spots: FloatArray) -> SurfacePoint:
        """Value, Delta and Gamma at ``t`` for each share price in ``spots``."""
        v = self.row(t)
        x, dx = self.x, float(self.x[1] - self.x[0])
        vx = np.empty_like(v)
        vxx = np.empty_like(v)
        vx[1:-1] = (v[2:] - v[:-2]) / (2.0 * dx)
        vxx[1:-1] = (v[2:] - 2.0 * v[1:-1] + v[:-2]) / dx**2
        vx[0], vx[-1] = vx[1], vx[-2]
        vxx[0], vxx[-1] = vxx[1], vxx[-2]
        s = np.asarray(spots, dtype=np.float64)
        xs = np.log(s)
        d1 = np.interp(xs, x, vx)
        d2 = np.interp(xs, x, vxx)
        return SurfacePoint(
            value=np.interp(s, np.exp(x), v),
            delta=d1 / s,
            gamma=(d2 - d1) / s**2,
        )

    def price(self, spot: float) -> float:
        """Value at ``t = 0`` and ``spot``."""
        return float(self.at(0.0, np.array([spot])).value[0])


@dataclass(frozen=True, slots=True)
class Breakeven:
    """Break-even of a delta-hedged long convertible at one date and share price.

    The book is long one bond, short Δ shares and funded at ``r``. Over ``dt`` its
    expected P&L is ``(θ + carry)·dt + ½ΓS²σ_real²·dt``, so it breaks even when the
    realised volatility is ``σ_be = sqrt(−2(θ + carry) / (ΓS²))`` (0 when the time
    decay plus carry is already positive).
    """

    volatility: float
    """Break-even realised volatility ``σ_be`` (annualised)."""
    daily_move: float
    """Break-even daily share move ``σ_be · S / √365``, in currency."""
    theta: float
    """Model time decay ``∂V/∂t`` at fixed ``S``, per year."""
    carry: float
    """Cash carry of the hedged book per year: ``r(ΔS − V) − qΔS − b·max(Δ, 0)S``."""
    gamma: float
    delta: float


def breakeven(
    surface: ValueSurface, market: MarketData, *, t: float = 0.0, spot: float | None = None
) -> Breakeven:
    """Break-even volatility and daily move of the delta-hedged bond at ``(t, spot)``."""
    s = market.spot if spot is None else spot
    n = surface.node_index(t)
    n = min(n, len(surface.times) - 2)
    t0, t1 = float(surface.times[n]), float(surface.times[n + 1])
    arr = np.array([s])
    p0 = surface.at(t0, arr)
    # cum-coupon value at t1: the ex-coupon value plus the coupon paid there
    v1 = float(surface.at(t1, arr).value[0]) + float(surface.coupons[n + 1])
    v0, delta, gamma = float(p0.value[0]), float(p0.delta[0]), float(p0.gamma[0])
    theta = (v1 - v0) / (t1 - t0)
    carry = (
        market.forward_rates(np.array([t0, t1]))[0] * (delta * s - v0)
        - market.dividend_yield * delta * s
        - market.borrow_cost * max(delta, 0.0) * s
    )
    decay = theta + carry
    vol = math.sqrt(-2.0 * decay / (gamma * s**2)) if decay < 0.0 and gamma > 0.0 else 0.0
    return Breakeven(vol, vol * s / math.sqrt(365.0), theta, carry, gamma, delta)

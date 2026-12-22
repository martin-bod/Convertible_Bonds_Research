r"""Delta-hedge simulator for a long convertible bond position.

The book
--------
At ``t = 0`` the hedger buys one bond at ``purchase_price`` (dirty, model value by
default) and sells ``h·Δ`` shares short, ``Δ`` the model Delta and ``h`` the hedge
ratio. The cash account is funded at ``r`` (``r + funding_spread`` while negative).
Over each step ``(t_{k−1}, t_k]``:

* **carry**: interest on the cash, dividends paid on the short (``qΔS·dt``), stock
  borrow fee (``b·max(Δ, 0)·S·dt``) and the coupons paid in the step;
* the bond is marked to the model surface (:class:`~cbresearch.hedging.surface.ValueSurface`)
  and, every ``rebalance_every`` steps, the short is reset to ``h·Δ(t_k, S_k)``,
  paying ``share_cost_bps`` on the traded notional (``Δ`` from ``hedge_surface``
  when given: another model's hedge on the same marks);
* **exercise**: when the surface value equals an exercise value (conversion, put or
  call, see :meth:`ValueSurface.exercise_terms`) the position is closed at that
  value and the short bought back (on conversion, the shares received cover it);
* **default** (with :class:`~cbresearch.hedging.paths.DefaultScenario`): the holder
  gets ``max(R·F, κS(1 − η))`` (conversion only while allowed) and buys the short
  back at the post-default price;
* at maturity the bond pays ``max(κS + c_conv, R + c_N)``.

After the position is closed the cash keeps accruing until the horizon.

Implied volatility shock
------------------------
With ``remark`` (:class:`Remark`) the hedger re-marks the bond at ``remark.time`` on
a second surface, solved at another implied volatility: from that date the book is
valued, hedged and exercised on the new surface. The jump of the mark at the shock,
``V_new(t, S) − V_old(t, S)``, is the **vega** component of the P&L.

P&L attribution
---------------
With the Greeks of the previous date, the change of the hedged book over a step is

.. math::

    ΔΠ = \underbrace{V(t_k, S_{k−1}) − V(t_{k−1}, S_{k−1})}_{θ}
       + \underbrace{½Γ\,ΔS^2}_{γ}
       + \underbrace{(Δ − h_{held})ΔS}_{\text{delta slippage}}
       + \text{vega} + \text{carry} + \text{costs} + \text{residual},

the residual collecting higher-order terms. The final P&L (at the horizon, in
currency of that date) is the sum of these components plus the initial edge
``V_0 − purchase_price``; ``default`` holds the whole P&L of default steps.

When the realised volatility equals the pricing volatility and the scenario is the
model's own (risk-neutral drift, same default process), the expected discounted P&L
is zero for any hedge; its dispersion shrinks as the rebalancing gets finer.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray, IntArray
from cbresearch.core.validation import require_int_at_least, require_non_negative
from cbresearch.hedging.paths import DefaultScenario, SpotPaths
from cbresearch.hedging.surface import SurfacePoint, ValueSurface
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData

_TIME_TOL = 1e-10
COMPONENTS = (
    "initial_edge",
    "theta",
    "gamma",
    "delta_slippage",
    "vega",
    "carry",
    "costs",
    "default",
    "residual",
)


class DeltaSource(Protocol):
    """Anything that gives a hedge ratio over time: a :class:`ValueSurface` or a rule on one."""

    @property
    def maturity(self) -> float:
        """Last time covered."""
        ...

    def at(self, t: float, spots: FloatArray) -> SurfacePoint:
        """Value and hedge ratio (``delta``) at ``t`` for each share price."""
        ...


class ExitReason(IntEnum):
    """Why a simulated position ended."""

    HELD = 0
    """Still open at the horizon (marked to the model)."""
    MATURITY = 1
    CONVERSION = 2
    CALL = 3
    PUT = 4
    DEFAULT = 5


@dataclass(frozen=True, slots=True)
class HedgeCosts:
    """Trading and funding frictions.

    Parameters
    ----------
    share_cost_bps
        Cost of trading shares, in basis points of the traded notional
        (half bid-ask spread plus commission).
    funding_spread
        Spread over ``r`` paid on a negative cash balance (the bond financing).
    """

    share_cost_bps: float = 0.0
    funding_spread: float = 0.0

    def __post_init__(self) -> None:
        require_non_negative("share_cost_bps", self.share_cost_bps)
        require_non_negative("funding_spread", self.funding_spread)


@dataclass(frozen=True, slots=True)
class Remark:
    """Re-marking of the bond on another value surface from ``time`` on.

    ``surface`` is normally solved at a shocked implied volatility
    (``market.bumped(volatility=shock)``); it must describe the same contract.
    """

    time: float
    surface: ValueSurface

    def __post_init__(self) -> None:
        if not self.time > 0.0:
            raise ValidationError("the re-marking time must be > 0")


@dataclass(frozen=True, slots=True)
class HedgeSummary:
    """Distribution of the final P&L over the paths."""

    mean: float
    std: float
    stderr: float
    quantile_05: float
    median: float
    quantile_95: float
    components: Mapping[str, float]
    """Mean of each P&L component."""
    exits: Mapping[str, int]
    """Number of paths per :class:`ExitReason`."""


@dataclass(frozen=True, slots=True)
class HedgeResult:
    """Outcome of a delta-hedge simulation.

    ``mtm[i, k]`` is the value of the book of path ``i`` at ``times[k]`` (bond marked to
    the model, minus the short, plus cash); the final P&L is ``mtm[:, -1]``.
    """

    times: FloatArray
    spots: FloatArray
    mtm: FloatArray
    components: Mapping[str, FloatArray]
    exit_reason: IntArray
    exit_time: FloatArray
    rate: float
    """Risk-free zero rate to the last time (discounts the final P&L)."""
    purchase_price: float
    model_price: float
    hedge_ratio: FloatArray = field(repr=False)
    """Shares held short, ``(n_paths, n_times)`` (0 after the position is closed)."""

    @property
    def final_pnl(self) -> FloatArray:
        """P&L at the horizon, in currency of the horizon date."""
        out: FloatArray = self.mtm[:, -1]
        return out

    @property
    def discounted_pnl(self) -> FloatArray:
        """Final P&L discounted to ``t = 0`` at ``r``."""
        out: FloatArray = self.final_pnl * np.exp(-self.rate * float(self.times[-1]))
        return out

    def summary(self, *, discounted: bool = False) -> HedgeSummary:
        """Statistics of the (optionally discounted) final P&L."""
        pnl = self.discounted_pnl if discounted else self.final_pnl
        n = len(pnl)
        q05, q50, q95 = np.quantile(pnl, [0.05, 0.5, 0.95])
        std = float(np.std(pnl, ddof=1)) if n > 1 else 0.0
        return HedgeSummary(
            mean=float(np.mean(pnl)),
            std=std,
            stderr=std / np.sqrt(n),
            quantile_05=float(q05),
            median=float(q50),
            quantile_95=float(q95),
            components={k: float(np.mean(v)) for k, v in self.components.items()},
            exits={r.name.lower(): int(np.sum(self.exit_reason == r)) for r in ExitReason},
        )


def delta_hedge(
    surface: ValueSurface,
    bond: ConvertibleBond,
    market: MarketData,
    paths: SpotPaths,
    *,
    purchase_price: float | None = None,
    costs: HedgeCosts | None = None,
    rebalance_every: int = 1,
    hedge_ratio: float = 1.0,
    default: DefaultScenario | None = None,
    remark: Remark | None = None,
    hedge_surface: DeltaSource | None = None,
) -> HedgeResult:
    """Simulate a long bond, short ``hedge_ratio·Δ`` shares book along ``paths``.

    ``surface`` and ``bond`` must describe the same contract seen from ``t = 0``;
    ``market`` gives the funding rate, dividend yield and borrow cost of the book
    (normally the market the surface was priced in). ``default`` gives the recovery
    and jump of the paths that default; it must be the scenario the paths were
    simulated with. ``remark`` switches the marks to another surface at its date
    (the step whose end is the first time at or after it). ``hedge_surface`` takes
    the Delta from another model while the bond stays marked and exercised on
    ``surface`` (default: ``surface``): with the true model as ``surface``, it
    measures how well another model's Delta hedges.
    """
    require_int_at_least("rebalance_every", rebalance_every, 1)
    c = (costs or HedgeCosts()).share_cost_bps * 1e-4
    fs = (costs or HedgeCosts()).funding_spread
    t = paths.times
    if t[-1] > surface.maturity + _TIME_TOL:
        raise ValidationError("the paths go beyond the maturity of the surface")
    if abs(surface.maturity - bond.maturity) > 1e-9:
        raise ValidationError("surface and bond have different maturities")
    if remark is not None and abs(remark.surface.maturity - surface.maturity) > 1e-9:
        raise ValidationError("the re-marking surface has a different maturity")
    if hedge_surface is not None and abs(hedge_surface.maturity - surface.maturity) > 1e-9:
        raise ValidationError("the hedge surface has a different maturity")
    if np.any(paths.default_index >= 0) and default is None:
        raise ValidationError("paths with defaults need the default scenario")

    q, b = market.dividend_yield, market.borrow_cost
    rates = market.forward_rates(paths.times)  # funding at the forward rate of each step
    kappa, face, T = bond.conversion_ratio, bond.face, bond.maturity
    tol = 1e-6 * face
    n_paths, n_times = paths.spots.shape
    S_all = paths.spots

    pt = surface.at(0.0, S_all[:, 0])
    v_prev, d_prev, g_prev = pt.value, pt.delta, pt.gamma
    model_price = float(v_prev[0])
    p0 = model_price if purchase_price is None else float(purchase_price)

    hedger = hedge_surface if hedge_surface is not None else surface
    comp = {k: np.zeros(n_paths) for k in COMPONENTS}
    held = hedge_ratio * (d_prev if hedge_surface is None else hedger.at(0.0, S_all[:, 0]).delta)
    cost0 = c * np.abs(held) * S_all[:, 0]
    cash = -p0 + held * S_all[:, 0] - cost0
    comp["initial_edge"] += v_prev - p0
    comp["costs"] -= cost0
    open_ = np.ones(n_paths, dtype=bool)
    reason = np.full(n_paths, ExitReason.HELD, dtype=np.int64)
    exit_time = np.full(n_paths, np.nan)

    mtm = np.empty((n_paths, n_times))
    held_hist = np.zeros((n_paths, n_times))
    mtm[:, 0] = v_prev - held * S_all[:, 0] + cash
    held_hist[:, 0] = held
    pay_times = np.array(bond.coupons.payment_times)
    pay_amounts = np.array(bond.coupons.amounts)

    active = surface
    remarked = remark is None
    for k in range(1, n_times):
        t0, t1 = float(t[k - 1]), float(t[k])
        dt = t1 - t0
        s0, s1 = S_all[:, k - 1], S_all[:, k]
        at_maturity = t1 >= T - _TIME_TOL

        # carry over the step
        rate = rates[k - 1] + fs * (cash < 0.0)
        interest = cash * np.expm1(rate * dt)
        paid = sum(market.dividends.within(t0, t1).amounts)  # discrete, owed by the short
        dividends = np.where(open_, -held * (q * s0 * dt + paid), 0.0)
        borrow = np.where(open_, -b * np.maximum(held, 0.0) * s0 * dt, 0.0)
        in_step = (pay_times > t0 + _TIME_TOL) & (pay_times <= t1 + _TIME_TOL)
        in_step &= pay_times < T - _TIME_TOL  # the final coupon is part of the payoff
        coupon = float(pay_amounts[in_step].sum())
        defaulted = open_ & (paths.default_index == k)
        coupons = np.where(open_ & ~defaulted, coupon, 0.0)
        carry = interest + dividends + borrow + coupons
        cash = cash + carry
        comp["carry"] += carry

        # default: recovery or conversion into the post-default share
        if np.any(defaulted) and default is not None:
            s_post = paths.post_default_spot[defaulted]
            payoff = np.full(s_post.shape, default.recovery * face)
            dterms = active.exercise_terms(t1)
            if dterms.can_convert:
                allowed = s0[defaulted] >= dterms.conversion_trigger
                payoff = np.where(allowed, np.maximum(payoff, kappa * s_post), payoff)
            h = held[defaulted]
            closing = c * np.abs(h) * s_post
            before = (v_prev - held * s0)[defaulted]  # book value at t0 excluding cash
            after = payoff - h * s_post - closing
            comp["default"][defaulted] += after - before
            cash[defaulted] += payoff - h * s_post - closing
            held = np.where(defaulted, 0.0, held)
            open_ &= ~defaulted
            reason[defaulted] = ExitReason.DEFAULT
            exit_time[defaulted] = t1

        # mark to the model and attribute
        pt = active.at(t1, s1)
        if at_maturity:
            # exact contractual payoff (the last PDE row is cell-averaged near the strike)
            v = np.maximum(kappa * s1 + bond.cash_on_maturity_conversion, bond.terminal_cash)
            v_fixed = np.maximum(kappa * s0 + bond.cash_on_maturity_conversion, bond.terminal_cash)
        else:
            v, v_fixed = pt.value, active.at(t1, s0).value
        ds = s1 - s0
        theta = v_fixed - v_prev
        gamma = 0.5 * g_prev * ds**2
        slippage = (d_prev - held) * ds
        residual = (v - v_prev) - theta - gamma - d_prev * ds
        for name, val in (
            ("theta", theta),
            ("gamma", gamma),
            ("delta_slippage", slippage),
            ("residual", residual),
        ):
            comp[name] += np.where(open_, val, 0.0)

        # implied vol shock: re-mark on the new surface
        if not remarked and remark is not None and t1 >= remark.time - _TIME_TOL:
            remarked = True
            active = remark.surface
            if not at_maturity:
                pt = active.at(t1, s1)
                comp["vega"] += np.where(open_, pt.value - v, 0.0)
                v = pt.value

        # exercise or maturity
        terms = active.exercise_terms(t1)
        conv = kappa * s1 + terms.conversion_cash
        converts = np.zeros(n_paths, dtype=bool)
        exits = np.zeros(n_paths, dtype=bool)
        if at_maturity:
            exits = open_.copy()
            converts = exits & (conv >= v - tol)
            reason[exits] = ExitReason.MATURITY
        else:
            if terms.can_convert:
                converts = open_ & (s1 >= terms.conversion_trigger) & (v <= conv + tol)
                reason[converts] = ExitReason.CONVERSION
            exits = converts.copy()
            if np.isfinite(terms.put_price):
                put = open_ & ~exits & (v <= terms.put_price + tol)
                reason[put] = ExitReason.PUT
                exits |= put
            if np.isfinite(terms.call_price):
                call = (
                    open_
                    & ~exits
                    & (s1 >= terms.call_trigger)
                    & (np.abs(v - terms.call_price) <= tol)
                )
                reason[call] = ExitReason.CALL
                exits |= call
        if np.any(exits):
            traded = np.where(converts, np.abs(kappa - held), np.abs(held))
            closing = np.where(exits, c * traded * s1, 0.0)
            cash = np.where(exits, cash + v - held * s1 - closing, cash)
            comp["costs"] -= closing
            held = np.where(exits, 0.0, held)
            exit_time[exits] = t1
            open_ &= ~exits

        # rebalance
        if k % rebalance_every == 0 and k < n_times - 1:
            hedge_delta = pt.delta if hedge_surface is None else hedger.at(t1, s1).delta
            target = np.where(open_, hedge_ratio * hedge_delta, 0.0)
            trade = target - held
            fee = np.where(open_, c * np.abs(trade) * s1, 0.0)
            cash = cash + np.where(open_, trade * s1, 0.0) - fee
            comp["costs"] -= fee
            held = target

        mtm[:, k] = np.where(open_, v - held * s1, 0.0) + cash
        held_hist[:, k] = held
        v_prev, d_prev, g_prev = v, pt.delta, pt.gamma

    return HedgeResult(
        times=t,
        spots=S_all,
        mtm=mtm,
        components=comp,
        exit_reason=reason,
        exit_time=exit_time,
        rate=market.risk_free_curve.zero_rate(float(t[-1])),
        purchase_price=p0,
        model_price=model_price,
        hedge_ratio=held_hist,
    )

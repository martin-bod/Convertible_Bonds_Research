r"""Least-squares Monte Carlo (Longstaff–Schwartz) pricer for convertible bonds.

Model
-----
The hedge model of :mod:`cbresearch.pricing.credit` (AFV 2003) with recovery on
the face value: before default the share follows

.. math:: dS/S = (r + p(S)η - q)\,dt + σ\,dW,

and every cash flow is discounted at ``r + p(S)``, a default at ``t`` paying
``max(κS(1 − η), R·F)`` (conversion only while it is allowed). Instead of drawing
default times, each path carries its survival-weighted discount factor and
collects the default payment as a flow ``p · payoff · dt``: this is the
probabilistic form of the hedge-model PDE, with less noise. ``p = 0`` (zero spread)
gives the risk-free model of the trees.

Paths are simulated with **daily** steps (``days_per_year``) so that the trading
day conditions can be counted; the exercise decisions are taken on a coarser grid
(``exercise_per_year``) with every contract event and ex-dividend date on a node.
With a local volatility (``MarketData.local_vol``) each daily step uses ``σ(S, t)``
at the start of the step (log-Euler). With Heston parameters (``MarketData.heston``)
the variance is simulated alongside the share, with full truncation Euler
(Lord et al. 2010): ``v⁺ = max(v, 0)``,

.. math::

    S \leftarrow S\,e^{(r + pη - q - v^+/2)h + \sqrt{v^+ h}\,Z_1}, \qquad
    v \leftarrow v + κ(θ - v^+)h + ξ\sqrt{v^+ h}\,Z_2, \qquad
    Z_2 = ρZ_1 + \sqrt{1 - ρ^2}\,Z_\perp ,

both draws in antithetic pairs; the variance is then a regression state too
(``v, v·x``). With term structures, ``r`` and ``p0`` are the
forward rate and the hazard of the forward spread of each decision interval.

Backward induction
------------------
At each decision node the continuation value is regressed on the parity
``x = κ_path S / F``: ``1, x, x², x³`` and hinges ``max(x − x_q, 0)`` at seven
quantiles of ``x`` (a cubic alone misplaces the conversion and call boundaries by
up to 2% of the price), plus the state of the path-dependent triggers when they
are on (the soft-call day count ``c`` and the contingent conversion flag ``f``,
with ``c, c·x, f, f·x``). The least squares are weighted by ``1/(1 + x)²``: the
realised values scale with ``F + κS``, and on a long, very volatile bond a few
paths at a parity of 100 or more would otherwise set the fit everywhere (ASTS
1.625% 2034, 7 years, σ = 96%: the unweighted rule converted far too early, 80.5
against 89.3 for the PDE; 89.3 once weighted, at 80,000 paths). The rights are
then applied as in
:func:`~cbresearch.pricing.policy.apply_exercise_policy`:

1. issuer call where allowed and the continuation exceeds the payoff on call
   ``max(call, κ_call S + c_conv)``;
2. holder put or conversion where it beats the continuation;
3. otherwise the path keeps its realised (discounted) future value.

The price is the mean over paths at ``t = 0``, with the standard error in the
diagnostics (antithetic pairs averaged first). By default the regressions are
fitted on an independent set of paths (``independent_paths``): fitting and valuing
on the same paths lets the exercise rule see the future and biases the price up
(+0.3 on the example contracts). What remains is the error of the estimated rule:
the holder exercises a little too early (low bias) and the issuer calls a little
off the boundary (high bias), about 0.1–0.2 per 100 at 100,000 paths.

Control variate
---------------
On a long, very volatile bond the values have a heavy right tail: a few paths
where the share explodes before the call protection ends set the mean. The
conversion shares stopped at the bond's exercise time ``τ``,

.. math::

    Z = D_τ κ_τ S_τ + \sum_{t < τ} D_t κ_t S_t \bigl(1 - e^{-(p(1-η)+q)h}\bigr)
        + \sum_{t_i < τ} D_{t_i} κ\,d_i ,

(``D`` the discount at ``r + p``, ``d_i`` the discrete dividends, which drop out
under full protection since then ``κS`` does not move), is a martingale stopped
at a stopping time: ``E[Z] = κ S_0`` exactly, in the discrete scheme as well, and
from any node ``E[Z | t_k] = κ_k S_k``. It is used twice (``control_variate``):

* in the regressions, which fit the time value ``Y − Z`` and add ``κS_k`` back:
  at high parity ``Y ≈ Z``, so the fit no longer chases the tail paths;
* in the price, ``Ȳ − β(Z̄ − κS_0)`` with ``β = cov(Y, Z)/var(Z)``.

On ASTS 1.625% 2034 (σ = 99%, 7.5 years, instantaneous triggers) the price over
six seeds went from 78.9 ± 1.5 to 80.44 ± 0.06 at 20,000 paths (hazard PDE 81.1),
and the reported standard error from 0.4–0.9 to under 0.1, at the same cost.

What the lattice and PDE pricers cannot do
------------------------------------------
* ``soft_call_days=(20, 30)``: the issuer may call only if the share closed at or
  above the trigger on at least 20 of the last 30 trading days.
* ``coco_days=(20, 30)``: before the free conversion date, conversion is allowed
  during a quarter only if the share closed at or above the trigger on at least 20
  of the last 30 trading days of the previous quarter
  (:attr:`~cbresearch.instruments.clauses.ContingentConversion.quarter_start`).
  Before the first quarter end the condition is read on ``S0``.
* ``adjust_conversion_ratio=True``: full dividend protection, path by path; at each
  discrete dividend ``κ ← κ S / (S − D)`` (``S`` cum-dividend), so the holder keeps
  the parity while the call and put prices stay in cash.

``None`` for the day counts gives the instantaneous conditions of the other pricers.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import BoolArray, FloatArray
from cbresearch.core.validation import require_int_at_least
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.bond.bond_floor import bond_floor
from cbresearch.pricing.credit.default_model import HazardModel, RecoveryBasis
from cbresearch.pricing.finite_difference.contract import conversion_cash, dividend_amounts
from cbresearch.pricing.time_grid import (
    ContractTerms,
    build_contract_terms,
    event_aligned_times,
)

DayCount = tuple[int, int]
"""``(days, window)``: at least ``days`` of the last ``window`` trading days."""


def _check_days(name: str, value: DayCount | None) -> None:
    if value is None:
        return
    days, window = value
    if not 1 <= days <= window:
        raise ValidationError(f"{name} must satisfy 1 <= days <= window")


_KNOTS = (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9)
"""Quantiles of the parity where the regression basis has a hinge ``max(x − x_q, 0)``."""


@dataclass(frozen=True, slots=True)
class _Fit:
    """Regression of the continuation value at one decision node."""

    knots: tuple[float, ...]
    beta: FloatArray

    @staticmethod
    def basis(x: FloatArray, extra: list[FloatArray], knots: tuple[float, ...]) -> FloatArray:
        """``1, x, x², x³``, hinges at the knots, and ``e, e·x`` per extra state."""
        cols = [np.ones_like(x), x, x * x, x**3]
        cols += [np.maximum(x - kn, 0.0) for kn in knots]
        for e in extra:
            cols += [e, e * x]
        out: FloatArray = np.column_stack(cols)
        return out

    @classmethod
    def estimate(cls, y: FloatArray, x: FloatArray, extra: list[FloatArray]) -> "_Fit":
        """Least squares of ``y`` on the basis, knots at the quantiles of ``x``.

        Weighted by ``1/(1 + x)²`` (module docstring): the residuals are scaled by
        the level of the bond, ``F + κS``.
        """
        knots = tuple(float(v) for v in np.quantile(x, _KNOTS))
        w = 1.0 + np.abs(x)
        basis = cls.basis(x, extra, knots)
        beta, *_ = np.linalg.lstsq(basis / w[:, None], y / w, rcond=None)
        return cls(knots, beta)

    def predict(self, x: FloatArray, extra: list[FloatArray]) -> FloatArray:
        """Continuation estimate at the given states."""
        if len(self.beta) == 1:
            return np.full(x.shape, float(self.beta[0]))
        out: FloatArray = self.basis(x, extra, self.knots) @ self.beta
        return out


@dataclass(frozen=True, slots=True)
class _Paths:
    """Simulated states on the decision grid (``[node, path]`` arrays)."""

    terms: ContractTerms
    spots: FloatArray
    kappas: FloatArray
    disc: FloatArray
    dflt: FloatArray
    call_ok: BoolArray
    call_count: FloatArray
    coco_flag: BoolArray
    soft_path: bool
    coco_path: bool
    variances: FloatArray | None = None
    """Heston variance ``max(v, 0)`` at the decision nodes (``None`` without Heston)."""
    share_flows: FloatArray | None = None
    """Control variate: flows of the conversion shares ``κS`` over ``(t_k, t_k+1]``
    valued at ``t_k``, plus the dividend they receive at ``t_k`` (``None`` without
    the control)."""


@dataclass(frozen=True, slots=True)
class MonteCarloPricer:
    """Longstaff–Schwartz pricer under the hedge model (see the module docstring).

    Parameters
    ----------
    n_paths
        Number of paths (even: antithetic pairs).
    seed
        Seed of the random generator (results are reproducible).
    days_per_year
        Simulation steps per year (trading days).
    exercise_per_year
        Approximate number of exercise decision dates per year.
    model
        Default assumptions; only the ``face`` recovery basis is supported.
    soft_call_days, coco_days
        Trading-day conditions of the soft call and the contingent conversion;
        ``None`` for the instantaneous condition.
    adjust_conversion_ratio
        Full dividend protection by adjustment of the conversion ratio at each
        discrete dividend of the market.
    independent_paths
        Fit the regressions on a separate set of paths (seed ``seed + 1``) and value
        on the main set, which removes the upward foresight bias of in-sample
        regressions (twice the time).
    control_variate
        Correct the price with the share stopped at the bond's exercise time, whose
        mean is known (``S0``): see *Control variate* in the module docstring.
    """

    n_paths: int = 20_000
    seed: int = 42
    days_per_year: int = 252
    exercise_per_year: int = 52
    model: HazardModel = field(default_factory=HazardModel)
    soft_call_days: DayCount | None = (20, 30)
    coco_days: DayCount | None = (20, 30)
    adjust_conversion_ratio: bool = False
    independent_paths: bool = True
    control_variate: bool = True

    def __post_init__(self) -> None:
        require_int_at_least("n_paths", self.n_paths, 2)
        if self.n_paths % 2:
            raise ValidationError("n_paths must be even (antithetic pairs)")
        require_int_at_least("days_per_year", self.days_per_year, 1)
        require_int_at_least("exercise_per_year", self.exercise_per_year, 1)
        _check_days("soft_call_days", self.soft_call_days)
        _check_days("coco_days", self.coco_days)
        if self.model.basis is RecoveryBasis.BOND_COMPONENT and self.model.recovery > 0.0:
            raise ValidationError("the Monte Carlo pricer supports the face recovery basis only")

    @property
    def name(self) -> str:
        """Model identifier."""
        return "monte_carlo_lsm"

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Return the Longstaff–Schwartz price and its standard error (diagnostics)."""
        if self.independent_paths:
            return self._value(bond, market, self.fit_rule(bond, market), frozen=False)
        paths = self._simulate(bond, market, self.seed)
        values, control, _ = self._backward(bond, paths, None)
        return self._result(bond, market, values, control, paths.terms.n_steps, frozen=False)

    def fit_rule(self, bond: ConvertibleBond, market: MarketData) -> list["_Fit"]:
        """Fit the exercise rule: the regressions of every decision node.

        On the independent set of paths (seed ``seed + 1``) when ``independent_paths``,
        else in-sample on the valuation paths.
        """
        seed = self.seed + 1 if self.independent_paths else self.seed
        _, _, fits = self._backward(bond, self._simulate(bond, market, seed), None)
        return fits

    def with_frozen_rule(self, bond: ConvertibleBond, market: MarketData) -> "FrozenRulePricer":
        """Return a pricer that values ``bond`` with the exercise rule fitted on ``market``.

        For bump Greeks (:mod:`cbresearch.risk.greeks`): refitting the regressions on
        each bumped market moves the exercise rule between the up and down prices, a
        noise that a finite difference divides by a small bump. The optimal rule is
        stationary, so keeping it fixed changes the price only to second order
        (envelope theorem). On AMZN 0.75% 2030 under Heston this brings the standard
        deviation of the Delta over seeds from 2.0 to 1.2 points of the conversion
        shares (4.7 to 1.7 with a flat σ and trading-day triggers).
        """
        return FrozenRulePricer(self, bond, tuple(self.fit_rule(bond, market)))

    def _value(
        self, bond: ConvertibleBond, market: MarketData, fits: list["_Fit"], *, frozen: bool
    ) -> PricingResult:
        """Value the main paths (seed ``seed``) with a given exercise rule."""
        paths = self._simulate(bond, market, self.seed)
        values, control, _ = self._backward(bond, paths, fits)
        return self._result(bond, market, values, control, paths.terms.n_steps, frozen=frozen)

    def _result(
        self,
        bond: ConvertibleBond,
        market: MarketData,
        values: FloatArray,
        control: FloatArray | None,
        n_exercise_dates: int,
        *,
        frozen: bool,
    ) -> PricingResult:
        half = self.n_paths // 2
        pairs = 0.5 * (values[:half] + values[half:])
        raw_price = float(pairs.mean())
        raw_stderr = float(pairs.std(ddof=1) / math.sqrt(half))
        beta = 0.0
        if control is not None:
            cpairs = 0.5 * (control[:half] + control[half:])
            var = float(cpairs.var(ddof=1))
            if var > 0.0:
                beta = float(np.cov(pairs, cpairs, ddof=1)[0, 1] / var)
                pairs = pairs - beta * (cpairs - bond.conversion_ratio * market.spot)
        price = float(pairs.mean())
        stderr = float(pairs.std(ddof=1) / math.sqrt(half))
        cv_info: dict[str, object] = {"control_variate": control is not None}
        if control is not None:
            cv_info |= {
                "cv_beta": beta,
                "price_without_cv": raw_price,
                "stderr_without_cv": raw_stderr,
            }
        return PricingResult(
            price=price,
            model=self.name,
            bond_floor=bond_floor(bond, market),
            parity=float(bond.parity(market.spot)),
            accrued_interest=bond.accrued_interest(0.0),
            diagnostics={
                "stderr": stderr,
                "n_paths": self.n_paths,
                "seed": self.seed,
                "soft_call_days": self.soft_call_days,
                "coco_days": self.coco_days,
                "adjust_conversion_ratio": self.adjust_conversion_ratio,
                "independent_paths": self.independent_paths,
                "heston": market.heston is not None,
                "frozen_rule": frozen,
                "n_exercise_dates": n_exercise_dates,
                **cv_info,
            },
        )

    # ------------------------------------------------------------------ internals

    def _simulate(self, bond: ConvertibleBond, market: MarketData, seed: int) -> "_Paths":
        """Simulate the paths and the path-dependent states on the decision grid."""
        T = bond.maturity
        ex_dates = market.dividends_before(T).times
        n_ex = max(1, math.ceil(T * self.exercise_per_year - 1e-9))
        times = event_aligned_times(bond, n_ex, ex_dates)
        terms = build_contract_terms(bond, times)
        divs = dividend_amounts(times, market, T)
        N = terms.n_steps
        n, F = self.n_paths, bond.face
        q = market.equity_yield
        local = market.local_vol is not None
        hes = market.heston
        m = self.model
        eta, rec = m.eta, m.recovery
        # forward rate and base hazard of each decision interval (term structures)
        rates = market.forward_rates(times)
        hazards = m.base_hazards(market, times)

        # trigger levels
        cp = bond.conversion_price
        call_levels = [
            (p.start, p.end, p.trigger * cp) for p in bond.calls.periods if p.trigger is not None
        ]
        soft_path = self.soft_call_days is not None and bool(call_levels)
        coco = bond.contingent_conversion
        coco_path = self.coco_days is not None and coco is not None and coco.until > 0.0
        coco_level = coco.trigger * cp if coco is not None else math.inf

        def call_level(t: float) -> float:
            """Trigger of the soft-call period active at ``t`` or the next one."""
            for _start, end, level in call_levels:
                if t <= end + 1e-12:
                    return level
            return math.inf

        rng = np.random.default_rng(seed)
        S = np.full(n, market.spot)
        kappa = np.full(n, bond.conversion_ratio)

        spots = np.empty((N + 1, n))
        # read-only broadcasts where a state never changes (memory: nodes x paths)
        track_kappa = self.adjust_conversion_ratio and bool(np.any(divs > 0.0))
        defaults = bool(np.any(hazards > 0.0))
        kappas = (
            np.empty((N + 1, n))
            if track_kappa
            else np.broadcast_to(np.float64(bond.conversion_ratio), (N + 1, n))
        )
        disc = np.empty((N, n))  # discount factor from node k to node k + 1
        # default flows over (t_k, t_k+1], valued at t_k
        dflt = np.zeros((N, n)) if defaults else np.broadcast_to(np.float64(0.0), (N, n))
        call_ok = np.zeros((N + 1, n), dtype=bool)
        call_count = (
            np.zeros((N + 1, n)) if soft_path else np.broadcast_to(np.float64(0.0), (N + 1, n))
        )
        coco_flag = np.ones((N + 1, n), dtype=bool)
        share_flows = np.zeros((N, n)) if self.control_variate else None
        drop = np.zeros(n)  # dividend paid at the current node (control variate)
        v = np.full(n, hes.v0) if hes is not None else None
        variances = np.empty((N + 1, n)) if hes is not None else None

        # trading-day memory
        sw = self.soft_call_days[1] if self.soft_call_days is not None else 1
        cw = self.coco_days[1] if self.coco_days is not None else 1
        soft_mem = np.zeros((sw, n), dtype=bool)
        coco_mem = np.zeros((cw, n), dtype=bool)
        if soft_path:
            soft_mem[:] = call_level(0.0) <= S
        flag = coco_level <= S  # condition read on S0 before the first quarter end
        if coco_path:
            coco_mem[:] = flag
        day = 0
        next_quarter = math.inf
        if coco_path and coco is not None:
            k = math.floor(-coco.quarter_start * 4.0) + 1
            next_quarter = coco.quarter_start + k / 4.0

        def record(k: int) -> None:
            spots[k] = S
            if variances is not None and v is not None:
                variances[k] = np.maximum(v, 0.0)
            if track_kappa:
                kappas[k] = kappa
            if soft_path and self.soft_call_days is not None:
                cnt = soft_mem.sum(axis=0)
                call_count[k] = cnt / self.soft_call_days[1]
                call_ok[k] = cnt >= self.soft_call_days[0]
            else:
                call_ok[k] = terms.call_trigger[k] <= S
            if coco is None or not coco.is_active(float(times[k])):
                coco_flag[k] = True
            elif coco_path:
                coco_flag[k] = flag
            else:
                coco_flag[k] = coco_level <= S

        record(0)
        for k in range(N):
            t0, t1 = float(times[k]), float(times[k + 1])
            m_sub = max(1, math.ceil((t1 - t0) * self.days_per_year - 1e-9))
            h = (t1 - t0) / m_sub
            can_conv = bool(terms.can_convert[k])
            r, p0 = float(rates[k]), float(hazards[k])
            df = np.ones(n)
            flows = np.zeros(n)
            sflows = drop
            for j in range(m_sub):
                t = t0 + j * h
                p = m.hazard_rate(S, bond, market, p0)
                # default flow at the start of the sub-step (left point)
                if np.any(p > 0.0):
                    conv_ok = can_conv & (
                        np.ones(n, dtype=bool)
                        if coco is None or not coco.is_active(t)
                        else (flag if coco_path else coco_level <= S)
                    )
                    payoff = np.maximum(np.where(conv_ok, kappa * S * (1.0 - eta), 0.0), rec * F)
                    flows += df * p * payoff * h
                if share_flows is not None:
                    # E[e^{-(r+p)h} S'] = S e^{-(p(1-η)+q)h}: the rest is paid out
                    sflows = sflows + df * kappa * S * -np.expm1(-(p * (1.0 - eta) + q) * h)
                df *= np.exp(-(r + p) * h)
                half = n // 2
                z = rng.standard_normal(half)
                z = np.concatenate((z, -z))
                if hes is not None and v is not None:
                    vp = np.maximum(v, 0.0)
                    sigma = np.sqrt(vp)
                    zp = rng.standard_normal(half)
                    z2 = hes.rho * z + math.sqrt(1.0 - hes.rho**2) * np.concatenate((zp, -zp))
                    v = v + hes.kappa * (hes.theta - vp) * h + hes.xi * np.sqrt(vp * h) * z2
                else:
                    sigma = market.vol_at(S, t) if local else market.volatility
                S = S * np.exp((r + p * eta - q - 0.5 * sigma**2) * h + sigma * math.sqrt(h) * z)
                day += 1
                tt = t + h
                if soft_path:
                    soft_mem[day % sw] = call_level(tt) <= S
                if coco_path:
                    coco_mem[day % cw] = coco_level <= S
                    if tt >= next_quarter - 1e-12 and self.coco_days is not None:
                        flag = coco_mem.sum(axis=0) >= self.coco_days[0]
                        next_quarter += 0.25
            disc[k] = df
            if defaults:
                dflt[k] = flows
            if share_flows is not None:
                share_flows[k] = sflows
            record(k + 1)
            # ex-dividend at t1: decisions above see the cum-dividend share
            d = float(divs[k + 1])
            drop = np.zeros(n)
            if d > 0.0:
                ex = np.maximum(S - d, 1e-12 * S)
                if self.adjust_conversion_ratio:
                    kappa = kappa * S / ex  # κS unchanged: the dividend buys shares
                else:
                    drop = kappa * (S - ex)
                S = ex

        return _Paths(
            terms,
            spots,
            kappas,
            disc,
            dflt,
            call_ok,
            call_count,
            coco_flag,
            soft_path,
            coco_path,
            variances,
            share_flows,
        )

    def _backward(
        self, bond: ConvertibleBond, paths: "_Paths", fits: list["_Fit"] | None
    ) -> tuple[FloatArray, FloatArray | None, list["_Fit"]]:
        """Backward induction; fits the regressions unless ``fits`` is given.

        Returns the path values, the control variate (the share stopped at the
        bond's exercise time, ``None`` without the control) and the fits.
        """
        terms = paths.terms
        N = terms.n_steps
        n = paths.spots.shape[1]
        state = (paths.spots, paths.kappas, paths.call_ok, paths.coco_flag)
        redeem = bond.redemption_amount + float(terms.coupon[N])
        Y = np.full(n, redeem)
        Y, _ = self._exercise(bond, terms, N, Y, Y.copy(), *(a[N] for a in state))
        flows = paths.share_flows
        Z = paths.kappas[N] * paths.spots[N] if flows is not None else None
        new_fits: list[_Fit] = []
        for k in range(N - 1, -1, -1):
            Y = paths.disc[k] * Y + paths.dflt[k]
            if Z is not None and flows is not None:
                Z = paths.disc[k] * Z + flows[k]
            x = paths.kappas[k] * paths.spots[k] / bond.face
            extra: list[FloatArray] = []
            if paths.soft_path:
                extra.append(paths.call_count[k])
            if paths.coco_path:
                extra.append(paths.coco_flag[k].astype(np.float64))
            if paths.variances is not None:
                extra.append(paths.variances[k])
            # with the control, regress the time value Y - Z: E[Z | t_k] = κS_k exactly
            # (the conversion shares stopped at the bond's exercise time), so κS_k is
            # added back
            shares = paths.kappas[k] * paths.spots[k]
            target = Y - Z if Z is not None else Y
            if fits is not None:
                fit = fits[N - 1 - k]
            elif k == 0 or np.ptp(x) < 1e-12:
                fit = _Fit((), np.array([float(target.mean())]))
            else:
                fit = _Fit.estimate(target, x, extra)
            new_fits.append(fit)
            cont = fit.predict(x, extra) + (shares if Z is not None else 0.0)
            Y, stopped = self._exercise(bond, terms, k, Y, cont, *(a[k] for a in state))
            if Z is not None:
                Z = np.where(stopped, shares, Z)
            Y = Y + float(terms.coupon[k])
        return Y, Z, new_fits

    def _exercise(
        self,
        bond: ConvertibleBond,
        terms: ContractTerms,
        k: int,
        realised: FloatArray,
        cont: FloatArray,
        S: FloatArray,
        kappa: FloatArray,
        call_ok: BoolArray,
        coco_ok: BoolArray,
    ) -> tuple[FloatArray, BoolArray]:
        """Apply call, put and conversion at node ``k`` given the continuation estimate.

        Returns the values and the paths stopped at ``k`` (called, put or converted).
        """
        t = float(terms.times[k])
        cash = conversion_cash(bond, terms, k)
        can_convert = bool(terms.can_convert[k])
        conv = kappa * S + cash
        out = realised.copy()
        decided = np.zeros(S.shape, dtype=bool)

        call = float(terms.call_price[k])
        if np.isfinite(call):
            extra = (
                bond.make_whole.additional(t, S)
                if bond.make_whole is not None and bond.make_whole.on_call
                else 0.0
            )
            conv_call = (kappa + extra) * S + cash
            payoff = np.maximum(call, conv_call) if can_convert else np.full(S.shape, call)
            called = call_ok & (cont > payoff)
            out = np.where(called, payoff, out)
            decided |= called

        put = float(terms.put_price[k])
        best = cont.copy()
        choice = np.zeros(S.shape, dtype=bool)
        value = np.zeros(S.shape)
        if np.isfinite(put):
            better = put > best
            value = np.where(better, put, value)
            best = np.maximum(best, put)
            choice |= better
        if can_convert:
            better = coco_ok & (conv > best)
            value = np.where(better, conv, value)
            choice |= better
        choice &= ~decided
        out = np.where(choice, value, out)
        return out, decided | choice


@dataclass(frozen=True, slots=True)
class FrozenRulePricer:
    """Value one bond with an exercise rule fitted once.

    Made by :meth:`MonteCarloPricer.with_frozen_rule`.

    Any other bond, such as the contract rolled by a day for Theta, whose decision
    grid differs, is priced by the underlying pricer with its own fit.
    """

    pricer: MonteCarloPricer
    bond: ConvertibleBond
    fits: tuple[_Fit, ...]

    @property
    def name(self) -> str:
        """Model identifier."""
        return self.pricer.name

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Price with the frozen rule when ``bond`` is the bond it was fitted for."""
        if bond is not self.bond:
            return self.pricer.price(bond, market)
        return self.pricer._value(bond, market, list(self.fits), frozen=True)


__all__ = ["DayCount", "FrozenRulePricer", "MonteCarloPricer"]

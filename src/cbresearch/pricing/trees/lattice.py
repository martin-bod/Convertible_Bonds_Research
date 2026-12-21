r"""Recombining lattices and the shared backward-induction engine.

A lattice geometry gives the share prices at each level and the risk-neutral
expectation operator from one level to the previous one. The engine
(:func:`roll_back`) is shared by every tree model and differs only by the
**discounting scheme**:

``risk_free``
    ``V = e^{-rΔt} E[V'] + coupon``. Ignores credit risk.
``risky``
    ``V = e^{-(r+r_c)Δt} E[V'] + coupon``. Treats the equity upside as credit-risky.
``blended``
    Goldman Sachs (1994): the discount rate at a node is
    ``p·r + (1 − p)·(r + r_c)``, where ``p`` is the risk-neutral probability of
    ending in conversion, propagated through the tree.
``tf``
    Tsiveriotis–Fernandes (1998): two components. The cash part is discounted at
    ``r + r_c``, the equity part ``E = V − C`` at ``r``:

    .. math::

        C_h = e^{-(r+r_c)Δt} E[C'] + coupon, \qquad
        V_h = C_h + e^{-rΔt} E[V' - C']

With ``r_c = 0`` the four schemes give identical prices.

Term structures: the nodes keep a constant spacing, while the transition
probabilities use the drift ``r_n − q`` of each level (``drifts``) and the
discount factors the forward rate and spread of each step.

Coupons are added after the exercise policy (decisions are taken ex-coupon, see
:mod:`cbresearch.pricing.time_grid`). ``call_treatment`` only matters for the
``tf`` scheme (see :class:`~cbresearch.pricing.policy.CallTreatment`).

Every scheme then applies :func:`cbresearch.pricing.policy.apply_exercise_policy`.
At maturity the holding value is the redemption cash ``R`` plus the coupon paid at
the last node.
"""

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np
from scipy.special import ndtr

from cbresearch.core.exceptions import ArbitrageError, ValidationError
from cbresearch.core.types import FloatArray, IntArray
from cbresearch.core.validation import require_positive
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.policy import (
    CallTreatment,
    PolicyResult,
    Region,
    apply_exercise_policy,
)
from cbresearch.pricing.time_grid import ContractTerms

_N_STORED_LEVELS = 3


class Discounting(StrEnum):
    """Discounting scheme of the backward induction (see module docstring)."""

    RISK_FREE = "risk_free"
    RISKY = "risky"
    BLENDED = "blended"
    TF = "tf"


class LatticeGeometry(Protocol):
    """Node positions and transition probabilities of a recombining lattice."""

    def spots(self, level: int) -> FloatArray:
        """Share prices at ``level`` (increasing order)."""
        ...

    def expectation(self, next_values: FloatArray) -> FloatArray:
        """Undiscounted risk-neutral expectation from level ``n + 1`` to level ``n``."""
        ...


def _all_drifts(drift: float, drifts: FloatArray | None) -> list[float]:
    """Distinct drifts of a lattice, for the probability checks."""
    if drifts is None:
        return [drift]
    return [float(x) for x in np.unique(drifts)]


def _level_drift(drift: float, drifts: FloatArray | None, level: int) -> float:
    """Drift from ``level`` to ``level + 1``."""
    if drifts is None:
        return drift
    return float(drifts[min(max(level, 0), len(drifts) - 1)])


@dataclass(frozen=True, slots=True)
class BinomialGeometry:
    r"""Cox–Ross–Rubinstein lattice.

    ``u = e^{σ√Δt}``, ``d = 1/u``, ``p = (e^{(r−q)Δt} − d)/(u − d)``. Level ``n``
    has ``n + 1`` nodes ``S_0 u^{2j − n}``, ``j = 0..n``.
    """

    spot: float
    volatility: float
    drift: float  # r - q
    dt: float
    drifts: FloatArray | None = None
    """Optional drift ``r_n − q`` from level ``n`` to ``n + 1`` (term structures)."""

    def __post_init__(self) -> None:
        require_positive("dt", self.dt)
        for mu in _all_drifts(self.drift, self.drifts):
            p = self._up(mu)
            if not 0.0 < p < 1.0:
                raise ArbitrageError(
                    f"CRR probability p={p:.6g} not in (0, 1): increase the number of steps "
                    f"(need Δt < σ²/(r−q)²)"
                )

    def _up(self, drift: float) -> float:
        u = math.exp(self.log_step)
        d = 1.0 / u
        return (math.exp(drift * self.dt) - d) / (u - d)

    @property
    def log_step(self) -> float:
        """``σ√Δt``."""
        return self.volatility * math.sqrt(self.dt)

    @property
    def up_probability(self) -> float:
        """Risk-neutral probability of an up move (constant drift)."""
        return self._up(self.drift)

    def spots(self, level: int) -> FloatArray:
        """``S_0 e^{(2j − n)σ√Δt}``."""
        j = np.arange(level + 1, dtype=np.float64)
        return self.spot * np.exp((2.0 * j - level) * self.log_step)

    def expectation(self, next_values: FloatArray) -> FloatArray:
        """``p·V_up + (1 − p)·V_down``."""
        p = self._up(_level_drift(self.drift, self.drifts, len(next_values) - 2))
        return p * next_values[1:] + (1.0 - p) * next_values[:-1]


@dataclass(frozen=True, slots=True)
class TrinomialGeometry:
    r"""Trinomial lattice in ``x = ln S`` with ``Δx = λσ√Δt``.

    With ``ν = r − q − σ²/2`` and ``a = (σ²Δt + ν²Δt²)/Δx²``, the probabilities
    ``p_u = (a + νΔt/Δx)/2``, ``p_d = (a − νΔt/Δx)/2``, ``p_m = 1 − a`` match the
    first two moments of ``ln S`` over a step. Level ``n`` has ``2n + 1`` nodes
    ``S_0 e^{jΔx}``, ``j = −n..n``. The default ``λ = √3`` gives ``p_m ≈ 2/3``.
    """

    spot: float
    volatility: float
    drift: float  # r - q
    dt: float
    stretch: float = math.sqrt(3.0)
    drifts: FloatArray | None = None
    """Optional drift ``r_n − q`` from level ``n`` to ``n + 1`` (term structures)."""

    def __post_init__(self) -> None:
        require_positive("dt", self.dt)
        require_positive("stretch", self.stretch)
        for mu in _all_drifts(self.drift, self.drifts):
            pu, pm, pd = self._probabilities(mu)
            if min(pu, pm, pd) < 0.0:
                raise ArbitrageError(
                    f"trinomial probabilities ({pu:.4g}, {pm:.4g}, {pd:.4g}) not all >= 0: "
                    "increase the number of steps or adjust the stretch λ (need λ >= 1)"
                )

    @property
    def log_step(self) -> float:
        """``Δx = λσ√Δt``."""
        return self.stretch * self.volatility * math.sqrt(self.dt)

    @property
    def probabilities(self) -> tuple[float, float, float]:
        """``(p_u, p_m, p_d)`` (constant drift)."""
        return self._probabilities(self.drift)

    def _probabilities(self, drift: float) -> tuple[float, float, float]:
        nu = drift - 0.5 * self.volatility**2
        dx = self.log_step
        a = (self.volatility**2 * self.dt + (nu * self.dt) ** 2) / dx**2
        b = nu * self.dt / dx
        return 0.5 * (a + b), 1.0 - a, 0.5 * (a - b)

    def spots(self, level: int) -> FloatArray:
        """``S_0 e^{jΔx}``, ``j = −n..n``."""
        j = np.arange(-level, level + 1, dtype=np.float64)
        return self.spot * np.exp(j * self.log_step)

    def expectation(self, next_values: FloatArray) -> FloatArray:
        """``p_u V_up + p_m V_mid + p_d V_down``."""
        level = (len(next_values) - 3) // 2
        pu, pm, pd = self._probabilities(_level_drift(self.drift, self.drifts, level))
        return pu * next_values[2:] + pm * next_values[1:-1] + pd * next_values[:-2]


@dataclass(frozen=True, slots=True)
class EscrowedGeometry:
    r"""Lattice on ``S* = S − PV(dividends)`` with the dividends added back at each node.

    ``offsets[n]`` is the value at ``t_n`` of the cash dividends going ex at or after
    ``t_n`` (a node on an ex-date is cum-dividend), so node spots are
    ``S*_{n,j} + offsets[n]`` and the transition probabilities are those of ``S*``.
    """

    base: LatticeGeometry
    offsets: FloatArray

    def spots(self, level: int) -> FloatArray:
        """Share prices at ``level``: escrowed spot plus the remaining dividends."""
        out: FloatArray = self.base.spots(level) + self.offsets[level]
        return out

    def expectation(self, next_values: FloatArray) -> FloatArray:
        """Return the expectation of the underlying escrowed lattice."""
        return self.base.expectation(next_values)


@dataclass(frozen=True, slots=True)
class LatticeLevel:
    """Values stored at one of the first lattice levels (used for Greeks)."""

    time: float
    spots: FloatArray
    value: FloatArray
    cash: FloatArray | None


@dataclass(frozen=True, slots=True)
class LatticeSolution:
    """Result of a backward induction.

    ``levels[k]`` holds level ``k`` for ``k < 3``; ``levels[0]`` is the root.
    ``conversion_probability`` is only set by the ``blended`` scheme.
    """

    value: float
    cash: float | None
    levels: tuple[LatticeLevel, ...]
    conversion_probability: float | None


def _apply(
    hold_v: FloatArray,
    hold_c: FloatArray,
    spots: FloatArray,
    bond: ConvertibleBond,
    terms: ContractTerms,
    n: int,
    call_treatment: CallTreatment,
) -> PolicyResult:
    return apply_exercise_policy(
        hold_v,
        hold_c,
        spots,
        conversion_ratio=bond.conversion_ratio,
        conversion_cash=float(terms.accrued[n]) if bond.accrued_on_conversion else 0.0,
        can_convert=bool(terms.can_convert[n]),
        call_price=float(terms.call_price[n]),
        call_trigger=float(terms.call_trigger[n]),
        put_price=float(terms.put_price[n]),
        call_treatment=call_treatment,
        conversion_trigger=float(terms.conversion_trigger[n]),
        call_conversion_ratio=bond.call_conversion_ratio(float(terms.times[n]), spots),
    )


def _converted(region: IntArray) -> FloatArray:
    converted = (region == Region.CONVERT) | (region == Region.FORCED_CONVERSION)
    return np.asarray(converted, dtype=np.float64)


def _smoothed_last_step(
    spots: FloatArray,
    bond: ConvertibleBond,
    terms: ContractTerms,
    market: MarketData,
    dt: float,
) -> tuple[FloatArray, FloatArray, FloatArray] | None:
    r"""Exact one-step expectations of the maturity payoff (Broadie–Detemple smoothing).

    Over the last step the share is lognormal, so for nodes at ``T − Δt`` the
    undiscounted expectations of the maturity values have closed forms. With the
    redemption cash ``R_c``, the conversion cash ``c_conv``,
    ``K = (R_c − c_conv)/κ`` and the forward ``F = S e^{(r−q)Δt}``:

    .. math::

        \mathbb{E}[C_T] = R_c N(-d_2) + c_{conv} N(d_2), \quad
        \mathbb{E}[E_T] = \kappa F N(d_1), \quad
        \mathbb{P}[\text{conversion}] = N(d_2)

    This removes the digital-type discontinuity of the TF cash component at
    maturity, which otherwise makes the TF tree converge erratically. Returns
    ``None`` (no smoothing) if a call or put is active at maturity or conversion is
    not allowed there.
    """
    N = terms.n_steps
    if (
        not terms.can_convert[N]
        or terms.conversion_trigger[N] > 0.0
        or np.isfinite(terms.call_price[N])
        or np.isfinite(terms.put_price[N])
    ):
        return None
    kappa = bond.conversion_ratio
    redeem = bond.redemption_amount + float(terms.coupon[N])
    conv_cash = float(terms.accrued[N]) if bond.accrued_on_conversion else 0.0
    strike = (redeem - conv_cash) / kappa
    if strike <= 0.0:
        return None
    rate = float(market.forward_rates(terms.times[-2:])[0])
    forward = spots * math.exp((rate - market.equity_yield) * dt)
    sd = market.volatility * math.sqrt(dt)
    d1 = (np.log(forward / strike) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    n_d2 = ndtr(d2)
    exp_cash = redeem * ndtr(-d2) + conv_cash * n_d2
    exp_value = exp_cash + kappa * forward * ndtr(d1)
    return exp_value, exp_cash, n_d2


def roll_back(
    geometry: LatticeGeometry,
    terms: ContractTerms,
    bond: ConvertibleBond,
    market: MarketData,
    discounting: Discounting,
    *,
    smoothing: bool = True,
    call_treatment: CallTreatment = CallTreatment.EQUITY,
) -> LatticeSolution:
    """Value ``bond`` by backward induction on a lattice with uniform time steps.

    If ``smoothing`` is set and applicable, the last step uses the exact
    lognormal expectations of :func:`_smoothed_last_step` instead of the lattice
    branches.
    """
    times = terms.times
    N = terms.n_steps
    steps = np.diff(times)
    dt = float(steps[0])
    if not np.allclose(steps, dt, rtol=1e-10, atol=1e-14):
        raise ValidationError("lattice pricing requires a uniform time grid")

    scheme = Discounting(discounting)
    rates = market.forward_rates(times)
    risky = rates + market.forward_spreads(times)

    smoothed = (
        _smoothed_last_step(geometry.spots(N - 1), bond, terms, market, dt) if smoothing else None
    )
    stored: list[LatticeLevel] = []
    if smoothed is None:
        # maturity: holding value is the redemption cash (+ coupon paid at the last node)
        spots = geometry.spots(N)
        redeem = np.full(spots.shape, bond.redemption_amount + terms.coupon[N])
        res = _apply(redeem, redeem.copy(), spots, bond, terms, N, call_treatment)
        value, cash = res.value, res.cash
        prob = _converted(res.region)
        if N < _N_STORED_LEVELS:
            stored.append(LatticeLevel(float(times[N]), spots, value, cash))
    else:
        value = cash = prob = np.empty(0)

    for n in range(N - 1, -1, -1):
        spots = geometry.spots(n)
        cpn = float(terms.coupon[n])
        df_r = math.exp(-float(rates[n]) * dt)
        df_y = math.exp(-float(risky[n]) * dt)
        if smoothed is not None and n == N - 1:
            ev, ec, ep = smoothed
        else:
            ev = geometry.expectation(value)
            ec = geometry.expectation(cash) if scheme is Discounting.TF else ev
            ep = geometry.expectation(prob) if scheme is Discounting.BLENDED else ev
        if scheme is Discounting.TF:
            hold_c = df_y * ec
            hold_v = hold_c + df_r * (ev - ec)
        elif scheme is Discounting.RISK_FREE:
            hold_v = df_r * ev
            hold_c = hold_v
        elif scheme is Discounting.RISKY:
            hold_v = df_y * ev
            hold_c = hold_v
        else:  # BLENDED
            rate = ep * float(rates[n]) + (1.0 - ep) * float(risky[n])
            hold_v = np.exp(-rate * dt) * ev
            hold_c = hold_v
        res = _apply(hold_v, hold_c, spots, bond, terms, n, call_treatment)
        # coupon paid after the (ex-coupon) exercise decisions: V(t-) = V(t+) + K
        value, cash = res.value + cpn, res.cash + cpn
        if scheme is Discounting.BLENDED:
            prob = np.where(res.region == Region.HOLD, ep, _converted(res.region))
        if n < _N_STORED_LEVELS:
            stored.append(
                LatticeLevel(
                    float(times[n]), spots, value, cash if scheme is Discounting.TF else None
                )
            )

    stored.reverse()
    return LatticeSolution(
        value=float(value[0]),
        cash=float(cash[0]) if scheme is Discounting.TF else None,
        levels=tuple(stored),
        conversion_probability=float(prob[0]) if scheme is Discounting.BLENDED else None,
    )

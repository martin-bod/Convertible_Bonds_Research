r"""Convertible bond PDE with a Poisson default process (AFV 2003 "hedge model").

Equations
---------
With ``τ = T − t``, ``x = ln S``, a hazard rate ``p = p(S)`` and the default
assumptions of :class:`~cbresearch.pricing.credit.default_model.HazardModel`, let

.. math::

    \mathcal{P} u = \tfrac12 σ^2 u_{xx} + (r + pη - q - \tfrac12σ^2) u_x .

The share drifts at ``r + pη − q`` before default (its expected jump ``−ηS`` on
default is compensated), and every claim is discounted at ``r + p``. In the
continuation region (AFV eq. 4.6)

.. math::

    V_τ = \mathcal{P} V - (r + p) V + p \max\big(κS(1-η),\, R X\big),

subject to the usual put, call and conversion constraints
(:func:`~cbresearch.pricing.finite_difference.contract.exercise_obstacles`).
Conversion on default is only possible while conversion is allowed.

Recovery bases
--------------
``face`` (``X = F``)
    The default payment is known, so ``V`` solves one linear complementarity
    problem (LCP) per time step, by penalty iteration.
``bond_component`` (``X = B``)
    AFV (2003, eqs. 4.13-4.14, algorithm A.2). The bond component solves

    .. math:: B_τ = \mathcal{P} B - (r + p(1 - R)) B, \qquad B \le B_c,

    and the equity component ``C = V − B``

    .. math:: C_τ = \mathcal{P} C - (r + p) C + p \max(κS(1-η) - RB, 0),

    with the constraints ``B + C ≥ max(B_p, κS)`` and ``B + C ≤ max(B_c, κS)``.
    Each step: unconstrained ``B`` and ``C``, the constraints of algorithm A.2,
    then ``V`` is re-solved as an LCP with ``RB`` as explicit source, and
    ``B = min(B, V)``, ``C = V − B``. With ``R = 0`` both bases give the same ``V``.

Local volatility
----------------
With ``MarketData.local_vol`` the nodes carry ``σ(S, t)`` read at the middle of each
time step (in the diffusion and in the drift ``−σ²/2``).

Term structures
---------------
Each time step uses the forward rate ``r_n`` and the hazard
``p0_n = r_{c,n}/(1 − R)`` of the forward spread of its interval.

Special cases
-------------
* ``η = 1, R = 0``: no source term; the problem is the no-default one with ``r``
  replaced by ``r + p`` (Takahashi et al. 2001, Andersen and Buffum 2003).
* ``η = 0, R = 0``: ``V_τ = \mathcal{L}V − p(V − κS)``: discounting at ``r + p`` where
  ``V ≫ κS`` and at ``r`` where ``V ≈ κS`` (Ayache 2001).

Discretisation
--------------
Same as :mod:`cbresearch.pricing.tsiveriotis_fernandes.tf_pde`: uniform grid in
``x`` through ``S0`` covering every exercise level, event dates on the time grid,
Crank–Nicolson with Rannacher start-up after maturity and each event, cell-averaged
maturity values. ``p(S)`` enters node by node in the drift and the discounting.
Where ``pη`` makes the cell Péclet number exceed 1 (a hazard rate growing as
``S → 0``), the convection term is upwinded at those nodes only (see
:mod:`cbresearch.pricing.finite_difference.operators`); their number is reported
in the diagnostics.

Boundary conditions: as ``S → 0`` the diffusion and drift vanish,
``V_τ = −(r + p)V + s``; as ``S → ∞`` the value is linear in ``S``, which gives
``V_τ = −(q + p(1 − η))V + s`` (``s`` the default source), both integrated
implicitly over each step. The exercise policy is then applied at every node.

Validation: AFV (2003, Table 2), partial and total default, ``p = 0.02``, ``R = 0``
(``tests/regression/test_afv2003.py``).
"""

import math
from dataclasses import dataclass, field

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_int_at_least, require_positive
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.dividends import ex_dividend_values
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.bond.bond_floor import bond_floor
from cbresearch.pricing.credit.default_model import HazardModel, RecoveryBasis
from cbresearch.pricing.finite_difference.contract import (
    build_contract_grid,
    cell_averaged_maturity_values,
    conversion_cash,
    dividend_amounts,
    exercise_obstacles,
)
from cbresearch.pricing.finite_difference.grid import LogSpaceGrid
from cbresearch.pricing.finite_difference.operators import BlackScholesOperator
from cbresearch.pricing.policy import apply_exercise_policy
from cbresearch.pricing.time_grid import (
    ContractTerms,
    build_contract_terms,
    event_aligned_times,
    event_times,
)

_TIME_TOL = 1e-10


@dataclass(frozen=True, slots=True)
class HazardPDESolution:
    """Values at ``t = 0`` on the whole spatial grid."""

    grid: LogSpaceGrid
    value: FloatArray
    bond_component: FloatArray | None
    """``B`` for the ``bond_component`` recovery basis, ``None`` otherwise."""
    hazard: FloatArray
    """``p(S)`` at the grid nodes (over the first time step with a credit curve)."""
    times: FloatArray
    peclet: float
    """Largest cell Péclet number of the drift ``r + pη − q − σ²/2``."""
    upwind_nodes: int
    """Interior nodes where the Péclet number exceeds 1 (upwind convection there)."""
    value_next: FloatArray
    """Values at the first time node ``times[1]`` (used for Theta)."""
    penalty_iterations: int = 0
    history: FloatArray | None = None
    """With ``keep_history``: ex-coupon values at every time node, as
    :attr:`~cbresearch.pricing.tsiveriotis_fernandes.tf_pde.PDESolution.history`."""

    @property
    def price(self) -> float:
        """Value at ``S0``."""
        return float(self.value[self.grid.spot_index])


@dataclass(frozen=True, slots=True)
class _Setup:
    """Grid-dependent quantities shared by the time steps."""

    bond: ConvertibleBond
    terms: ContractTerms
    spots: FloatArray
    hazard: FloatArray
    model: HazardModel
    rate: float
    dividend_yield: float

    def default_source(self, n: int, recovered: FloatArray | float) -> FloatArray:
        """``p · max(κS(1 − η), R·X)`` at time level ``n`` (conversion if allowed).

        Under contingent conversion the share is converted only where the pre-default
        price meets the trigger.
        """
        eta, kappa = self.model.eta, self.bond.conversion_ratio
        recovery = self.model.recovery * np.broadcast_to(recovered, self.spots.shape)
        if self.terms.can_convert[n]:
            conv = np.where(
                self.spots >= self.terms.conversion_trigger[n],
                kappa * self.spots * (1.0 - eta),
                0.0,
            )
            payoff = np.maximum(conv, recovery)
        else:
            payoff = recovery
        out: FloatArray = self.hazard * payoff
        return out

    def boundaries(self, u: FloatArray, source: FloatArray, h: float) -> tuple[float, float]:
        """Implicit step of the boundary ODEs (see module docstring)."""
        r, q, eta = self.rate, self.dividend_yield, self.model.eta
        p_lo, p_hi = float(self.hazard[0]), float(self.hazard[-1])
        lower = (u[0] + h * source[0]) / (1.0 + h * (r + p_lo))
        upper = (u[-1] + h * source[-1]) / (1.0 + h * (q + p_hi * (1.0 - eta)))
        return float(lower), float(upper)

    def project(self, value: FloatArray, n: int) -> FloatArray:
        """Apply the call, put and conversion rights at time level ``n``."""
        res = apply_exercise_policy(
            value,
            value,
            self.spots,
            conversion_ratio=self.bond.conversion_ratio,
            conversion_cash=conversion_cash(self.bond, self.terms, n),
            can_convert=bool(self.terms.can_convert[n]),
            call_price=float(self.terms.call_price[n]),
            call_trigger=float(self.terms.call_trigger[n]),
            put_price=float(self.terms.put_price[n]),
            conversion_trigger=float(self.terms.conversion_trigger[n]),
            call_conversion_ratio=self.bond.call_conversion_ratio(
                float(self.terms.times[n]), self.spots
            ),
        )
        return res.value


@dataclass(frozen=True, slots=True)
class _Step:
    """Per-step quantities (they change only with the forward rate and hazard)."""

    setup: _Setup
    op_v: BlackScholesOperator
    op_b: BlackScholesOperator
    upwind_nodes: int


def _lcp_sub_steps(
    op: BlackScholesOperator,
    setup: _Setup,
    u_old: FloatArray,
    sub: list[tuple[float, float]],
    sources: list[FloatArray],
    obstacles: tuple[FloatArray, FloatArray] | None,
) -> tuple[FloatArray, int]:
    """θ-steps of ``u_τ = 𝒫u − ρu + s`` over ``sub``, obstacles on the last one.

    ``sources[k]`` is the source at the start of sub-step ``k`` (``len(sub) + 1``
    entries); the θ-weighted average is used over each sub-step.
    """
    free = np.full(u_old.shape, np.inf)
    u, iters = u_old, 0
    for k, (h, th) in enumerate(sub):
        s = th * sources[k + 1] + (1.0 - th) * sources[k]
        lower, upper = setup.boundaries(u, s, h)
        last = k == len(sub) - 1
        floor, cap = obstacles if (last and obstacles is not None) else (-free, free)
        u, it = op.penalized_theta_step(u, h, th, lower, upper, s, floor, cap)
        iters = max(iters, it)
    return u, iters


@dataclass(frozen=True, slots=True)
class HazardPDEPricer:
    """Hedge-model PDE pricer (AFV 2003): Poisson default, Crank–Nicolson, penalty LCP.

    Parameters
    ----------
    n_space, n_time, width, theta, rannacher_steps, cell_averaging
        Discretisation, as for
        :class:`~cbresearch.pricing.tsiveriotis_fernandes.tf_pde.TFPDEPricer`.
    model
        Default assumptions (jump ``η``, recovery ``R`` and its basis, ``p(S)``).
    """

    n_space: int = 1600
    n_time: int = 1000
    width: float = 6.0
    theta: float = 0.5
    rannacher_steps: int = 2
    cell_averaging: bool = True
    model: HazardModel = field(default_factory=HazardModel)

    def __post_init__(self) -> None:
        require_int_at_least("n_space", self.n_space, 5)
        require_int_at_least("n_time", self.n_time, 1)
        require_positive("width", self.width)
        require_int_at_least("rannacher_steps", self.rannacher_steps, 0)
        if not 0.5 <= self.theta <= 1.0:
            raise ValidationError("theta must lie in [0.5, 1]")

    @property
    def name(self) -> str:
        """Model identifier."""
        return "hazard_pde"

    def build_grid(self, bond: ConvertibleBond, market: MarketData) -> LogSpaceGrid:
        """Spatial grid for ``bond`` (same construction as the TF PDE)."""
        return build_contract_grid(bond, market, self.n_space, self.width)

    def solve(
        self,
        bond: ConvertibleBond,
        market: MarketData,
        grid: LogSpaceGrid | None = None,
        *,
        keep_history: bool = False,
    ) -> HazardPDESolution:
        """Solve on ``grid`` (built by :meth:`build_grid` if not given).

        ``keep_history`` stores the value at every time node (see
        :attr:`HazardPDESolution.history`), used by :mod:`cbresearch.hedging`.
        """
        grid = grid or self.build_grid(bond, market)
        if not grid.x[0] < math.log(market.spot) < grid.x[-1]:
            raise ValidationError("spot outside the PDE grid")
        ex_dates = market.dividends_before(bond.maturity).times
        times = event_aligned_times(bond, self.n_time, ex_dates)
        terms = build_contract_terms(bond, times)
        events = np.concatenate((event_times(bond), ex_dates))
        is_event = np.array([np.min(np.abs(events - t)) < _TIME_TOL for t in times])
        dividends = dividend_amounts(times, market, bond.maturity)

        m = self.model
        S = grid.spots
        q = market.equity_yield
        coupled = m.basis is RecoveryBasis.BOND_COMPONENT and m.recovery > 0.0
        rates = market.forward_rates(times)
        hazards = m.base_hazards(market, times)
        local = market.local_vol is not None
        cache: dict[tuple[float, float, float], _Step] = {}
        peclets: list[float] = []
        upwinds: list[int] = []

        def step(n: int) -> _Step:
            """Hazard, operators and setup over step ``n``.

            Forward rate and hazard of the step, local volatility at its middle.
            """
            t_mid = 0.5 * float(times[n] + times[n + 1]) if local else 0.0
            key = (float(rates[n]), float(hazards[n]), t_mid)
            if key not in cache:
                if local:
                    cache.clear()  # a new key every step: keep only the current one
                r_n = key[0]
                p_n = m.hazard_rate(S, bond, market, key[1])
                sigma = market.vol_at(S, t_mid) if local else market.volatility
                nu = r_n + p_n * m.eta - q - 0.5 * sigma**2
                op_v = BlackScholesOperator(sigma, nu, r_n + p_n, grid.dx, upwind=True)
                op_b = BlackScholesOperator(
                    sigma, nu, r_n + p_n * (1.0 - m.recovery), grid.dx, upwind=True
                )
                sig2 = np.broadcast_to(np.asarray(sigma) ** 2, S.shape)
                upwind = int(np.sum(np.abs(nu[1:-1]) * grid.dx / sig2[1:-1] > 1.0))
                cache[key] = _Step(_Setup(bond, terms, S, p_n, m, r_n, q), op_v, op_b, upwind)
                peclets.append(op_v.peclet)
                upwinds.append(upwind)
            return cache[key]

        N = terms.n_steps
        setup = step(N - 1).setup

        averaged = cell_averaged_maturity_values(grid, bond, terms) if self.cell_averaging else None
        redeem = bond.redemption_amount + float(terms.coupon[N])
        V = setup.project(np.full(S.shape, redeem), N) if averaged is None else averaged[0]
        B = np.full(S.shape, redeem)  # bond component at maturity (AFV eq. 4.20)
        recovered_face = bond.face

        since_event = 0
        value_next = V
        max_iters = 0
        rows: list[FloatArray] = [V] if keep_history else []
        for n in range(N - 1, -1, -1):
            if is_event[n + 1]:
                since_event = 0
            dtau = float(times[n + 1] - times[n])
            if since_event < self.rannacher_steps:
                sub = [(0.5 * dtau, 1.0), (0.5 * dtau, 1.0)]
            else:
                sub = [(dtau, self.theta)]
            since_event += 1
            obstacles = exercise_obstacles(bond, terms, n, S)
            st = step(n)
            setup, op_v, op_b = st.setup, st.op_v, st.op_b

            if not coupled:
                src = setup.default_source(n, recovered_face)
                V, iters = _lcp_sub_steps(op_v, setup, V, sub, [src] * (len(sub) + 1), obstacles)
                V = setup.project(V, n)
            else:
                B, V, iters = self._coupled_step(op_b, op_v, setup, B, V, sub, n, obstacles)
            max_iters = max(max_iters, iters)
            if keep_history:
                rows.append(V)
            if dividends[n] > 0.0:
                # ex-dividend jump, then the rights on the cum-dividend share
                V = setup.project(ex_dividend_values(S, V, float(dividends[n])), n)
                if coupled:
                    B = np.minimum(ex_dividend_values(S, B, float(dividends[n])), V)

            # coupon paid after the (ex-coupon) exercise decisions: V(t-) = V(t+) + K
            V = V + terms.coupon[n]
            B = B + terms.coupon[n]
            if n == 1:
                value_next = V

        first = step(0)
        return HazardPDESolution(
            grid,
            V,
            B if coupled else None,
            first.setup.hazard,
            times,
            max(peclets),
            max(upwinds),
            value_next,
            max_iters,
            np.array(rows[::-1]) if keep_history else None,
        )

    @staticmethod
    def _coupled_step(
        op_b: BlackScholesOperator,
        op_v: BlackScholesOperator,
        setup: _Setup,
        B: FloatArray,
        V: FloatArray,
        sub: list[tuple[float, float]],
        n: int,
        obstacles: tuple[FloatArray, FloatArray],
    ) -> tuple[FloatArray, FloatArray, int]:
        """One time step of AFV (2003) algorithm A.2 (recovery of ``R·B``)."""
        bond, terms, S = setup.bond, setup.terms, setup.spots
        kappa, eta, R = bond.conversion_ratio, setup.model.eta, setup.model.recovery
        p = setup.hazard
        C = V - B

        # 1. unconstrained bond component: B_τ = 𝒫B − (r + p(1 − R))B
        b_path = [B]
        for h, th in sub:
            lo = float(B[0]) / (1.0 + h * op_b.boundary_rho(0))
            hi = float(B[-1]) / (1.0 + h * op_b.boundary_rho(-1))
            B = op_b.theta_step(B, h, th, lo, hi)
            b_path.append(B)

        # 2. unconstrained equity component, source p·max(κS(1 − η) − RB, 0)
        def c_source(b: FloatArray) -> FloatArray:
            if not terms.can_convert[n]:
                return np.zeros_like(b)
            gain = np.maximum(kappa * S * (1.0 - eta) - R * b, 0.0)
            out: FloatArray = p * np.where(terms.conversion_trigger[n] <= S, gain, 0.0)
            return out

        C, _ = _lcp_sub_steps(op_v, setup, C, sub, [c_source(b) for b in b_path], None)

        # 3. constraints (algorithm A.2)
        cash_conv = conversion_cash(bond, terms, n)
        conv = kappa * S + cash_conv
        conv_call = bond.call_conversion_ratio(float(terms.times[n]), S) * S + cash_conv
        free = terms.conversion_trigger[n] <= S
        call = float(terms.call_price[n])
        put = float(terms.put_price[n])
        can_convert = bool(terms.can_convert[n])
        callable_nodes = np.isfinite(call) & (terms.call_trigger[n] <= S)
        if np.isfinite(call):
            B = np.where(callable_nodes, np.minimum(B, call), B)
        put_nodes = np.full(S.shape, np.isfinite(put))
        if can_convert:
            put_nodes &= ~free | (put > conv)
            C = np.where(put_nodes | ~free, C, np.maximum(conv - B, C))
        if np.isfinite(put):
            B = np.where(put_nodes, np.maximum(B, put - C), B)
        if np.isfinite(call):
            cap = np.maximum(conv_call, call) if can_convert else np.full(S.shape, call)
            C = np.where(callable_nodes, np.minimum(C, cap - B), C)

        # 4. total value: LCP with the constrained bond component as explicit source
        b_path[-1] = B
        sources = [setup.default_source(n, b) for b in b_path]
        V, iters = _lcp_sub_steps(op_v, setup, V, sub, sources, obstacles)
        V = setup.project(V, n)
        B = np.minimum(B, V)
        return B, V, iters

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Return the hedge-model price (bond component in the diagnostics)."""
        sol = self.solve(bond, market)
        m = self.model
        j = sol.grid.spot_index
        return PricingResult(
            price=sol.price,
            model=self.name,
            bond_floor=bond_floor(bond, market),
            parity=float(bond.parity(market.spot)),
            accrued_interest=bond.accrued_interest(0.0),
            diagnostics={
                "n_space": sol.grid.n_nodes,
                "n_time": len(sol.times) - 1,
                "dx": sol.grid.dx,
                "x_range": (float(sol.grid.x[0]), float(sol.grid.x[-1])),
                "peclet": sol.peclet,
                "upwind_nodes": sol.upwind_nodes,
                "theta": self.theta,
                "rannacher_steps": self.rannacher_steps,
                "cell_averaging": self.cell_averaging,
                "penalty_iterations": sol.penalty_iterations,
                "hazard_rate": float(sol.hazard[j]),
                "eta": m.eta,
                "recovery": m.recovery,
                "recovery_basis": m.basis.value,
                "alpha": m.alpha,
                "bond_component": (
                    float(sol.bond_component[j]) if sol.bond_component is not None else None
                ),
            },
        )

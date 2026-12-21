r"""Tsiveriotis–Fernandes PDE solved by Crank–Nicolson.

Equations
---------
With ``τ = T − t``, ``x = ln S`` and ``L u = ½σ²u_xx + (r − q − ½σ²) u_x``, the TF
system in the continuation region is

.. math::

    C_τ = L C - (r + r_c) C, \qquad V_τ = L V - r (V - C) - (r + r_c) C.

Writing ``E = V − C`` decouples it:

.. math:: C_τ = L C - (r + r_c) C, \qquad E_τ = L E - r E,

so each time step solves two independent tridiagonal systems. The components are
coupled only through the exercise constraints:

* ``projection``: the shared policy (:mod:`cbresearch.pricing.policy`) is applied
  after each step (explicit constraints, operator splitting);
* ``implicit`` (default): after the projection, the total value is re-solved as a
  linear complementarity problem ``V_τ = LV − rV − r_c C`` with the constrained
  cash component as an explicit source, by penalty iteration, and then
  ``C = min(C, V)``. This is the "partially implicit" method of Ayache, Forsyth
  and Vetzal (2003, appendix A.1). Without active constraints it reproduces
  ``C + E`` exactly.

Validation: the benchmark of AFV (2003, Tables 2-4) is reproduced, including
their explicit-constraint column with ``projection`` (``tests/regression``).

Observed convergence (see ``tests/integration/test_tf_pde.py``)
-------------------------------------------------------------
* European conversion (no free boundary): second order in ``(Δx, Δt)`` thanks to
  cell averaging and Rannacher start-up.
* American conversion: first order in ``Δt``; the spatial error is small.
* Callable bonds: the TF cash component jumps at the conversion and call
  boundaries, which move in time (AFV call it a time-dependent knock-out barrier).
  Convergence stays about first order in ``Δt`` with both constraint methods;
  the implicit one has a smaller error constant (about 4 times on the test
  contracts).

Discretisation
--------------
* Uniform grid in ``x`` over ``ln S0 ± width·σ√T`` (extended to cover the
  conversion strike and call/put levels), shifted so that ``S0`` is a node.
* Time grid with every contract event on a node (exact coupon and exercise dates,
  and the ex-dates of the discrete dividends of the market).
* Discrete dividends: after the step to an ex-date ``t_d`` (rights applied at
  ``t_d⁺``), ``V`` and ``C`` take the jump ``V(S, t_d⁻) = V(S − D, t_d⁺)``
  (linear interpolation in ``S``) and the rights are applied again on the
  cum-dividend share (:mod:`cbresearch.market.dividends`).
* Local volatility (``MarketData.local_vol``): ``σ(S, t)`` at the nodes, read at
  the middle of each time step; upwind convection where the Péclet number
  exceeds 1.
* Term structures: each time step uses the forward rate ``r_n`` and forward spread
  ``r_{c,n}`` of its interval (:meth:`MarketData.forward_rates`); the operators are
  rebuilt only when these change.
* Crank–Nicolson (``θ = ½``) with **Rannacher start-up**: the first
  ``rannacher_steps`` steps after maturity and after each event date are replaced
  by two fully implicit half-steps each. Without it, the payoff kink and the
  discontinuous TF cash component trigger undamped Crank–Nicolson oscillations,
  which spoil Delta and Gamma.

Boundary conditions
-------------------
Far from the money the diffusion is negligible, so the boundary values follow the
asymptotic ODEs over a step: ``C`` decays at ``r + r_c`` at both ends, ``E``
decays at ``r`` at the lower end (where it is ≈ 0) and at ``q`` at the upper end
(where it is share-like, ≈ ``κS e^{-q(T−t)}``). The exercise policy is then
applied at the boundary nodes as everywhere else.
"""

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_int_at_least, require_positive
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.dividends import ex_dividend_values
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.bond.bond_floor import bond_floor
from cbresearch.pricing.finite_difference.contract import (
    build_contract_grid,
    cell_averaged_maturity_values,
    conversion_cash,
    dividend_amounts,
    exercise_obstacles,
)
from cbresearch.pricing.finite_difference.grid import LogSpaceGrid
from cbresearch.pricing.finite_difference.operators import BlackScholesOperator
from cbresearch.pricing.policy import CallTreatment, apply_exercise_policy
from cbresearch.pricing.time_grid import (
    build_contract_terms,
    event_aligned_times,
    event_times,
)

_TIME_TOL = 1e-10


@dataclass(frozen=True, slots=True)
class PDESolution:
    """Values at ``t = 0`` on the whole spatial grid."""

    grid: LogSpaceGrid
    value: FloatArray
    cash: FloatArray
    times: FloatArray
    peclet: float
    value_next: FloatArray
    """Values at the first time node ``times[1]`` (used for Theta)."""
    penalty_iterations: int = 0
    """Largest number of penalty iterations over the time steps (0 for projection)."""
    history: FloatArray | None = None
    """With ``keep_history``: values at every time node, shape ``(len(times), n_nodes)``.
    Row ``n`` is the value just **after** ``times[n]``: exercise applied and the coupon
    paid at ``times[n]`` excluded (ex-coupon). The last row is the maturity payoff."""

    @property
    def price(self) -> float:
        """Value at ``S0``."""
        return float(self.value[self.grid.spot_index])

    @property
    def cash_component(self) -> float:
        """Cash component at ``S0``."""
        return float(self.cash[self.grid.spot_index])


class ConstraintMethod(StrEnum):
    """How the exercise constraints are enforced in the TF PDE."""

    PROJECTION = "projection"
    """Explicit: project ``C`` and ``V`` after each step (operator splitting)."""
    IMPLICIT = "implicit"
    """Partially implicit (AFV 2003, appendix A.1): after the projection, the total
    value is re-solved as a linear complementarity problem with the cash
    component as an explicit source, by penalty iteration; then ``C = min(C, V)``."""


@dataclass(frozen=True, slots=True)
class TFPDEPricer:
    """Tsiveriotis–Fernandes PDE pricer (Crank–Nicolson, Rannacher, projection).

    Parameters
    ----------
    n_space
        Approximate number of spatial nodes over the base domain.
    n_time
        Approximate number of time steps (``T / n_time`` is the target step).
    width
        Half-width of the domain in standard deviations ``σ√T``.
    theta
        ``½`` for Crank–Nicolson, ``1`` for fully implicit.
    rannacher_steps
        Number of steps after maturity and each event date done with two
        implicit half-steps each (0 disables Rannacher smoothing).
    cell_averaging
        Average the maturity values of ``C`` and ``E`` over each grid cell
        (Pooley, Vetzal and Forsyth, 2003). The TF cash payoff is a digital, so
        without averaging the error depends on where the conversion strike falls
        between nodes and convergence drops to first order.
    call_treatment
        TF booking of a call paid in cash: ``equity`` (original TF, default) or
        ``cash`` (see :class:`~cbresearch.pricing.policy.CallTreatment`).
    constraints
        ``implicit`` (default): partially implicit constraints with a penalty
        solve (AFV 2003, appendix A.1); ``projection``: explicit projection only.
    """

    n_space: int = 1600
    n_time: int = 1000
    width: float = 6.0
    theta: float = 0.5
    rannacher_steps: int = 2
    cell_averaging: bool = True
    call_treatment: CallTreatment = CallTreatment.EQUITY
    constraints: ConstraintMethod = ConstraintMethod.IMPLICIT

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
        return "tf_pde"

    def build_grid(self, bond: ConvertibleBond, market: MarketData) -> LogSpaceGrid:
        """Spatial grid for ``bond`` (see module docstring)."""
        return build_contract_grid(bond, market, self.n_space, self.width)

    def solve(
        self,
        bond: ConvertibleBond,
        market: MarketData,
        grid: LogSpaceGrid | None = None,
        *,
        keep_history: bool = False,
    ) -> PDESolution:
        """Solve on ``grid`` (built by :meth:`build_grid` if not given).

        ``keep_history`` stores the value at every time node (see
        :attr:`PDESolution.history`), used by :mod:`cbresearch.hedging`.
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

        q = market.equity_yield
        rates = market.forward_rates(times)
        spreads = market.forward_spreads(times)
        local = market.local_vol is not None
        cache: dict[
            tuple[float, float, float], tuple[BlackScholesOperator, BlackScholesOperator]
        ] = {}

        def operators(n: int) -> tuple[BlackScholesOperator, BlackScholesOperator]:
            """Cash and equity operators over step ``n``.

            Forward rate and spread of the step, local volatility at its middle.
            """
            t_mid = 0.5 * float(times[n] + times[n + 1]) if local else 0.0
            key = (float(rates[n]), float(spreads[n]), t_mid)
            if key not in cache:
                if local:
                    cache.clear()  # a new key every step: keep only the current one
                r_n, y_n = key[0], key[0] + key[1]
                sigma = market.vol_at(grid.spots, t_mid) if local else market.volatility
                nu = r_n - q - 0.5 * sigma**2
                # local vol: upwind where a low volatility makes the Péclet number > 1
                op = BlackScholesOperator(sigma, nu, y_n, grid.dx, upwind=local)
                if op.peclet > 1.0 and not local:
                    raise ValidationError(
                        f"cell Péclet number {op.peclet:.3g} > 1: increase n_space"
                    )
                cache[key] = (op, BlackScholesOperator(sigma, nu, r_n, grid.dx, upwind=local))
                peclets.append(op.peclet)
            return cache[key]

        peclets: list[float] = []

        S = grid.spots
        kappa = bond.conversion_ratio

        def policy(hold_v: FloatArray, hold_c: FloatArray, n: int) -> tuple[FloatArray, FloatArray]:
            res = apply_exercise_policy(
                hold_v,
                hold_c,
                S,
                conversion_ratio=kappa,
                conversion_cash=conversion_cash(bond, terms, n),
                can_convert=bool(terms.can_convert[n]),
                call_price=float(terms.call_price[n]),
                call_trigger=float(terms.call_trigger[n]),
                put_price=float(terms.put_price[n]),
                call_treatment=self.call_treatment,
                conversion_trigger=float(terms.conversion_trigger[n]),
                call_conversion_ratio=bond.call_conversion_ratio(float(terms.times[n]), S),
            )
            return res.value, res.cash

        N = terms.n_steps
        averaged = cell_averaged_maturity_values(grid, bond, terms) if self.cell_averaging else None
        if averaged is None:
            redeem = np.full(S.shape, bond.redemption_amount + terms.coupon[N])
            V, C = policy(redeem, redeem.copy(), N)
        else:
            V, C = averaged
        E = V - C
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
            op_c, op_e = operators(n)
            r, c_n = float(rates[n]), float(spreads[n])
            y = r + c_n
            v_old = V
            c_path = [C]  # cash component at the start and after each sub-step
            for h, th in sub:
                C = op_c.theta_step(C, h, th, C[0] * math.exp(-y * h), C[-1] * math.exp(-y * h))
                E = op_e.theta_step(E, h, th, E[0] * math.exp(-r * h), E[-1] * math.exp(-q * h))
                c_path.append(C)
            since_event += 1
            V, C = policy(C + E, C, n)
            if ConstraintMethod(self.constraints) is ConstraintMethod.IMPLICIT:
                # Re-solve V = C + E as one LCP with the (constrained) cash component as
                # explicit source, over the same sub-steps (AFV 2003, eqs. A.9-A.14).
                # Without active constraints this reproduces C + E exactly.
                c_path[-1] = C
                v_lo, v_hi = float(V[0]), float(V[-1])
                v_sub = v_old
                for k, (h, th) in enumerate(sub):
                    source = -c_n * (th * c_path[k + 1] + (1.0 - th) * c_path[k])
                    if k < len(sub) - 1:
                        v_sub = op_e.theta_step_with_source(v_sub, h, th, source)
                    else:
                        floor, cap = exercise_obstacles(bond, terms, n, S)
                        v_sub, iters = op_e.penalized_theta_step(
                            v_sub, h, th, v_lo, v_hi, source, floor, cap
                        )
                        max_iters = max(max_iters, iters)
                V = v_sub
                C = np.minimum(C, V)
            if keep_history:
                rows.append(V)
            if dividends[n] > 0.0:
                # ex-dividend: V(S, t-) = V(S - D, t+), then the rights on the cum share
                V = ex_dividend_values(S, V, float(dividends[n]))
                C = ex_dividend_values(S, C, float(dividends[n]))
                V, C = policy(V, C, n)
            # coupon paid after the (ex-coupon) exercise decisions: V(t-) = V(t+) + K
            V = V + terms.coupon[n]
            C = C + terms.coupon[n]
            E = V - C
            if n == 1:
                value_next = V

        history = np.array(rows[::-1]) if keep_history else None
        peclet = max(peclets)
        return PDESolution(grid, V, C, times, peclet, value_next, max_iters, history)

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Return the TF price with its cash/equity decomposition."""
        sol = self.solve(bond, market)
        v, c = sol.price, sol.cash_component
        return PricingResult(
            price=v,
            model=self.name,
            bond_floor=bond_floor(bond, market),
            parity=float(bond.parity(market.spot)),
            accrued_interest=bond.accrued_interest(0.0),
            cash_component=c,
            equity_component=v - c,
            diagnostics={
                "n_space": sol.grid.n_nodes,
                "n_time": len(sol.times) - 1,
                "dx": sol.grid.dx,
                "x_range": (float(sol.grid.x[0]), float(sol.grid.x[-1])),
                "peclet": sol.peclet,
                "theta": self.theta,
                "rannacher_steps": self.rannacher_steps,
                "cell_averaging": self.cell_averaging,
                "call_treatment": CallTreatment(self.call_treatment).value,
                "constraints": ConstraintMethod(self.constraints).value,
                "penalty_iterations": sol.penalty_iterations,
            },
        )

r"""θ-scheme for the Black–Scholes operator in ``x = ln S`` with constant coefficients.

For ``u(x, τ)`` with ``τ`` the time to maturity,

.. math:: u_τ = \tfrac12 σ^2 u_{xx} + ν u_x - ρ u, \qquad ν = r - q - \tfrac12σ^2,

central differences give the tridiagonal operator
``(L u)_j = a u_{j-1} + b u_j + c u_{j+1}`` with

.. math::

    a = \frac{σ^2}{2Δx^2} - \frac{ν}{2Δx}, \quad
    b = -\frac{σ^2}{Δx^2} - ρ, \quad
    c = \frac{σ^2}{2Δx^2} + \frac{ν}{2Δx}.

One θ-step solves ``(I − θΔτL) u^{new} = (I + (1−θ)ΔτL) u^{old}`` on interior nodes,
with Dirichlet values at both ends. ``θ = ½`` is Crank–Nicolson, ``θ = 1`` fully
implicit. ``a, c ≥ 0`` (an M-matrix, hence no spurious oscillations from the
convection term) iff the cell Péclet number ``|ν|Δx/σ² ≤ 1``.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from cbresearch.core.exceptions import ConvergenceError
from cbresearch.core.types import BoolArray, FloatArray


@dataclass(frozen=True, slots=True)
class BlackScholesOperator:
    """Coefficients of ``L`` for one discount rate ``ρ``."""

    sigma: float
    nu: float
    rho: float
    dx: float

    @property
    def coefficients(self) -> tuple[float, float, float]:
        """``(a, b, c)``."""
        d = self.sigma**2 / (2.0 * self.dx**2)
        conv = self.nu / (2.0 * self.dx)
        return d - conv, -2.0 * d - self.rho, d + conv

    @property
    def peclet(self) -> float:
        """Cell Péclet number ``|ν|Δx/σ²``."""
        return abs(self.nu) * self.dx / self.sigma**2

    def apply(self, u: FloatArray) -> FloatArray:
        """``(L u)`` on interior nodes (length ``len(u) − 2``)."""
        a, b, c = self.coefficients
        return a * u[:-2] + b * u[1:-1] + c * u[2:]

    def theta_step(
        self,
        u_old: FloatArray,
        dtau: float,
        theta: float,
        lower: float,
        upper: float,
    ) -> FloatArray:
        """Advance ``u`` by ``dtau`` with Dirichlet values ``lower`` and ``upper``."""
        a, b, c = self.coefficients
        m = len(u_old) - 2
        rhs = u_old[1:-1] + (1.0 - theta) * dtau * self.apply(u_old)
        lo_i, up_i = -theta * dtau * a, -theta * dtau * c
        rhs[0] -= lo_i * lower
        rhs[-1] -= up_i * upper
        bands = np.empty((3, m))
        bands[0, 1:] = up_i
        bands[0, 0] = 0.0
        bands[1, :] = 1.0 - theta * dtau * b
        bands[2, :-1] = lo_i
        bands[2, -1] = 0.0
        interior = solve_banded((1, 1), bands, rhs, check_finite=False)
        out = np.empty_like(u_old)
        out[0], out[-1] = lower, upper
        out[1:-1] = interior
        return out

    def theta_step_with_source(
        self, u_old: FloatArray, dtau: float, theta: float, source: FloatArray
    ) -> FloatArray:
        """θ-step of ``u_τ = L u + s`` with boundary values following the source only.

        Used for intermediate (Rannacher) sub-steps of the TF total value; the
        boundary nodes are advanced with their own ODE ``u_τ = −ρu + s``
        (implicit), consistent with the asymptotic boundary conditions.
        """
        lower = (u_old[0] + dtau * source[0]) / (1.0 + dtau * self.rho)
        upper = (u_old[-1] + dtau * source[-1]) / (1.0 + dtau * self.rho)
        inf = np.full(u_old.shape, np.inf)
        out, _ = self.penalized_theta_step(u_old, dtau, theta, lower, upper, source, -inf, inf)
        return out

    def penalized_theta_step(
        self,
        u_old: FloatArray,
        dtau: float,
        theta: float,
        lower: float,
        upper: float,
        source: FloatArray,
        floor: FloatArray,
        cap: FloatArray,
        *,
        tol: float = 1e-9,
        max_iter: int = 100,
    ) -> tuple[FloatArray, int]:
        r"""θ-step with obstacles ``floor <= u <= cap``, solved by the penalty method.

        Solves the discrete linear complementarity problem

        .. math::

            (I - θΔτL)u = (I + (1-θ)ΔτL)u^{old} + Δτ\,s
            \quad\text{subject to}\quad \text{floor} \le u \le \text{cap}

        by penalty iteration (Forsyth and Vetzal, 2002): nodes violating an obstacle
        get the equation ``u = obstacle`` with weight ``1/tol``, and the active sets
        are updated until they no longer change or the largest relative change of
        ``u`` is below ``tol`` (Forsyth and Vetzal's stopping rule). Nodes where both obstacles
        coincide are pinned to that value. Returns the solution and the number of
        iterations. ``floor``/``cap`` may contain ``∓inf`` (no obstacle).
        """
        a, b, c = self.coefficients
        m = len(u_old) - 2
        rhs0 = u_old[1:-1] + (1.0 - theta) * dtau * self.apply(u_old) + dtau * source[1:-1]
        lo_i, up_i = -theta * dtau * a, -theta * dtau * c
        rhs0[0] -= lo_i * lower
        rhs0[-1] -= up_i * upper
        diag0 = np.full(m, 1.0 - theta * dtau * b)
        lo_obs, hi_obs = floor[1:-1], np.maximum(cap[1:-1], floor[1:-1])
        big = 1.0 / tol

        def solve(diag: FloatArray, rhs: FloatArray) -> FloatArray:
            bands = np.zeros((3, m))
            bands[0, 1:] = up_i
            bands[1, :] = diag
            bands[2, :-1] = lo_i
            out: FloatArray = solve_banded((1, 1), bands, rhs, check_finite=False)
            return out

        # where both obstacles coincide (e.g. forced conversion) the value is fixed
        pinned = hi_obs <= lo_obs
        u = solve(diag0, rhs0)
        active_lo = np.zeros(m, dtype=bool)
        active_hi = np.zeros(m, dtype=bool)
        previous: tuple[BoolArray, BoolArray] | None = None
        for it in range(1, max_iter + 1):
            # an active node whose penalised value rounds exactly onto the obstacle
            # stays active (otherwise it flips forever between the two states)
            new_lo = (u < lo_obs) | (active_lo & (u <= lo_obs)) | pinned
            new_hi = ((u > hi_obs) | (active_hi & (u >= hi_obs))) & ~pinned
            if it > 1 and np.array_equal(new_lo, active_lo) and np.array_equal(new_hi, active_hi):
                break
            # a node sitting exactly on the free boundary can make the active set
            # alternate between two states that differ by O(1/penalty): stop there
            if (
                previous is not None
                and np.array_equal(new_lo, previous[0])
                and np.array_equal(new_hi, previous[1])
            ):
                break
            previous = (active_lo, active_hi)
            active_lo, active_hi = new_lo, new_hi
            pen = np.where(active_lo | active_hi, big, 0.0)
            target = np.where(active_lo, lo_obs, np.where(active_hi, hi_obs, 0.0))
            u_new = solve(diag0 + pen, rhs0 + pen * target)
            change = np.max(np.abs(u_new - u) / np.maximum(1.0, np.abs(u_new)))
            u = u_new
            if it > 1 and change < tol:
                break
        else:
            raise ConvergenceError(f"penalty iteration did not converge in {max_iter} steps")
        full = np.empty_like(u_old)
        full[0], full[-1] = lower, upper
        # the penalised solution meets the obstacles up to O(1/penalty): make it exact
        full[1:-1] = np.minimum(np.maximum(u, lo_obs), hi_obs)
        return full, it

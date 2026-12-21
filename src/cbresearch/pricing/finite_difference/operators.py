r"""θ-scheme for the Black–Scholes operator in ``x = ln S``.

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

The volatility ``σ``, the drift ``ν`` and the discount rate ``ρ`` may be scalars or
arrays with one value per grid node: a local volatility ``σ(S, t)``
(:mod:`cbresearch.market.local_vol`), or a hazard rate ``p(S)`` in the drift and the
discounting (:mod:`cbresearch.pricing.credit`). Scalars broadcast, so the constant-coefficient
case is computed exactly as before.

Upwinding
---------
A hazard rate that grows as ``S → 0`` makes ``ν`` large on the lower part of the
grid. With ``upwind=True`` the convection term is discretised by a one-sided
(upwind) difference at the nodes where the Péclet number exceeds 1, and centrally
elsewhere ("central as much as possible", Forsyth and Vetzal). For ``ν > 0``:
``a = σ²/(2Δx²)``, ``c = σ²/(2Δx²) + ν/Δx``, ``b = −σ²/Δx² − ν/Δx − ρ`` (mirror for
``ν < 0``). The scheme stays monotone, first order at those nodes only.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from cbresearch.core.exceptions import ConvergenceError
from cbresearch.core.types import FloatArray

Coefficient = float | FloatArray
"""A scalar, or one value per grid node."""


def _interior(value: Coefficient) -> Coefficient:
    """Values on the interior nodes (scalars are returned unchanged)."""
    if np.ndim(value) == 0:
        return float(value)
    return np.asarray(value, dtype=np.float64)[1:-1]


def _end(value: Coefficient, index: int) -> float:
    """Value at a boundary node (``index`` 0 or −1)."""
    if np.ndim(value) == 0:
        return float(value)
    return float(np.asarray(value)[index])


@dataclass(frozen=True, slots=True)
class BlackScholesOperator:
    """Coefficients of ``L`` for a drift ``ν`` and a discount rate ``ρ``.

    ``nu`` and ``rho`` are scalars or arrays over the **whole** grid (boundary nodes
    included); only interior values enter the tridiagonal operator.
    """

    sigma: Coefficient
    nu: Coefficient
    rho: Coefficient
    dx: float
    upwind: bool = False
    """Use upwind convection at the nodes whose Péclet number exceeds 1."""

    @property
    def coefficients(self) -> tuple[Coefficient, Coefficient, Coefficient]:
        """``(a, b, c)`` on the interior nodes (scalars for constant coefficients)."""
        sig = _interior(self.sigma)
        d = sig**2 / (2.0 * self.dx**2)
        nu = _interior(self.nu)
        rho = _interior(self.rho)
        conv = nu / (2.0 * self.dx)
        a, b, c = d - conv, -2.0 * d - rho, d + conv
        if not self.upwind or self.peclet <= 1.0:
            return a, b, c
        nu_arr = np.broadcast_to(nu, np.shape(a) if np.ndim(a) else (1,))
        up = np.abs(nu_arr) * self.dx / np.asarray(sig) ** 2 > 1.0
        fwd, bwd = up & (nu_arr > 0.0), up & (nu_arr < 0.0)
        flux = np.abs(nu_arr) / self.dx
        a_u = np.where(bwd, d + flux, np.where(fwd, d, a))
        c_u = np.where(fwd, d + flux, np.where(bwd, d, c))
        b_u = np.where(up, -2.0 * d - flux - rho, b)
        return a_u, b_u, c_u

    @property
    def peclet(self) -> float:
        """Largest cell Péclet number ``|ν|Δx/σ²`` (before any upwinding)."""
        return float(np.max(np.abs(self.nu) / np.asarray(self.sigma) ** 2)) * self.dx

    def boundary_rho(self, index: int) -> float:
        """Discount rate at the boundary node ``index`` (0 or −1)."""
        return _end(self.rho, index)

    def apply(self, u: FloatArray) -> FloatArray:
        """``(L u)`` on interior nodes (length ``len(u) − 2``)."""
        a, b, c = self.coefficients
        out: FloatArray = a * u[:-2] + b * u[1:-1] + c * u[2:]
        return out

    def _bands(
        self, dtau: float, theta: float, m: int
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Sub-diagonal, diagonal and super-diagonal of ``I − θΔτL`` (length ``m``)."""
        a, b, c = self.coefficients
        lo = np.broadcast_to(-theta * dtau * a, (m,))
        diag = np.broadcast_to(1.0 - theta * dtau * b, (m,))
        up = np.broadcast_to(-theta * dtau * c, (m,))
        return lo, diag, up

    def theta_step(
        self,
        u_old: FloatArray,
        dtau: float,
        theta: float,
        lower: float,
        upper: float,
    ) -> FloatArray:
        """Advance ``u`` by ``dtau`` with Dirichlet values ``lower`` and ``upper``."""
        m = len(u_old) - 2
        rhs = u_old[1:-1] + (1.0 - theta) * dtau * self.apply(u_old)
        lo_i, diag, up_i = self._bands(dtau, theta, m)
        rhs[0] -= lo_i[0] * lower
        rhs[-1] -= up_i[-1] * upper
        bands = np.empty((3, m))
        # solve_banded layout: bands[0, j] = A[j-1, j], bands[2, j] = A[j+1, j]
        bands[0, 1:] = up_i[:-1]
        bands[0, 0] = 0.0
        bands[1, :] = diag
        bands[2, :-1] = lo_i[1:]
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
        lower = (u_old[0] + dtau * source[0]) / (1.0 + dtau * self.boundary_rho(0))
        upper = (u_old[-1] + dtau * source[-1]) / (1.0 + dtau * self.boundary_rho(-1))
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
        m = len(u_old) - 2
        rhs0 = u_old[1:-1] + (1.0 - theta) * dtau * self.apply(u_old) + dtau * source[1:-1]
        lo_i, diag_b, up_i = self._bands(dtau, theta, m)
        rhs0[0] -= lo_i[0] * lower
        rhs0[-1] -= up_i[-1] * upper
        diag0 = np.array(diag_b)
        lo_obs, hi_obs = floor[1:-1], np.maximum(cap[1:-1], floor[1:-1])
        big = 1.0 / tol

        def solve(diag: FloatArray, rhs: FloatArray) -> FloatArray:
            bands = np.zeros((3, m))
            bands[0, 1:] = up_i[:-1]
            bands[1, :] = diag
            bands[2, :-1] = lo_i[1:]
            out: FloatArray = solve_banded((1, 1), bands, rhs, check_finite=False)
            return out

        # where both obstacles coincide (e.g. forced conversion) the value is fixed
        pinned = hi_obs <= lo_obs
        u = solve(diag0, rhs0)
        active_lo = np.zeros(m, dtype=bool)
        active_hi = np.zeros(m, dtype=bool)
        # u is a function of the active sets only, so a repeated pair of sets means
        # the iteration cycles forever (period 2 or longer): stop there
        seen: set[bytes] = set()
        for it in range(1, max_iter + 1):
            # an active node whose penalised value rounds exactly onto the obstacle
            # stays active (otherwise it flips forever between the two states)
            new_lo = (u < lo_obs) | (active_lo & (u <= lo_obs)) | pinned
            new_hi = ((u > hi_obs) | (active_hi & (u >= hi_obs))) & ~pinned
            if it > 1 and np.array_equal(new_lo, active_lo) and np.array_equal(new_hi, active_hi):
                break
            # nodes sitting on the free boundary can make the active sets cycle
            # between states whose solutions differ by O(1/penalty): stop there
            state = new_lo.tobytes() + new_hi.tobytes()
            if state in seen:
                break
            seen.add(active_lo.tobytes() + active_hi.tobytes())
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

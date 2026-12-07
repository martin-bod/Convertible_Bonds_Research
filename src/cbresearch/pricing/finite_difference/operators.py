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

from cbresearch.core.types import FloatArray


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

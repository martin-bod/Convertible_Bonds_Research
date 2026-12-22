r"""Heston stochastic volatility parameters.

The share and its instantaneous variance ``v`` follow

.. math::

    \frac{dS}{S} = μ\,dt + \sqrt{v}\,dW_1, \qquad
    dv = κ(θ - v)\,dt + ξ\sqrt{v}\,dW_2, \qquad d\langle W_1, W_2\rangle = ρ\,dt,

with ``v0`` the variance today, ``θ`` its long-run level, ``κ`` the speed of mean
reversion, ``ξ`` the volatility of the variance and ``ρ`` the correlation (negative
for equities: the skew). The Feller condition ``2κθ ≥ ξ²`` keeps ``v`` away from
zero; calibrated equity parameters often break it, which the simulation handles
by full truncation (:mod:`cbresearch.pricing.monte_carlo`).

Prices and calibration: :mod:`cbresearch.calibration.heston`.
"""

import math
from dataclasses import dataclass

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.validation import require_positive


@dataclass(frozen=True, slots=True)
class HestonParameters:
    """``(v0, κ, θ, ξ, ρ)`` of the Heston model (module docstring)."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def __post_init__(self) -> None:
        require_positive("v0", self.v0)
        require_positive("kappa", self.kappa)
        require_positive("theta", self.theta)
        require_positive("xi", self.xi)
        if not -1.0 < self.rho < 1.0:
            raise ValidationError("rho must lie in (-1, 1)")

    @property
    def feller(self) -> bool:
        """Whether ``2κθ ≥ ξ²`` (the variance never reaches zero)."""
        return 2.0 * self.kappa * self.theta >= self.xi**2

    def average_variance(self, t: float) -> float:
        """Return the expected average variance over ``[0, t]``.

        ``θ + (v0 − θ)(1 − e^{−κt})/(κt)``.
        """
        require_positive("t", t)
        x = self.kappa * t
        return self.theta + (self.v0 - self.theta) * (-math.expm1(-x)) / x

    def shifted(self, shift: float) -> "HestonParameters":
        """Volatility levels ``√v0`` and ``√θ`` moved by ``shift`` (Vega bumps).

        Both are floored at 1%; ``κ``, ``ξ`` and ``ρ`` are kept.
        """
        if shift == 0.0:
            return self
        v0 = max(math.sqrt(self.v0) + shift, 0.01) ** 2
        theta = max(math.sqrt(self.theta) + shift, 0.01) ** 2
        return HestonParameters(v0, self.kappa, theta, self.xi, self.rho)

    def bumped(
        self,
        *,
        sqrt_v0: float = 0.0,
        sqrt_theta: float = 0.0,
        xi: float = 0.0,
        rho: float = 0.0,
    ) -> "HestonParameters":
        """Additive bumps of ``√v0``, ``√θ``, ``ξ`` and ``ρ`` (Heston Greeks).

        Unlike :meth:`shifted` nothing is floored: a bump that leaves the valid
        range raises :class:`~cbresearch.core.exceptions.ValidationError`.
        """
        vol0 = require_positive("sqrt(v0)", math.sqrt(self.v0) + sqrt_v0)
        vol_lt = require_positive("sqrt(theta)", math.sqrt(self.theta) + sqrt_theta)
        return HestonParameters(
            vol0**2 if sqrt_v0 else self.v0,
            self.kappa,
            vol_lt**2 if sqrt_theta else self.theta,
            self.xi + xi,
            self.rho + rho,
        )


__all__ = ["HestonParameters"]

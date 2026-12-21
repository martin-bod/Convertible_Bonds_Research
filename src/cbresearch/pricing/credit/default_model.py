r"""Poisson default model of Ayache, Forsyth and Vetzal (2003), the "hedge model".

Default arrives with intensity (hazard rate) ``p(S, t)``. On default:

* the share price jumps, ``S → S(1 − η)`` with ``0 ≤ η ≤ 1``: ``η = 0`` is *partial
  default* (no jump), ``η = 1`` *total default* (the share becomes worthless);
* the holder takes the better of the recovery ``R·X`` and conversion into
  ``κS(1 − η)``.

What ``X`` is depends on the recovery basis (:class:`RecoveryBasis`). The hazard
rate is either constant or depends on the share price as in AFV (2003, eq. 6.5),

.. math:: p(S) = p_0 \left(\frac{S}{S_{ref}}\right)^{α},

with ``α < 0`` (typically −1.2 to −2.0, Muromachi 1999) so that default becomes more
likely as the share falls.

Link with the credit spread
---------------------------
For a straight bond recovering ``R`` times its pre-default value, the spread over
the risk-free rate is ``s = p(1 − R)`` (AFV eq. 3.6). By default ``p0`` is implied
from the market credit spread this way, ``p0 = r_c / (1 − R)``, so the credit Rho
of :mod:`cbresearch.risk` moves the hazard rate. Set ``hazard`` to fix ``p0``
instead.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_finite, require_positive
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData


class RecoveryBasis(StrEnum):
    """What the recovery factor ``R`` applies to on default."""

    FACE = "face"
    """``X = F``, the face value. ``X`` does not depend on the solution, so a single
    linear complementarity problem gives the value (AFV 2003, section 4.1)."""
    BOND_COMPONENT = "bond_component"
    """``X = B``, the pre-default bond component of the convertible, which satisfies
    its own equation subject to the call and put constraints (AFV 2003, eqs.
    4.13-4.14): the bond and equity components are solved together."""


@dataclass(frozen=True, slots=True)
class HazardModel:
    """Default assumptions of the hedge model.

    Parameters
    ----------
    eta
        Relative jump of the share price on default, in ``[0, 1]``
        (0: partial default, 1: total default).
    recovery
        Recovery factor ``R`` in ``[0, 1]``.
    recovery_basis
        Amount ``X`` the recovery applies to (see :class:`RecoveryBasis`).
    alpha
        Exponent of ``p(S) = p0 (S/S_ref)^α``; 0 gives a constant hazard rate.
    hazard
        ``p0``. ``None`` (default) implies it from the market credit spread,
        ``p0 = r_c / (1 − R)``.
    reference_spot
        ``S_ref``. ``None`` (default) uses the conversion price ``F/κ`` of the bond,
        a contract constant (the hazard curve then does not move when the spot is
        bumped).
    """

    eta: float = 0.0
    recovery: float = 0.0
    recovery_basis: RecoveryBasis = RecoveryBasis.FACE
    alpha: float = 0.0
    hazard: float | None = None
    reference_spot: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.eta <= 1.0:
            raise ValidationError("eta must lie in [0, 1]")
        if not 0.0 <= self.recovery <= 1.0:
            raise ValidationError("recovery must lie in [0, 1]")
        require_finite("alpha", self.alpha)
        if self.hazard is not None and (not np.isfinite(self.hazard) or self.hazard < 0.0):
            raise ValidationError("hazard must be finite and >= 0")
        if self.reference_spot is not None:
            require_positive("reference_spot", self.reference_spot)

    @property
    def basis(self) -> RecoveryBasis:
        """Recovery basis as an enum (accepts plain strings at construction)."""
        return RecoveryBasis(self.recovery_basis)

    def base_hazard(self, market: MarketData) -> float:
        """``p0``: the given hazard, or ``r_c / (1 − R)`` from the market."""
        if self.hazard is not None:
            return self.hazard
        if market.credit_spread < 0.0:
            raise ValidationError("a negative credit spread implies a negative hazard rate")
        if market.credit_spread == 0.0:
            return 0.0
        if self.recovery >= 1.0:
            raise ValidationError("cannot imply a hazard rate from a spread with R = 1")
        return market.credit_spread / (1.0 - self.recovery)

    def base_hazards(self, market: MarketData, times: FloatArray) -> FloatArray:
        """``p0`` over each interval of ``times``.

        The given hazard, or the forward credit spread over ``1 − R`` (constant
        without a credit curve).
        """
        if self.hazard is not None or market.credit_curve is None:
            return np.full(len(times) - 1, self.base_hazard(market))
        spreads = market.forward_spreads(times)
        if np.any(spreads < 0.0):
            raise ValidationError("a negative forward credit spread implies a negative hazard")
        if self.recovery >= 1.0:
            if np.any(spreads > 0.0):
                raise ValidationError("cannot imply a hazard rate from a spread with R = 1")
            return np.zeros(len(times) - 1)
        out: FloatArray = spreads / (1.0 - self.recovery)
        return out

    def hazard_rate(
        self,
        spots: FloatArray,
        bond: ConvertibleBond,
        market: MarketData,
        base: float | None = None,
    ) -> FloatArray:
        """``p(S)`` at the given share prices (``base`` overrides ``p0``)."""
        p0 = self.base_hazard(market) if base is None else base
        if self.alpha == 0.0:
            return np.full(np.shape(spots), p0)
        s_ref = self.reference_spot if self.reference_spot is not None else bond.conversion_price
        out: FloatArray = p0 * (np.asarray(spots) / s_ref) ** self.alpha
        return out


__all__ = ["HazardModel", "RecoveryBasis"]

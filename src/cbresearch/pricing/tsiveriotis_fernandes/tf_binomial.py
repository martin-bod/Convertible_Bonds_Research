r"""Tsiveriotis–Fernandes (1998) binomial model.

The convertible value ``V`` is split into a **cash component** ``C`` (cash flows
the holder will receive in cash: coupons, redemption, put or call cash) and an
**equity component** ``E = V − C`` (shares received on conversion). On the CRR
lattice:

.. math::

    C_h = e^{-(r+r_c)Δt}\,\mathbb{E}[C'], \qquad
    E_h = e^{-rΔt}\,\mathbb{E}[V' - C'], \qquad V_h = C_h + E_h

followed by the shared exercise policy (:mod:`cbresearch.pricing.policy`), after
which any coupon due at the node is added to both ``V`` and ``C`` (decisions are
taken ex-coupon):

======================  ==========  ====================================
Event                   ``V``       ``C``
======================  ==========  ====================================
hold                    ``V_h``     ``C_h``
conversion              ``κS``      ``0``
call (cash)             ``K_c``     ``0`` (original TF) or ``K_c``
call, forced conversion ``κS``      ``0``
put                     ``K_p``     ``K_p``
======================  ==========  ====================================

The original TF convention books a call as equity (``C = 0``), as restated by
Ayache, Forsyth and Vetzal (2003, eqs. 5.6–5.7); ``call_treatment="cash"``
books it as cash instead (see :class:`~cbresearch.pricing.policy.CallTreatment`).

Assumptions: constant credit spread, zero recovery on the cash component, no jump
in the share price at default (criticised by Ayache, Forsyth and Vetzal, 2003).

``C`` is **not** the bond floor: the bond floor is the PV of *all* contractual
cash flows and does not depend on ``S``; ``C`` only counts the cash actually
received under the optimal policy (``C → bond floor`` as ``S → 0`` without
calls, ``C → 0`` as ``S → ∞``).
"""

import math
from dataclasses import dataclass

from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.policy import CallTreatment
from cbresearch.pricing.trees.engine import LatticeKind, lattice_result, solve_lattice
from cbresearch.pricing.trees.lattice import Discounting


@dataclass(frozen=True, slots=True)
class TFBinomialPricer:
    """TF two-component model on a CRR lattice.

    ``smoothing`` (default ``True``) replaces the last step by the exact lognormal
    expectations of the maturity cash and equity values (Broadie–Detemple). Without
    it, the digital-like cash payoff makes convergence erratic.
    """

    n_steps: int = 500
    smoothing: bool = True
    call_treatment: CallTreatment = CallTreatment.EQUITY

    @property
    def name(self) -> str:
        """Model identifier."""
        return "tf_binomial"

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Return the TF price with its cash/equity decomposition."""
        sol = solve_lattice(
            bond,
            market,
            kind=LatticeKind.BINOMIAL,
            n_steps=self.n_steps,
            discounting=Discounting.TF,
            smoothing=self.smoothing,
            call_treatment=self.call_treatment,
        )
        return lattice_result(
            sol,
            bond,
            market,
            self.name,
            self.n_steps,
            {
                "smoothing": self.smoothing,
                "call_treatment": CallTreatment(self.call_treatment).value,
            },
        )


@dataclass(frozen=True, slots=True)
class TFTrinomialPricer:
    """TF two-component model on a trinomial lattice (cross-check of the binomial one)."""

    n_steps: int = 500
    stretch: float = math.sqrt(3.0)
    smoothing: bool = True
    call_treatment: CallTreatment = CallTreatment.EQUITY

    @property
    def name(self) -> str:
        """Model identifier."""
        return "tf_trinomial"

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Return the TF price with its cash/equity decomposition."""
        sol = solve_lattice(
            bond,
            market,
            kind=LatticeKind.TRINOMIAL,
            n_steps=self.n_steps,
            discounting=Discounting.TF,
            stretch=self.stretch,
            smoothing=self.smoothing,
            call_treatment=self.call_treatment,
        )
        return lattice_result(
            sol,
            bond,
            market,
            self.name,
            self.n_steps,
            {
                "smoothing": self.smoothing,
                "call_treatment": CallTreatment(self.call_treatment).value,
            },
        )

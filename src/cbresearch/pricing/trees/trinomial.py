r"""Trinomial tree for convertible bonds.

Lattice in ``x = ln S`` with ``Δx = λσ√Δt`` and moment-matching probabilities
(see :class:`~cbresearch.pricing.trees.lattice.TrinomialGeometry`). It is
equivalent to an explicit finite-difference scheme, and its smoother convergence
than CRR comes from the extra middle branch. The first level already contains
``S_0``, which gives Gamma and Theta at a single time level.

The single-factor discounting choices are the same as for the CRR tree.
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
class TrinomialPricer:
    """Trinomial pricer.

    Parameters
    ----------
    n_steps
        Number of time steps ``N``.
    discounting
        ``risk_free``, ``risky``, ``blended`` or ``tf``.
    stretch
        ``λ`` in ``Δx = λσ√Δt`` (``√3`` by default; must be ``>= 1``).
    smoothing
        Exact lognormal expectations on the last step (Broadie–Detemple).
    """

    n_steps: int = 500
    discounting: Discounting = Discounting.RISK_FREE
    stretch: float = math.sqrt(3.0)
    smoothing: bool = True
    call_treatment: CallTreatment = CallTreatment.EQUITY

    @property
    def name(self) -> str:
        """Model identifier."""
        return f"trinomial_{Discounting(self.discounting).value}"

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Price ``bond`` on a trinomial tree."""
        sol = solve_lattice(
            bond,
            market,
            kind=LatticeKind.TRINOMIAL,
            n_steps=self.n_steps,
            discounting=self.discounting,
            stretch=self.stretch,
            smoothing=self.smoothing,
            call_treatment=self.call_treatment,
        )
        return lattice_result(
            sol, bond, market, self.name, self.n_steps, {"smoothing": self.smoothing}
        )

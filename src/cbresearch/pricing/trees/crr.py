r"""Cox–Ross–Rubinstein binomial tree for convertible bonds.

Single-factor model: the share follows a risk-neutral GBM and the whole bond value
is discounted with one rate per node, chosen by ``discounting``
(:class:`~cbresearch.pricing.trees.lattice.Discounting`): risk-free, risky, or
the Goldman Sachs (1994) blend weighted by the conversion probability. For the
consistent two-component treatment use
:class:`~cbresearch.pricing.tsiveriotis_fernandes.TFBinomialPricer`.

Numerical properties
--------------------
* Convergence is ``O(1/N)`` with an odd/even oscillation caused by the position of
  the conversion boundary relative to the nodes; averaging ``N`` and ``N + 1``
  (:attr:`CRRPricer.average_odd_even`) removes most of it.
* Event dates are snapped to the nearest node (``O(Δt)`` error), unless they fall
  on the uniform grid.
* Requires ``Δt < σ²/(r − q)²`` so that ``0 < p < 1``; otherwise
  :class:`~cbresearch.core.exceptions.ArbitrageError` is raised.
"""

from dataclasses import dataclass

from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.policy import CallTreatment
from cbresearch.pricing.trees.engine import LatticeKind, lattice_result, solve_lattice
from cbresearch.pricing.trees.lattice import Discounting


@dataclass(frozen=True, slots=True)
class CRRPricer:
    """CRR binomial pricer.

    Parameters
    ----------
    n_steps
        Number of time steps ``N``.
    discounting
        ``risk_free``, ``risky`` or ``blended`` (``tf`` is accepted and is
        equivalent to the TF binomial model).
    average_odd_even
        If ``True``, return the average of the ``N``- and ``(N + 1)``-step prices.
    smoothing
        If ``True`` (default), replace the last step by exact lognormal
        expectations (Broadie–Detemple), which removes the payoff-kink and
        digital-type oscillations.
    """

    n_steps: int = 500
    discounting: Discounting = Discounting.RISK_FREE
    average_odd_even: bool = False
    smoothing: bool = True
    call_treatment: CallTreatment = CallTreatment.EQUITY

    @property
    def name(self) -> str:
        """Model identifier."""
        return f"crr_{Discounting(self.discounting).value}"

    @property
    def _extra(self) -> dict[str, object]:
        return {"smoothing": self.smoothing, "average_odd_even": self.average_odd_even}

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Price ``bond`` on a CRR tree."""
        sol = solve_lattice(
            bond,
            market,
            kind=LatticeKind.BINOMIAL,
            n_steps=self.n_steps,
            discounting=self.discounting,
            smoothing=self.smoothing,
            call_treatment=self.call_treatment,
        )
        if not self.average_odd_even:
            return lattice_result(sol, bond, market, self.name, self.n_steps, self._extra)
        sol2 = solve_lattice(
            bond,
            market,
            kind=LatticeKind.BINOMIAL,
            n_steps=self.n_steps + 1,
            discounting=self.discounting,
            smoothing=self.smoothing,
            call_treatment=self.call_treatment,
        )
        avg = type(sol)(
            value=0.5 * (sol.value + sol2.value),
            cash=None if sol.cash is None or sol2.cash is None else 0.5 * (sol.cash + sol2.cash),
            levels=sol.levels,
            conversion_probability=sol.conversion_probability,
        )
        return lattice_result(avg, bond, market, self.name, self.n_steps, self._extra)

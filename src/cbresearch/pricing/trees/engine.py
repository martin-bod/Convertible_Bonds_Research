"""Glue between lattice geometries, contract terms and :class:`PricingResult`."""

import math
from enum import StrEnum

import numpy as np

from cbresearch.core.validation import require_int_at_least
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.bond.bond_floor import bond_floor
from cbresearch.pricing.policy import CallTreatment
from cbresearch.pricing.time_grid import ContractTerms, build_contract_terms, uniform_times
from cbresearch.pricing.trees.lattice import (
    BinomialGeometry,
    Discounting,
    LatticeGeometry,
    LatticeSolution,
    TrinomialGeometry,
    roll_back,
)


class LatticeKind(StrEnum):
    """Lattice family."""

    BINOMIAL = "binomial"
    TRINOMIAL = "trinomial"


def solve_lattice(
    bond: ConvertibleBond,
    market: MarketData,
    *,
    kind: LatticeKind,
    n_steps: int,
    discounting: Discounting,
    stretch: float = math.sqrt(3.0),
    smoothing: bool = True,
    call_treatment: CallTreatment = CallTreatment.EQUITY,
) -> LatticeSolution:
    """Build the lattice for ``bond`` and run the backward induction."""
    require_int_at_least("n_steps", n_steps, 1)
    times = uniform_times(bond.maturity, n_steps)
    terms = build_contract_terms(bond, times)
    dt = bond.maturity / n_steps
    drift = market.rate - market.equity_yield
    geometry: LatticeGeometry
    if LatticeKind(kind) is LatticeKind.BINOMIAL:
        geometry = BinomialGeometry(market.spot, market.volatility, drift, dt)
    else:
        geometry = TrinomialGeometry(market.spot, market.volatility, drift, dt, stretch)
    return roll_back(
        geometry,
        terms,
        bond,
        market,
        discounting,
        smoothing=smoothing,
        call_treatment=call_treatment,
    )


def solve_lattice_extended(
    bond: ConvertibleBond,
    market: MarketData,
    *,
    kind: LatticeKind,
    n_steps: int,
    discounting: Discounting,
    stretch: float = math.sqrt(3.0),
    smoothing: bool = True,
    call_treatment: CallTreatment = CallTreatment.EQUITY,
) -> LatticeSolution:
    """Lattice started two steps **before** the valuation date (Pelsser and Vorst, 1994).

    The root sits at ``t = −2Δt`` with spot ``S0``; level 2 is the valuation date
    and its middle node is ``S0``. Delta and Gamma then come from level-2 nodes at
    the same time, and Theta from the root and the level-2 middle node, with no
    re-centring of the tree. No exercise and no coupon occur on the two extra
    levels.
    """
    require_int_at_least("n_steps", n_steps, 1)
    times = uniform_times(bond.maturity, n_steps)
    dt = bond.maturity / n_steps
    base = build_contract_terms(bond, times)
    ext = 2
    terms = ContractTerms(
        times=np.concatenate(([-2.0 * dt, -dt], times)),
        coupon=np.concatenate((np.zeros(ext), base.coupon)),
        accrued=np.concatenate((np.full(ext, base.accrued[0]), base.accrued)),
        can_convert=np.concatenate((np.zeros(ext, dtype=bool), base.can_convert)),
        call_price=np.concatenate((np.full(ext, np.nan), base.call_price)),
        call_trigger=np.concatenate((np.zeros(ext), base.call_trigger)),
        put_price=np.concatenate((np.full(ext, np.nan), base.put_price)),
        conversion_trigger=np.concatenate((np.zeros(ext), base.conversion_trigger)),
    )
    drift = market.rate - market.equity_yield
    geometry: LatticeGeometry
    if LatticeKind(kind) is LatticeKind.BINOMIAL:
        geometry = BinomialGeometry(market.spot, market.volatility, drift, dt)
    else:
        geometry = TrinomialGeometry(market.spot, market.volatility, drift, dt, stretch)
    return roll_back(
        geometry,
        terms,
        bond,
        market,
        discounting,
        smoothing=smoothing,
        call_treatment=call_treatment,
    )


def lattice_result(
    solution: LatticeSolution,
    bond: ConvertibleBond,
    market: MarketData,
    model: str,
    n_steps: int,
    extra: dict[str, object] | None = None,
) -> PricingResult:
    """Wrap a lattice solution into a :class:`PricingResult`."""
    cash = solution.cash
    diagnostics: dict[str, object] = {"n_steps": n_steps, **(extra or {})}
    if solution.conversion_probability is not None:
        diagnostics["conversion_probability"] = solution.conversion_probability
    return PricingResult(
        price=solution.value,
        model=model,
        bond_floor=bond_floor(bond, market),
        parity=float(bond.parity(market.spot)),
        accrued_interest=bond.accrued_interest(0.0),
        cash_component=cash,
        equity_component=None if cash is None else solution.value - cash,
        diagnostics=diagnostics,
    )

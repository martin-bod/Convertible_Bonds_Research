"""Glue between lattice geometries, contract terms and :class:`PricingResult`."""

import math
from enum import StrEnum

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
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
    EscrowedGeometry,
    LatticeGeometry,
    LatticeSolution,
    TrinomialGeometry,
    roll_back,
)


class LatticeKind(StrEnum):
    """Lattice family."""

    BINOMIAL = "binomial"
    TRINOMIAL = "trinomial"


def dividend_offsets(market: MarketData, times: FloatArray, maturity: float) -> FloatArray:
    """Value at each ``t_n`` of the cash dividends going ex in ``[t_n, T)``."""
    out = np.zeros(len(times))
    curve = market.rate_curve
    for d in market.dividends_before(maturity).dividends:
        ahead = times <= d.time + 1e-9
        if curve is None:
            disc = np.exp(-market.rate * (d.time - times))
        else:
            disc = curve.discount_factor(d.time) / curve.discount_factor(times)
        out += np.where(ahead, d.amount * disc, 0.0)
    return out


def build_geometry(
    kind: LatticeKind,
    market: MarketData,
    times: FloatArray,
    maturity: float,
    dt: float,
    stretch: float,
) -> LatticeGeometry:
    r"""Binomial or trinomial lattice, escrowed when the market has discrete dividends.

    Escrowed dividend model: the lattice is built on ``S* = S0 − PV0`` (``PV0``, value
    of the dividends at ``t = 0``) with the Beneder–Vorst volatility
    ``σ*² = σ² · mean_n (F_n / (F_n − PV_n))²``, ``F_n`` the forward and ``PV_n``
    the dividends still to come at ``t_n``: the variance of ``S*`` matches that of
    ``S`` on average over the life of the bond.

    With a risk-free curve the level drifts are ``r_n − q`` (forward rates).
    """
    drift = market.rate - market.equity_yield
    drifts = None
    if market.rate_curve is not None:
        drifts = market.forward_rates(times) - market.equity_yield
        drift = float(drifts[-1])
    offsets = dividend_offsets(market, times, maturity)
    i0 = int(np.argmin(np.abs(times)))
    pv0 = float(offsets[i0])
    spot = market.spot - pv0
    if spot <= 0.0:
        raise ValidationError("present value of the dividends exceeds the spot")
    # Beneder–Vorst: time-average of the variance of S* matching that of S along the
    # forward, sigma*^2 = mean_n sigma^2 (F_n / (F_n - PV_n))^2
    live = times >= -1e-12
    if market.rate_curve is None:
        fwd = market.spot * np.exp(drift * times[live])
    else:
        t_live = times[live]
        fwd = (
            market.spot
            * np.exp(-market.equity_yield * t_live)
            / market.rate_curve.discount_factor(t_live)
        )
    ratio = fwd / np.maximum(fwd - offsets[live], 1e-12 * fwd)
    vol = market.volatility * math.sqrt(float(np.mean(ratio**2)))
    base: LatticeGeometry
    if LatticeKind(kind) is LatticeKind.BINOMIAL:
        base = BinomialGeometry(spot, vol, drift, dt, drifts)
    else:
        base = TrinomialGeometry(spot, vol, drift, dt, stretch, drifts)
    if pv0 == 0.0 and not np.any(offsets):
        return base
    return EscrowedGeometry(base, offsets)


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
    geometry = build_geometry(kind, market, terms.times, bond.maturity, dt, stretch)
    if isinstance(geometry, EscrowedGeometry) and geometry.offsets[-2] > 0.0:
        smoothing = False  # a dividend in the last step: no lognormal closed form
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
    geometry = build_geometry(kind, market, terms.times, bond.maturity, dt, stretch)
    if isinstance(geometry, EscrowedGeometry) and geometry.offsets[-2] > 0.0:
        smoothing = False  # a dividend in the last step: no lognormal closed form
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

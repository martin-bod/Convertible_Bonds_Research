"""GUI back end: turn form inputs into contracts, price them and compute Greeks.

This module contains no widget code, so it can be unit-tested without a display.
Every number comes from the library: the GUI only collects inputs and shows
results.
"""

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np

from cbresearch.instruments import (
    CallSchedule,
    ConversionWindow,
    ConvertibleBond,
    CouponSchedule,
    ExercisePeriod,
    PutSchedule,
)
from cbresearch.market import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.black_scholes import BlackScholesApproximation
from cbresearch.pricing.bond import bond_floor, macaulay_duration, put_adjusted_bond_floor
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer, RecoveryBasis
from cbresearch.pricing.monte_carlo import MonteCarloPricer
from cbresearch.pricing.policy import CallTreatment
from cbresearch.pricing.trees import CRRPricer, Discounting, TrinomialPricer
from cbresearch.pricing.tsiveriotis_fernandes import (
    TFBinomialPricer,
    TFEuropeanClosedForm,
    TFPDEPricer,
    TFTrinomialPricer,
)
from cbresearch.pricing.tsiveriotis_fernandes.tf_pde import ConstraintMethod
from cbresearch.risk import (
    BumpSizes,
    Greeks,
    bump_greeks,
    heston_greeks,
    pde_greeks,
    tree_greeks,
)

# ------------------------------------------------------------------------ inputs


@dataclass(frozen=True, slots=True)
class ContractInputs:
    """Contract terms as entered in the form (times in years, prices per bond)."""

    face: float = 100.0
    maturity: float = 5.0
    conversion_ratio: float = 1.0
    coupon_rate: float = 0.04
    coupon_frequency: int = 2
    european: bool = False
    accrued_on_conversion: bool = False
    has_call: bool = False
    call_start: float = 2.0
    call_end: float = 5.0
    call_price: float = 110.0
    call_trigger: float | None = None
    has_put: bool = False
    put_date: float = 3.0
    put_price: float = 105.0

    def to_bond(self) -> ConvertibleBond:
        """Build the :class:`ConvertibleBond` (validated by the library)."""
        coupons = (
            CouponSchedule.regular(
                self.maturity, self.coupon_rate, self.coupon_frequency, self.face
            )
            if self.coupon_rate > 0.0
            else CouponSchedule()
        )
        calls = (
            CallSchedule(
                (
                    ExercisePeriod(
                        self.call_start, self.call_end, self.call_price, self.call_trigger
                    ),
                )
            )
            if self.has_call
            else CallSchedule()
        )
        puts = (
            PutSchedule((ExercisePeriod(self.put_date, self.put_date, self.put_price),))
            if self.has_put
            else PutSchedule()
        )
        return ConvertibleBond(
            maturity=self.maturity,
            conversion_ratio=self.conversion_ratio,
            face=self.face,
            coupons=coupons,
            calls=calls,
            puts=puts,
            conversion=ConversionWindow(self.maturity, self.maturity) if self.european else None,
            accrued_on_conversion=self.accrued_on_conversion,
        )


@dataclass(frozen=True, slots=True)
class MarketInputs:
    """Market data as entered in the form (rates as decimals)."""

    spot: float = 100.0
    volatility: float = 0.25
    rate: float = 0.04
    dividend_yield: float = 0.02
    credit_spread: float = 0.03
    borrow_cost: float = 0.0

    def to_market(self) -> MarketData:
        """Build the :class:`MarketData` (validated by the library)."""
        return MarketData(
            spot=self.spot,
            volatility=self.volatility,
            rate=self.rate,
            dividend_yield=self.dividend_yield,
            credit_spread=self.credit_spread,
            borrow_cost=self.borrow_cost,
        )


class Model(StrEnum):
    """Pricing models offered by the GUI."""

    BLACK_SCHOLES = "Black–Scholes approximation"
    TF_CLOSED_FORM = "TF European closed form"
    CRR = "CRR binomial"
    TRINOMIAL = "Trinomial tree"
    TF_BINOMIAL = "TF binomial"
    TF_TRINOMIAL = "TF trinomial"
    TF_PDE = "TF PDE (Crank–Nicolson)"
    HAZARD_PDE = "Hedge model PDE (AFV, Poisson default)"
    MONTE_CARLO = "Monte Carlo (Longstaff–Schwartz, hedge model)"


TREE_MODELS = frozenset({Model.CRR, Model.TRINOMIAL, Model.TF_BINOMIAL, Model.TF_TRINOMIAL})
TF_MODELS = frozenset({Model.TF_BINOMIAL, Model.TF_TRINOMIAL, Model.TF_PDE})
PDE_MODELS = frozenset({Model.TF_PDE, Model.HAZARD_PDE})
LOCAL_VOL_MODELS = frozenset({Model.TF_PDE, Model.HAZARD_PDE, Model.MONTE_CARLO})
"""Models that use ``MarketData.local_vol``; the others keep the flat volatility."""
HESTON_MODELS = frozenset({Model.MONTE_CARLO})
"""Models that use ``MarketData.heston``; the others keep the flat volatility."""
#: Models taking the default assumptions η, R, α of the hedge model.
HAZARD_MODELS = frozenset({Model.HAZARD_PDE, Model.MONTE_CARLO})
#: Discounting schemes available for the single-factor trees (TF has its own models).
SINGLE_FACTOR_DISCOUNTING = (Discounting.RISK_FREE, Discounting.RISKY, Discounting.BLENDED)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Model choice and numerical settings."""

    model: Model = Model.TF_PDE
    n_steps: int = 1000
    discounting: Discounting = Discounting.RISK_FREE
    smoothing: bool = True
    call_treatment: CallTreatment = CallTreatment.EQUITY
    n_space: int = 800
    n_time: int = 500
    constraints: ConstraintMethod = ConstraintMethod.IMPLICIT
    eta: float = 0.0
    recovery: float = 0.0
    recovery_basis: RecoveryBasis = RecoveryBasis.FACE
    alpha: float = 0.0
    n_paths: int = 20_000
    trading_days: bool = True
    """Monte Carlo: soft call and contingent conversion on 20 of 30 trading days."""

    def hazard_model(self) -> HazardModel:
        """Default assumptions of the hedge model (``p0`` implied from the spread)."""
        return HazardModel(
            eta=self.eta,
            recovery=self.recovery,
            recovery_basis=self.recovery_basis,
            alpha=self.alpha,
        )

    def settings(self) -> list[tuple[str, str]]:
        """Return the settings relevant to the chosen model, for display."""
        rows = [("Model", self.model.value)]
        if self.model in TREE_MODELS:
            rows.append(("Steps N", str(self.n_steps)))
            rows.append(("Last-step smoothing", "yes" if self.smoothing else "no"))
        if self.model in (Model.CRR, Model.TRINOMIAL):
            rows.append(("Discounting", self.discounting.value))
        if self.model in TF_MODELS:
            rows.append(("Call treatment (TF)", self.call_treatment.value))
        if self.model in PDE_MODELS:
            rows += [("Space nodes", str(self.n_space)), ("Time steps", str(self.n_time))]
        if self.model is Model.TF_PDE:
            rows.append(("Constraints", self.constraints.value))
        if self.model is Model.MONTE_CARLO:
            rows += [
                ("Paths", str(self.n_paths)),
                ("Triggers", "20 of 30 trading days" if self.trading_days else "instantaneous"),
            ]
        if self.model in HAZARD_MODELS:
            rows += [
                ("Share jump on default η", f"{self.eta:g}"),
                ("Recovery R", f"{self.recovery:.0%}"),
                ("Recovery basis", self.recovery_basis.value),
                ("Hazard exponent α", f"{self.alpha:g}"),
            ]
        return rows


# ------------------------------------------------------------------------ pricing


def _pde(spec: ModelSpec) -> TFPDEPricer | HazardPDEPricer:
    if spec.model is Model.HAZARD_PDE:
        return HazardPDEPricer(spec.n_space, spec.n_time, model=spec.hazard_model())
    return TFPDEPricer(
        spec.n_space,
        spec.n_time,
        call_treatment=spec.call_treatment,
        constraints=spec.constraints,
    )


def _monte_carlo(spec: ModelSpec) -> MonteCarloPricer:
    days = (20, 30) if spec.trading_days else None
    return MonteCarloPricer(
        spec.n_paths, model=spec.hazard_model(), soft_call_days=days, coco_days=days
    )


def price(bond: ConvertibleBond, market: MarketData, spec: ModelSpec) -> PricingResult:
    """Price ``bond`` with the model of ``spec``."""
    m, ct = spec.model, spec.call_treatment
    if m is Model.BLACK_SCHOLES:
        return BlackScholesApproximation().price(bond, market)
    if m is Model.TF_CLOSED_FORM:
        return TFEuropeanClosedForm().price(bond, market)
    if m is Model.CRR:
        return CRRPricer(spec.n_steps, spec.discounting, smoothing=spec.smoothing).price(
            bond, market
        )
    if m is Model.TRINOMIAL:
        return TrinomialPricer(spec.n_steps, spec.discounting, smoothing=spec.smoothing).price(
            bond, market
        )
    if m is Model.TF_BINOMIAL:
        return TFBinomialPricer(spec.n_steps, smoothing=spec.smoothing, call_treatment=ct).price(
            bond, market
        )
    if m is Model.TF_TRINOMIAL:
        return TFTrinomialPricer(spec.n_steps, smoothing=spec.smoothing, call_treatment=ct).price(
            bond, market
        )
    if m is Model.MONTE_CARLO:
        return _monte_carlo(spec).price(bond, market)
    return _pde(spec).price(bond, market)


def greeks(bond: ConvertibleBond, market: MarketData, spec: ModelSpec) -> Greeks:
    """Greeks with the engine suited to the model (see ``docs/theory/07_greeks.md``)."""
    m = spec.model
    if m is Model.BLACK_SCHOLES:
        return BlackScholesApproximation().greeks(bond, market)
    if m is Model.TF_CLOSED_FORM:
        fine = BumpSizes(spot=1e-3, vol=1e-4, rate=1e-5, credit=1e-5)
        return bump_greeks(TFEuropeanClosedForm(), bond, market, fine)
    if m in PDE_MODELS:
        return pde_greeks(bond, market, _pde(spec))
    if m is Model.MONTE_CARLO:
        # common random numbers (fixed seed) keep the bumps smooth
        sizes = BumpSizes(spot=0.02, vol=0.02)
        if market.heston is not None:
            return heston_greeks(_monte_carlo(spec), bond, market, sizes)
        return bump_greeks(_monte_carlo(spec), bond, market, sizes)
    kind = "binomial" if m in (Model.CRR, Model.TF_BINOMIAL) else "trinomial"
    discounting = "tf" if m in TF_MODELS else spec.discounting.value
    return tree_greeks(
        bond,
        market,
        kind=kind,
        discounting=discounting,
        n_steps=spec.n_steps,
        smoothing=spec.smoothing,
        call_treatment=spec.call_treatment.value,
    )


def profile_spots(spot: float, n: int = 13) -> list[float]:
    """Spot grid for the Greek profiles: 50% to 160% of the current spot."""
    return [float(s) for s in np.linspace(0.5 * spot, 1.6 * spot, n)]


def greek_profile(
    bond: ConvertibleBond,
    market: MarketData,
    spec: ModelSpec,
    spots: Sequence[float],
    progress: Callable[[int, int], None] | None = None,
) -> list[Greeks]:
    """Greeks at each spot of ``spots`` (other inputs unchanged)."""
    out = []
    for i, s in enumerate(spots):
        out.append(greeks(bond, replace(market, spot=s), spec))
        if progress is not None:
            progress(i + 1, len(spots))
    return out


# ------------------------------------------------------------------------ display


@dataclass(frozen=True, slots=True)
class Valuation:
    """A priced contract with everything the result panel shows."""

    bond: ConvertibleBond
    market: MarketData
    spec: ModelSpec
    result: PricingResult
    seconds: float

    def sections(self) -> list[tuple[str, list[tuple[str, str]]]]:
        """Return the result rows grouped by section: ``[(title, [(label, value)])]``."""
        r, b, m = self.result, self.bond, self.market
        v = r.price
        floor = bond_floor(b, m)
        parity = b.conversion_ratio * m.spot
        price_rows = [
            ("Dirty price", f"{v:.4f}"),
            ("Clean price", f"{v - r.accrued_interest:.4f}"),
            ("Accrued interest", f"{r.accrued_interest:.4f}"),
            ("Computation time", f"{self.seconds:.3f} s"),
        ]
        decomposition = [
            ("Bond floor B", f"{floor:.4f}"),
            ("Option value V − B", f"{v - floor:.4f}"),
        ]
        if b.puts.periods:
            decomposition.append(
                ("Put-adjusted bond floor", f"{put_adjusted_bond_floor(b, m):.4f}")
            )
        if r.cash_component is not None and r.equity_component is not None:
            decomposition += [
                ("TF cash component C", f"{r.cash_component:.4f}"),
                ("TF equity component E", f"{r.equity_component:.4f}"),
            ]
        metrics = [
            ("Parity κS", f"{parity:.4f}"),
            ("Conversion premium V/(κS) − 1", f"{v / parity - 1.0:.2%}"),
            ("Investment premium V/B − 1", f"{v / floor - 1.0:.2%}"),
            ("Break-even spot V/κ", f"{v / b.conversion_ratio:.4f}"),
            ("Conversion price F/κ", f"{b.conversion_price:.4f}"),
            ("Maturity conversion strike", f"{b.maturity_conversion_strike:.4f}"),
            ("Risky rate y = r + r_c", f"{m.risky_rate:.2%}"),
            *(
                [("Hazard rate p0 = r_c/(1 − R)", f"{self.spec.hazard_model().base_hazard(m):.2%}")]
                if self.spec.model is Model.HAZARD_PDE
                else []
            ),
            ("Bond floor duration", f"{macaulay_duration(b, m.risky_rate):.3f} years"),
        ]
        contract = [
            ("Face", f"{b.face:g}"),
            ("Maturity", f"{b.maturity:g} years"),
            ("Conversion ratio κ", f"{b.conversion_ratio:g}"),
            ("Coupons", f"{len(b.coupons.periods)} remaining"),
            ("Conversion", "at maturity" if b.is_european else "any time"),
        ]
        for p in b.calls.periods:
            trig = "" if p.trigger is None else f", trigger {p.trigger:.0%} of conv. price"
            contract.append(("Call", f"{p.price:g} (clean), years {p.start:g}–{p.end:g}{trig}"))
        for p in b.puts.periods:
            contract.append(("Put", f"{p.price:g} (clean), year {p.start:g}"))
        market = [
            ("Spot S", f"{m.spot:g}"),
            ("Volatility σ", f"{m.volatility:.2%}"),
            ("Risk-free rate r", f"{m.rate:.2%}"),
            ("Dividend yield q", f"{m.dividend_yield:.2%}"),
            ("Credit spread r_c", f"{m.credit_spread:.2%}"),
            ("Borrow cost b (drift r − q − b)", f"{m.borrow_cost:.2%}"),
        ]
        if m.local_vol is not None:
            used = self.spec.model in LOCAL_VOL_MODELS
            lv = m.local_vol
            market.insert(
                2,
                (
                    "Local volatility (Dupire)",
                    f"used, range {lv.sigma.min():.0%}–{lv.sigma.max():.0%}"
                    if used
                    else "ignored by this model (flat σ above)",
                ),
            )
        if m.heston is not None:
            h = m.heston
            market.insert(
                2,
                (
                    "Heston stochastic volatility",
                    f"used, √v0 {h.v0**0.5:.0%}, √θ {h.theta**0.5:.0%}, ρ {h.rho:+.2f}"
                    if self.spec.model in HESTON_MODELS
                    else "ignored by this model (flat σ above; Monte Carlo uses it)",
                ),
            )
        if m.rate_curve is not None:
            market.insert(-3, ("Risk-free curve", "used (r above: zero rate at maturity)"))
        diagnostics = [(k, _fmt(val)) for k, val in r.diagnostics.items()]
        return [
            ("Price", price_rows),
            ("Decomposition", decomposition),
            ("Market metrics", metrics),
            ("Model", self.spec.settings()),
            ("Contract", contract),
            ("Market", market),
            ("Diagnostics", diagnostics),
        ]


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, tuple):
        return "(" + ", ".join(_fmt(x) for x in value) + ")"
    return str(value)


def value(bond: ConvertibleBond, market: MarketData, spec: ModelSpec) -> Valuation:
    """Price and time the valuation."""
    t0 = time.perf_counter()
    result = price(bond, market, spec)
    return Valuation(bond, market, spec, result, time.perf_counter() - t0)


@dataclass(frozen=True, slots=True)
class GreekInfo:
    """Display metadata of one Greek."""

    key: str
    title: str
    unit: str
    definition: str


GREEKS_INFO = (
    GreekInfo("delta", "Delta", "per unit of S", "∂V/∂S: price change for a 1-unit move in S."),
    GreekInfo("gamma", "Gamma", "per unit² of S", "∂²V/∂S²: Delta change for a 1-unit move in S."),
    GreekInfo("vega", "Vega", "per vol point", "∂V/∂σ × 0.01: change for +1 volatility point."),
    GreekInfo("theta", "Theta", "per calendar day", "∂V/∂t / 365: change after one day."),
    GreekInfo("rho", "Rho", "per bp of r", "∂V/∂r × 1e-4, credit spread held fixed."),
    GreekInfo("credit_rho", "Credit Rho", "per bp of r_c", "∂V/∂r_c × 1e-4: credit sensitivity."),
)


def delta_percent(delta: float, bond: ConvertibleBond) -> float:
    """Delta as a fraction of the conversion shares, ``Δ / κ`` (the hedge ratio)."""
    return delta / bond.conversion_ratio


DELTA_PERCENT_TITLE = "Delta % (Δ/κ, hedge ratio)"


MC_GAMMA_NOTE = "Monte Carlo noise, not usable (std over seeds > value)"
"""Unit text of the Monte Carlo Gamma (theory note 14, *Greeks in the GUI*)."""


def greek_rows(
    g: Greeks, bond: ConvertibleBond, market: MarketData, *, noisy_gamma: bool = False
) -> list[tuple[str, str, str]]:
    """Summary rows ``(name, value, unit)``; Delta % follows Delta, Gamma 1% comes last.

    ``noisy_gamma`` (Monte Carlo) replaces the Gamma units with :data:`MC_GAMMA_NOTE`.
    """
    rows = []
    for i in GREEKS_INFO:
        unit = MC_GAMMA_NOTE if noisy_gamma and i.key == "gamma" else i.unit
        rows.append((i.title, f"{getattr(g, i.key):.6f}", unit))
        if i.key == "delta":
            pct = delta_percent(g.delta, bond)
            rows.append((DELTA_PERCENT_TITLE, f"{pct:.2%}", "of the conversion shares"))
    gamma_unit = MC_GAMMA_NOTE if noisy_gamma else "change in Delta for +1% in S"
    rows.append(("Gamma 1%", f"{g.gamma * market.spot * 0.01:.6f}", gamma_unit))
    if g.heston is not None:
        h = g.heston
        pct = delta_percent(h.delta_mv, bond)
        rows += [
            ("Delta min. variance", f"{h.delta_mv:.6f}", "Δ + ρξ/S · ∂V/∂v0 (Heston)"),
            ("Delta % min. variance", f"{pct:.2%}", "of the conversion shares"),
            ("Vega short (√v0)", f"{h.vega_v0:.6f}", "per vol point of √v0"),
            ("Vega long (√θ)", f"{h.vega_theta:.6f}", "per vol point of √θ"),
            ("Correlation ρ", f"{h.correlation:.6f}", "per +0.01 of ρ"),
            ("Vol of vol ξ", f"{h.vol_of_vol:.6f}", "per +0.01 of ξ"),
        ]
    return rows


def is_finite_greeks(g: Greeks) -> bool:
    """Whether every Greek is a finite number."""
    return all(math.isfinite(getattr(g, i.key)) for i in GREEKS_INFO)


# ------------------------------------------------------------------------ presets


PRESETS: dict[str, tuple[ContractInputs, MarketInputs]] = {
    "Canonical — American, no call": (ContractInputs(), MarketInputs()),
    "Canonical — callable 110 from year 2": (ContractInputs(has_call=True), MarketInputs()),
    "Canonical — callable and putable": (
        ContractInputs(has_call=True, has_put=True),
        MarketInputs(),
    ),
    "Canonical — European conversion": (ContractInputs(european=True), MarketInputs()),
    "AFV (2003) benchmark": (
        ContractInputs(coupon_rate=0.08, has_call=True, has_put=True),
        MarketInputs(volatility=0.20, rate=0.05, dividend_yield=0.0, credit_spread=0.02),
    ),
}

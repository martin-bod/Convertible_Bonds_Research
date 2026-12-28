"""Back end of the *Hedging* tab: delta-hedge simulation of the priced bond.

No widget code here. :func:`simulate_hedge` solves the model once on a PDE value
surface (:class:`~cbresearch.hedging.ValueSurface`), simulates share paths at a
realised volatility, runs the long bond / short Δ shares book
(:func:`~cbresearch.hedging.delta_hedge`) and returns what the tab shows: the P&L
distribution, its attribution, the exits, the break-even volatility and the paths
of the book value.

Scenarios: a real-world share ``drift`` (a view on the share instead of the
hedger's risk-neutral drift) and an implied volatility shock of ``vol_shock`` at
``shock_time``: the bond is then re-marked on a second surface solved at the
shocked volatility (vega P&L), and the realised volatility may switch to
``realised_vol_after``.

Heston world (``heston_world``): the share paths follow the Heston parameters of the
market (the *Heston* volatility choice), so the realised volatility is stochastic
and correlated with the share, while the bond stays marked and hedged on the
flat-volatility surface. It measures what a desk hedging at a fixed volatility
loses when the volatility is stochastic, not a Heston Delta.

The value surface comes from the hedge-model PDE for the *Hedge model PDE* and
*Monte Carlo* models (same default assumptions), and from the TF PDE for every
other model.
"""

import time
from dataclasses import dataclass

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_int_at_least, require_non_negative
from cbresearch.gui.service import HAZARD_MODELS, ModelSpec
from cbresearch.hedging import (
    COMPONENTS,
    DefaultScenario,
    HedgeCosts,
    Remark,
    ValueSurface,
    breakeven,
    delta_hedge,
    hedge_times,
    risk_neutral_drift,
    risk_neutral_drifts,
    simulate_paths,
)
from cbresearch.instruments import ConvertibleBond
from cbresearch.market import MarketData
from cbresearch.pricing.credit import HazardPDEPricer
from cbresearch.pricing.tsiveriotis_fernandes import TFPDEPricer

#: Rebalancing choices: label → (simulation steps per year, rebalance every k steps).
REBALANCING: dict[str, tuple[int, int]] = {
    "Daily": (252, 1),
    "Weekly": (252, 5),
    "Monthly": (252, 21),
}

COMPONENT_LABELS = {
    "initial_edge": "Initial edge (model − purchase)",
    "theta": "Theta (time decay)",
    "gamma": "Gamma (½ΓΔS²)",
    "delta_slippage": "Delta slippage (rebalancing)",
    "vega": "Vega (implied vol shock)",
    "carry": "Carry (funding, dividends, borrow, coupons)",
    "costs": "Trading costs",
    "default": "Default",
    "residual": "Residual (model re-marking)",
}


@dataclass(frozen=True, slots=True)
class HedgeInputs:
    """Settings of the hedge simulation, as entered in the tab.

    Parameters
    ----------
    realised_vol
        Volatility of the simulated share (the pricing one gives zero expected P&L).
    horizon
        Years simulated (capped at the bond maturity).
    rebalancing
        Key of :data:`REBALANCING`.
    n_paths
        Number of paths (even).
    cost_bps
        Cost of trading shares, in basis points of the traded notional.
    funding_spread
        Spread over ``r`` paid on the financing of the bond.
    hedge_ratio
        Fraction of the model Delta sold short.
    with_default
        Simulate defaults (hedge-model and Monte Carlo models only).
    seed
        Seed of the paths.
    purchase_price
        Dirty price paid for the bond (``None``: the model price).
    drift
        Expected return of the share (``None``: the hedger's risk-neutral ``r − q − b``).
    vol_shock
        Change of the implied (pricing) volatility at ``shock_time``, e.g. ``0.05`` for
        +5 points (0: no shock).
    shock_time
        Date of the shock in years (``None``: half the horizon).
    realised_vol_after
        Realised volatility after ``shock_time`` (``None``: ``realised_vol`` throughout).
    heston_world
        Simulate the share with the market's Heston parameters instead of
        ``realised_vol`` (see the module docstring).
    """

    realised_vol: float
    horizon: float = 1.0
    rebalancing: str = "Daily"
    n_paths: int = 2000
    cost_bps: float = 0.0
    funding_spread: float = 0.0
    hedge_ratio: float = 1.0
    with_default: bool = False
    seed: int = 1
    purchase_price: float | None = None
    drift: float | None = None
    vol_shock: float = 0.0
    shock_time: float | None = None
    realised_vol_after: float | None = None
    heston_world: bool = False

    def __post_init__(self) -> None:
        if not self.realised_vol > 0.0:
            raise ValidationError("realised volatility must be > 0")
        if not self.horizon > 0.0:
            raise ValidationError("horizon must be > 0")
        if self.rebalancing not in REBALANCING:
            raise ValidationError(f"unknown rebalancing {self.rebalancing!r}")
        require_int_at_least("n_paths", self.n_paths, 2)
        require_non_negative("cost_bps", self.cost_bps)
        require_non_negative("funding_spread", self.funding_spread)
        if self.shock_time is not None and not self.shock_time > 0.0:
            raise ValidationError("the shock date must be > 0")
        if self.realised_vol_after is not None and not self.realised_vol_after > 0.0:
            raise ValidationError("realised volatility after the shock must be > 0")
        if self.heston_world and self.realised_vol_after is not None:
            raise ValidationError("the Heston world sets the realised vol: leave 'after' blank")

    @property
    def has_scenario_shock(self) -> bool:
        """Whether an implied vol shock or a realised vol change is simulated."""
        return self.vol_shock != 0.0 or self.realised_vol_after is not None


@dataclass(frozen=True, slots=True)
class HedgeReport:
    """Everything the *Hedging* tab shows."""

    rows: list[tuple[str, list[tuple[str, str]]]]
    """Result rows by section: ``[(title, [(label, value)])]``."""
    final_pnl: FloatArray
    """P&L of each path, discounted to today."""
    times: FloatArray
    mtm_bands: FloatArray
    """Discounted book value over time: rows 5%, 50%, 95% quantiles and the mean."""
    surface_model: str
    seconds: float


def _surface_pricer(spec: ModelSpec) -> TFPDEPricer | HazardPDEPricer:
    if spec.model in HAZARD_MODELS:
        return HazardPDEPricer(spec.n_space, spec.n_time, model=spec.hazard_model())
    return TFPDEPricer(
        spec.n_space,
        spec.n_time,
        call_treatment=spec.call_treatment,
        constraints=spec.constraints,
    )


def simulate_hedge(
    bond: ConvertibleBond, market: MarketData, spec: ModelSpec, inputs: HedgeInputs
) -> HedgeReport:
    """Run the delta-hedge simulation of ``bond`` (see the module docstring)."""
    t0 = time.perf_counter()
    pricer = _surface_pricer(spec)
    surface = ValueSurface.from_pde(bond, market, pricer)
    horizon = min(inputs.horizon, bond.maturity)
    steps, every = REBALANCING[inputs.rebalancing]
    ex_dates = market.dividends.within(0.0, horizon).times
    shock_t = 0.5 * horizon if inputs.shock_time is None else inputs.shock_time
    shocked = inputs.has_scenario_shock and shock_t < horizon
    times = hedge_times(horizon, steps, (*ex_dates, shock_t) if shocked else ex_dates)

    remark = None
    shocked_vol = market.volatility + inputs.vol_shock
    if shocked and inputs.vol_shock != 0.0:
        if not shocked_vol > 0.0:
            raise ValidationError("the shocked implied volatility must be > 0")
        remark = Remark(
            shock_t,
            ValueSurface.from_pde(bond, market.bumped(volatility=inputs.vol_shock), pricer),
        )
    vol: float | FloatArray = inputs.realised_vol
    if shocked and inputs.realised_vol_after is not None:
        vol = np.where(times[:-1] >= shock_t - 1e-10, inputs.realised_vol_after, vol)

    default = None
    if inputs.with_default:
        if spec.model not in HAZARD_MODELS:
            raise ValidationError("defaults are simulated with the hedge-model or Monte Carlo")
        default = DefaultScenario.from_model(spec.hazard_model(), bond, market)
        if default.hazard == 0.0:
            default = None
    heston = None
    if inputs.heston_world:
        heston = market.heston
        if heston is None:
            raise ValidationError(
                "the Heston world needs Heston parameters: choose the Heston volatility"
            )
    n_paths = inputs.n_paths + inputs.n_paths % 2
    drift = risk_neutral_drift(market) if inputs.drift is None else inputs.drift
    paths = simulate_paths(
        market.spot,
        times,
        volatility=vol,
        drift=risk_neutral_drifts(market, times) if inputs.drift is None else drift,
        n_paths=n_paths,
        seed=inputs.seed,
        default=default,
        dividends=market.dividends if len(market.dividends) else None,
        heston=heston,
    )
    result = delta_hedge(
        surface,
        bond,
        market,
        paths,
        purchase_price=inputs.purchase_price,
        costs=HedgeCosts(inputs.cost_bps, inputs.funding_spread),
        rebalance_every=every,
        hedge_ratio=inputs.hedge_ratio,
        default=default,
        remark=remark,
    )
    s = result.summary(discounted=True)
    be = breakeven(surface, market)

    disc = market.risk_free_curve.discount_factor(result.times)
    book = result.mtm * disc
    bands = np.vstack((np.quantile(book, [0.05, 0.5, 0.95], axis=0), book.mean(axis=0)))
    sharpe = s.mean / s.std if s.std > 0.0 else float("nan")
    scenario: list[tuple[str, str]] = []
    if shocked:
        scenario.append(("Shock date", f"{shock_t:.2f} y"))
        if remark is not None:
            scenario.append(
                (
                    "Implied vol shock",
                    f"{inputs.vol_shock * 100:+.2f} pts "
                    f"({market.volatility:.2%} → {shocked_vol:.2%})",
                )
            )
        if inputs.realised_vol_after is not None:
            scenario.append(
                (
                    "Realised vol before / after",
                    f"{inputs.realised_vol:.2%} / {inputs.realised_vol_after:.2%}",
                )
            )
    elif inputs.has_scenario_shock:
        scenario.append(("Shock", f"none: date {shock_t:.2f} y not before the horizon"))
    if heston is not None:
        rv = paths.realised_vols()
        scenario += [
            ("Realised vol", "Heston (stochastic), bond hedged at the flat pricing vol"),
            ("√v0 / √θ", f"{heston.v0**0.5:.2%} / {heston.theta**0.5:.2%}"),
            ("κ / ξ / ρ", f"{heston.kappa:.2f} / {heston.xi:.2f} / {heston.rho:+.2f}"),
            (
                "Realised vol over paths: 5% / median / 95%",
                " / ".join(f"{x:.2%}" for x in np.quantile(rv, [0.05, 0.5, 0.95])),
            ),
        ]
    realised = "Heston" if heston is not None else f"{inputs.realised_vol:.2%}"
    rows: list[tuple[str, list[tuple[str, str]]]] = [
        (
            "Set-up",
            [
                ("Value surface", f"{pricer.name} ({pricer.n_space} × {pricer.n_time})"),
                ("Model price (dirty)", f"{result.model_price:.4f}"),
                ("Purchase price (dirty)", f"{result.purchase_price:.4f}"),
                (
                    "Pricing vol / realised vol",
                    f"{market.volatility:.2%} / {realised}",
                ),
                (
                    "Share drift",
                    f"{drift:+.2%}" + (" (risk-neutral)" if inputs.drift is None else ""),
                ),
                ("Horizon", f"{horizon:.2f} y, {inputs.rebalancing.lower()} rebalancing"),
                ("Paths", f"{n_paths}" + (", with defaults" if default is not None else "")),
            ],
        ),
        (
            "Volatility scenario",
            scenario,
        ),
        (
            "P&L at the horizon (discounted to today)",
            [
                ("Mean ± standard error", f"{s.mean:+.4f} ± {s.stderr:.4f}"),
                ("Standard deviation", f"{s.std:.4f}"),
                (
                    "5% / median / 95%",
                    f"{s.quantile_05:+.3f} / {s.median:+.3f} / {s.quantile_95:+.3f}",
                ),
                ("Mean / std", f"{sharpe:+.3f}"),
            ],
        ),
        (
            "Attribution (mean per path)",
            [(COMPONENT_LABELS[k], f"{s.components[k]:+.4f}") for k in COMPONENTS],
        ),
        (
            "Exits",
            [(k.capitalize(), f"{v} ({v / n_paths:.1%})") for k, v in s.exits.items() if v],
        ),
        (
            "Break-even today",
            [
                ("Break-even volatility", f"{be.volatility:.2%}"),
                ("Break-even daily move", f"{be.daily_move:.4f}"),
                ("Delta / Gamma", f"{be.delta:.4f} / {be.gamma:.6f}"),
                ("Theta + carry per day", f"{(be.theta + be.carry) / 365:+.5f}"),
            ],
        ),
    ]
    return HedgeReport(
        rows=[(title, items) for title, items in rows if items],
        final_pnl=result.discounted_pnl,
        times=result.times,
        mtm_bands=bands,
        surface_model=pricer.name,
        seconds=time.perf_counter() - t0,
    )


__all__ = [
    "COMPONENT_LABELS",
    "REBALANCING",
    "HedgeInputs",
    "HedgeReport",
    "simulate_hedge",
]

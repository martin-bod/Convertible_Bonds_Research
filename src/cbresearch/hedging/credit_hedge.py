r"""Compare Delta hedges of a convertible when the credit moves with the share.

The **world** is the hedge model with a share-dependent default intensity
``p(S) = p0 (S/S_ref)^α`` (:class:`~cbresearch.pricing.credit.HazardModel`): the
spread widens as the share falls, and default drops the share by ``η``. The bond is
marked and exercised on the world's own value surface, so the only thing that
changes between hedgers is the Delta: each hedger shorts the Delta of its model
(:func:`~cbresearch.hedging.delta_hedge` with ``hedge_surface``). Typical hedgers:

* Tsiveriotis–Fernandes, whose credit has no link to the share;
* the hedge model with ``α = 0`` (same ``p0``);
* the hedge model with the world's ``α``, and with a wrong ``α`` (calibration error);
* a hedge ratio that weighs the diffusion against the default jump
  (:class:`JumpAwareHedge`, :class:`MinVariance`).

Paths, defaults and marks are common to all hedgers, so differences between them
are not Monte Carlo noise. The P&L is discounted to ``t = 0``. With the world's
drift, volatility and default, the expected P&L is zero for every hedger; the
quality of a hedge is the **dispersion** of its P&L, split between paths without
default (the diffusion and spread hedge) and paths that default (the jump, which
shares alone cannot hedge fully).

Minimum-variance hedge
----------------------
With shares alone the book carries two risks for one hedge ratio ``h``. Over
``dt`` the diffusion moves the hedged book by ``(V_S − h) σ S dW`` and a default
(probability ``p dt``) by ``V_D − V + h η S``, ``V_D`` the bond just after default
(``R F``, or the shares ``κ S (1 − η)`` if converting is allowed and worth more).
The variance per unit of time

.. math:: (V_S - h)^2 σ^2 S^2 + p\,(V_D - V + h η S)^2

is smallest at

.. math:: h_{MV} = \frac{σ^2 V_S + p η^2 h_J}{σ^2 + p η^2},
          \qquad h_J = \frac{V - V_D}{η S},

a weighted mean of the model Delta ``V_S`` and the jump-to-default hedge ``h_J``,
which makes the book flat on default. The weights are the variances of the share
from the diffusion, ``σ²``, and from the jump, ``p η²``.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import BoolArray, FloatArray
from cbresearch.core.validation import require_positive
from cbresearch.hedging.paths import (
    DefaultScenario,
    hedge_times,
    risk_neutral_drifts,
    simulate_paths,
)
from cbresearch.hedging.simulator import DeltaSource, HedgeCosts, delta_hedge
from cbresearch.hedging.surface import SurfacePoint, ValueSurface
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.credit.default_model import HazardModel
from cbresearch.pricing.credit.hazard_pde import HazardPDEPricer
from cbresearch.pricing.tsiveriotis_fernandes.tf_pde import TFPDEPricer

type HedgePricer = TFPDEPricer | HazardPDEPricer


@dataclass(frozen=True, slots=True)
class JumpAwareHedge:
    """Hedge ratio that also hedges the default jump (module docstring).

    ``surface`` is the hedger's model value, ``default`` its default process (``p(S)``,
    ``η``, ``R``), ``volatility`` its diffusion volatility and ``face`` the bond's
    face. ``jump_only`` gives the jump-to-default hedge ``h_J``, otherwise the
    minimum-variance ratio ``h_MV``. Usable as ``hedge_surface`` of
    :func:`~cbresearch.hedging.delta_hedge`.
    """

    surface: ValueSurface
    default: DefaultScenario
    volatility: float
    face: float
    jump_only: bool = False

    def __post_init__(self) -> None:
        require_positive("volatility", self.volatility)
        require_positive("face", self.face)
        if self.default.eta <= 0.0:
            raise ValidationError("the default must move the share (eta > 0)")

    @property
    def maturity(self) -> float:
        """Maturity of the surface."""
        return self.surface.maturity

    def value_after_default(self, t: float, spots: FloatArray) -> FloatArray:
        """``V_D``: recovery, or conversion into the post-default share when allowed."""
        s = np.asarray(spots, dtype=np.float64)
        recovered = np.full(s.shape, self.default.recovery * self.face)
        terms = self.surface.exercise_terms(t)
        if not terms.can_convert:
            return recovered
        shares = self.surface.conversion_ratio * s * (1.0 - self.default.eta)
        out: FloatArray = np.where(
            s >= terms.conversion_trigger, np.maximum(recovered, shares), recovered
        )
        return out

    def at(self, t: float, spots: FloatArray) -> SurfacePoint:
        """Model value and Gamma, with the hedge ratio in ``delta``."""
        pt = self.surface.at(t, spots)
        s = np.asarray(spots, dtype=np.float64)
        eta = self.default.eta
        jump = (pt.value - self.value_after_default(t, s)) / (eta * s)
        if self.jump_only:
            return SurfacePoint(pt.value, jump, pt.gamma)
        w_jump = self.default.intensity(s) * eta**2
        w_diff = self.volatility**2
        h = (w_diff * pt.delta + w_jump * jump) / (w_diff + w_jump)
        return SurfacePoint(pt.value, h, pt.gamma)


@dataclass(frozen=True, slots=True)
class MinVariance:
    """Hedger of :func:`compare_hedges` that uses :class:`JumpAwareHedge` on a hedge model.

    The default process and ``η`` come from ``pricer.model``, the volatility from the
    market.
    """

    pricer: HazardPDEPricer
    jump_only: bool = False


type Hedger = HedgePricer | MinVariance


@dataclass(frozen=True, slots=True)
class HedgeRun:
    """Discounted P&L of one hedger along the common paths."""

    label: str
    initial_delta: float
    """Shares shorted per bond at ``t = 0``."""
    pnl: FloatArray
    defaulted: BoolArray

    @property
    def mean(self) -> float:
        """Mean P&L (zero up to noise when the world is the pricing model)."""
        return float(np.mean(self.pnl))

    @property
    def std(self) -> float:
        """Standard deviation of the P&L over all paths."""
        return float(np.std(self.pnl, ddof=1))

    @property
    def std_no_default(self) -> float:
        """Standard deviation over the paths without default (diffusion and spread)."""
        kept = self.pnl[~self.defaulted]
        return float(np.std(kept, ddof=1)) if len(kept) > 1 else float("nan")

    @property
    def mean_default(self) -> float:
        """Mean P&L of the paths that default (the jump left unhedged)."""
        hit = self.pnl[self.defaulted]
        return float(np.mean(hit)) if len(hit) else float("nan")

    @property
    def quantile_05(self) -> float:
        """5 % quantile of the P&L."""
        return float(np.quantile(self.pnl, 0.05))


@dataclass(frozen=True, slots=True)
class HedgeComparison:
    """Result of :func:`compare_hedges`."""

    spot: float
    horizon: float
    world: DefaultScenario
    realised_vol: float
    n_paths: int
    n_defaults: int
    runs: tuple[HedgeRun, ...]

    def run(self, label: str) -> HedgeRun:
        """Return the run of the hedger called ``label``."""
        for r in self.runs:
            if r.label == label:
                return r
        raise KeyError(label)

    def rows(self) -> list[tuple[str, ...]]:
        """Header and one row per hedger, for display."""
        head = ("Hedge", "Δ0", "mean", "std", "std no default", "mean default", "5 %")
        body = [
            (
                r.label,
                f"{r.initial_delta:.3f}",
                f"{r.mean:+.2f}",
                f"{r.std:.2f}",
                f"{r.std_no_default:.2f}",
                f"{r.mean_default:+.2f}",
                f"{r.quantile_05:+.2f}",
            )
            for r in self.runs
        ]
        return [head, *body]

    def markdown(self) -> str:
        """Return the rows as a Markdown table."""
        rows = self.rows()
        lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
        lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        return "\n".join(lines)


def credit_hedgers(
    world: HazardModel,
    alphas: tuple[float, ...] = (),
    *,
    n_space: int = 800,
    n_time: int = 500,
    jump_aware: bool = False,
) -> dict[str, Hedger]:
    """TF, hedge model with ``α = 0``, with the world's ``α``, and with each of ``alphas``.

    The hedge-model hedgers keep the world's ``η``, recovery and ``p0``. With
    ``jump_aware``, the minimum-variance and jump-to-default hedges of the world's
    model are added (labels ``h_MV`` and ``h_J``).
    """
    out: dict[str, Hedger] = {"TF": TFPDEPricer(n_space, n_time)}
    for a in (0.0, world.alpha, *alphas):
        label = f"α = {a:+.1f}" + (" (world)" if a == world.alpha else "")
        if label not in out:
            out[label] = HazardPDEPricer(n_space, n_time, model=replace(world, alpha=a))
    if jump_aware:
        own = HazardPDEPricer(n_space, n_time, model=world)
        out["h_MV (world)"] = MinVariance(own)
        out["h_J (world)"] = MinVariance(own, jump_only=True)
    return out


def compare_hedges(
    bond: ConvertibleBond,
    market: MarketData,
    world: HazardModel,
    hedgers: Mapping[str, Hedger],
    *,
    horizon: float = 1.0,
    steps_per_year: int = 252,
    n_paths: int = 4000,
    seed: int | None = 1,
    realised_vol: float | None = None,
    n_space: int = 800,
    n_time: int = 500,
    costs: HedgeCosts | None = None,
    rebalance_every: int = 1,
) -> HedgeComparison:
    """Hedge a long ``bond`` along paths of the ``world`` with each hedger's Delta.

    The paths follow the world's default process with the risk-neutral drift and
    ``realised_vol`` (default: ``market.volatility``). The bond is marked on the
    world's surface (a :class:`HazardPDEPricer` with ``n_space × n_time``).
    """
    require_positive("horizon", horizon)
    if horizon > bond.maturity:
        raise ValidationError("the horizon goes beyond the maturity")
    if not hedgers:
        raise ValidationError("give at least one hedger")
    mark = ValueSurface.from_pde(bond, market, HazardPDEPricer(n_space, n_time, model=world))
    scenario = DefaultScenario.from_model(world, bond, market)
    times = hedge_times(horizon, steps_per_year)
    vol = market.volatility if realised_vol is None else realised_vol
    paths = simulate_paths(
        market.spot,
        times,
        volatility=vol,
        drift=risk_neutral_drifts(market, times),
        n_paths=n_paths,
        seed=seed,
        default=scenario,
    )
    defaulted = paths.default_index >= 0
    runs = []
    surfaces: dict[int, ValueSurface] = {}

    def surface_of(pricer: HedgePricer) -> ValueSurface:
        key = id(pricer)
        if key not in surfaces:
            surfaces[key] = ValueSurface.from_pde(bond, market, pricer)
        return surfaces[key]

    for label, hedger in hedgers.items():
        source: DeltaSource
        if isinstance(hedger, MinVariance):
            source = JumpAwareHedge(
                surface_of(hedger.pricer),
                DefaultScenario.from_model(hedger.pricer.model, bond, market),
                market.volatility,
                bond.face,
                jump_only=hedger.jump_only,
            )
        else:
            source = surface_of(hedger)
        result = delta_hedge(
            mark,
            bond,
            market,
            paths,
            costs=costs,
            rebalance_every=rebalance_every,
            default=scenario,
            hedge_surface=source,
        )
        runs.append(
            HedgeRun(label, float(result.hedge_ratio[0, 0]), result.discounted_pnl, defaulted)
        )
    return HedgeComparison(
        spot=market.spot,
        horizon=horizon,
        world=scenario,
        realised_vol=vol,
        n_paths=n_paths,
        n_defaults=int(defaulted.sum()),
        runs=tuple(runs),
    )


__all__ = [
    "HedgeComparison",
    "HedgePricer",
    "HedgeRun",
    "Hedger",
    "JumpAwareHedge",
    "MinVariance",
    "compare_hedges",
    "credit_hedgers",
]

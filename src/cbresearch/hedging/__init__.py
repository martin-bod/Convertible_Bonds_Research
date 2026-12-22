"""Hedging: model value surfaces, share price scenarios and a delta-hedge simulator.

Typical use::

    surface = ValueSurface.from_pde(bond, market)          # one backward PDE solve
    times = hedge_times(1.0)                                # daily for one year
    paths = simulate_paths(market.spot, times, volatility=0.30,
                           drift=risk_neutral_drift(market), n_paths=2000, seed=1)
    result = delta_hedge(surface, bond, market, paths,
                         purchase_price=98.5, costs=HedgeCosts(share_cost_bps=5))
    result.summary()

See :mod:`cbresearch.hedging.simulator` for the accounting and the P&L attribution.
"""

from cbresearch.hedging.credit_hedge import (
    HedgeComparison,
    HedgePricer,
    Hedger,
    HedgeRun,
    JumpAwareHedge,
    MinVariance,
    compare_hedges,
    credit_hedgers,
)
from cbresearch.hedging.paths import (
    DefaultScenario,
    SpotPaths,
    hedge_times,
    risk_neutral_drift,
    risk_neutral_drifts,
    simulate_paths,
)
from cbresearch.hedging.simulator import (
    COMPONENTS,
    DeltaSource,
    ExitReason,
    HedgeCosts,
    HedgeResult,
    HedgeSummary,
    Remark,
    delta_hedge,
)
from cbresearch.hedging.surface import (
    Breakeven,
    ExerciseTerms,
    SurfacePoint,
    ValueSurface,
    breakeven,
)

__all__ = [
    "COMPONENTS",
    "Breakeven",
    "DefaultScenario",
    "DeltaSource",
    "ExerciseTerms",
    "ExitReason",
    "HedgeComparison",
    "HedgeCosts",
    "HedgePricer",
    "HedgeResult",
    "HedgeRun",
    "HedgeSummary",
    "Hedger",
    "JumpAwareHedge",
    "MinVariance",
    "Remark",
    "SpotPaths",
    "SurfacePoint",
    "ValueSurface",
    "breakeven",
    "compare_hedges",
    "credit_hedgers",
    "delta_hedge",
    "hedge_times",
    "risk_neutral_drift",
    "risk_neutral_drifts",
    "simulate_paths",
]

r"""Share price scenarios for hedge simulations.

Before default the share follows a geometric Brownian motion; default arrives with
intensity ``p(S) = p0 (S/S_ref)^α`` and the share then jumps to ``S(1 − η)``, as in
the hedge model of :mod:`cbresearch.pricing.credit`. ``drift`` is the expected total
return of the share **including** the jump, so the pre-default drift is
``drift + p(S)η``:

.. math:: dS/S = (μ + pη)\,dt + σ\,dW - η\,dN .

Under the hedger's risk-neutral measure ``μ = r − q − b``
(:func:`risk_neutral_drift`; with a risk-free curve, ``r`` is the forward rate of
each step, :func:`risk_neutral_drifts`). Each step is exact for the diffusion (log-Euler); the
default probability over a step is ``1 − exp(−p(S_{k−1})Δt)``, with default dated at
the end of the step.

The realised volatility ``σ`` may change from step to step (a volatility regime).
With Heston parameters (``heston``) it is stochastic instead: the variance follows
``dv = κ(θ − v)dt + ξ√v dW_v``, ``d⟨W, W_v⟩ = ρ dt``, simulated with full truncation
Euler as in the Monte Carlo pricer (``v⁺ = max(v, 0)`` in the drift, the diffusion
and the share step), the share step using ``√v⁺`` of the start of the step.

Discrete cash dividends (``dividends``) drop the share by their amount at the end of
the step that contains their ex-date (floored just above 0); ``drift`` then excludes
them. :func:`hedge_times` can put every ex-date on the grid.
"""

import math
from dataclasses import dataclass

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray, IntArray
from cbresearch.core.validation import require_int_at_least, require_non_negative, require_positive
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.dividends import DividendSchedule
from cbresearch.market.heston import HestonParameters
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.credit.default_model import HazardModel, RecoveryBasis


@dataclass(frozen=True, slots=True)
class DefaultScenario:
    """Default process of the simulated issuer (recovery on the face value).

    Parameters
    ----------
    hazard
        ``p0``, annual default intensity at ``S = S_ref``.
    eta
        Relative jump of the share on default, in ``[0, 1]``.
    recovery
        Fraction ``R`` of the face paid on default.
    alpha
        Exponent of ``p(S) = p0 (S/S_ref)^α`` (0: constant intensity).
    reference_spot
        ``S_ref`` (required when ``alpha ≠ 0``).
    """

    hazard: float
    eta: float = 1.0
    recovery: float = 0.4
    alpha: float = 0.0
    reference_spot: float | None = None

    def __post_init__(self) -> None:
        require_non_negative("hazard", self.hazard)
        if not 0.0 <= self.eta <= 1.0:
            raise ValidationError("eta must lie in [0, 1]")
        if not 0.0 <= self.recovery <= 1.0:
            raise ValidationError("recovery must lie in [0, 1]")
        if self.alpha != 0.0 and self.reference_spot is None:
            raise ValidationError("reference_spot is required when alpha != 0")
        if self.reference_spot is not None:
            require_positive("reference_spot", self.reference_spot)

    @classmethod
    def from_model(
        cls, model: HazardModel, bond: ConvertibleBond, market: MarketData
    ) -> "DefaultScenario":
        """Scenario consistent with a hedge-model pricer (face recovery only)."""
        if model.basis is not RecoveryBasis.FACE and model.recovery > 0.0:
            raise ValidationError("only the face recovery basis can be simulated")
        s_ref = model.reference_spot if model.reference_spot is not None else bond.conversion_price
        return cls(model.base_hazard(market), model.eta, model.recovery, model.alpha, s_ref)

    def intensity(self, spots: FloatArray) -> FloatArray:
        """``p(S)`` at the given share prices."""
        if self.alpha == 0.0 or self.reference_spot is None:
            return np.full(np.shape(spots), self.hazard)
        out: FloatArray = self.hazard * (spots / self.reference_spot) ** self.alpha
        return out


@dataclass(frozen=True, slots=True)
class SpotPaths:
    """Simulated share prices on a common time grid.

    ``spots[i, k]`` is the share price of path ``i`` at ``times[k]``, before default.
    ``default_index[i]`` is the step at whose end path ``i`` defaults (−1: no default),
    and ``post_default_spot[i]`` the share price just after default (NaN without one).
    Spots after the default step are not used. ``variances[i, k]`` is the Heston
    variance ``max(v, 0)`` of path ``i`` at ``times[k]`` (``None`` without Heston).
    """

    times: FloatArray
    spots: FloatArray
    default_index: IntArray
    post_default_spot: FloatArray
    variances: FloatArray | None = None

    def realised_vols(self) -> FloatArray:
        """Realised volatility of each path: root mean square of its log returns."""
        r = np.diff(np.log(self.spots), axis=1)
        out: FloatArray = np.sqrt(np.sum(r**2, axis=1) / self.horizon)
        return out

    @property
    def n_paths(self) -> int:
        """Number of paths."""
        return int(self.spots.shape[0])

    @property
    def horizon(self) -> float:
        """Last simulated time."""
        return float(self.times[-1])


def risk_neutral_drift(market: MarketData) -> float:
    """Hedger's risk-neutral expected return of the share, ``r − q − b``."""
    return market.rate - market.equity_yield


def risk_neutral_drifts(market: MarketData, times: FloatArray) -> FloatArray:
    """``r_k − q − b`` over each step of ``times``, ``r_k`` the forward rate."""
    out: FloatArray = market.forward_rates(times) - market.equity_yield
    return out


def hedge_times(
    horizon: float, steps_per_year: int = 252, extra: tuple[float, ...] = ()
) -> FloatArray:
    """Uniform grid ``0, Δt, …, horizon`` with ``Δt`` close to ``1/steps_per_year``.

    ``extra`` adds times in ``(0, horizon)``, such as ex-dividend dates.
    """
    require_positive("horizon", horizon)
    require_int_at_least("steps_per_year", steps_per_year, 1)
    n = max(1, math.ceil(horizon * steps_per_year - 1e-9))
    grid = np.linspace(0.0, horizon, n + 1)
    inner = [x for x in extra if 1e-9 < x < horizon - 1e-9]
    if not inner:
        return grid
    out = np.unique(np.concatenate((grid, inner)))
    keep = np.concatenate(([True], np.diff(out) > 1e-9))
    merged: FloatArray = out[keep]
    merged[-1] = horizon
    return merged


def simulate_paths(
    spot: float,
    times: FloatArray,
    *,
    volatility: float | FloatArray,
    drift: float | FloatArray,
    n_paths: int,
    seed: int | None = None,
    default: DefaultScenario | None = None,
    antithetic: bool = True,
    dividends: DividendSchedule | None = None,
    heston: HestonParameters | None = None,
) -> SpotPaths:
    """Simulate ``n_paths`` share price paths on ``times`` (see the module docstring).

    ``volatility`` is the *realised* volatility of the scenario, which need not equal
    the implied volatility used to price and hedge; like ``drift`` it is a number or
    one value per step (a volatility regime change, :func:`risk_neutral_drifts`). With
    ``antithetic`` the normal draws come in ``±Z`` pairs (``n_paths`` must then be even).
    With ``heston`` the volatility is stochastic and ``volatility`` is not used.
    """
    require_positive("spot", spot)
    require_int_at_least("n_paths", n_paths, 1)
    t = np.asarray(times, dtype=np.float64)
    if len(t) < 2 or abs(t[0]) > 1e-12 or np.any(np.diff(t) <= 0.0):
        raise ValidationError("times must start at 0 and be strictly increasing")
    if antithetic and n_paths % 2:
        raise ValidationError("n_paths must be even with antithetic draws")

    rng = np.random.default_rng(seed)
    n_steps = len(t) - 1
    half = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal((half, n_steps))
    if antithetic:
        z = np.concatenate((z, -z))
    u = rng.random((n_paths, n_steps)) if default is not None else None
    zv = None
    if heston is not None:
        zp = rng.standard_normal((half, n_steps))
        if antithetic:
            zp = np.concatenate((zp, -zp))
        zv = heston.rho * z + math.sqrt(1.0 - heston.rho**2) * zp

    dt = np.diff(t)
    drifts = np.broadcast_to(np.asarray(drift, dtype=np.float64), (n_steps,))
    vols = np.broadcast_to(np.asarray(volatility, dtype=np.float64), (n_steps,))
    if not np.all(vols > 0.0):
        raise ValidationError("volatility must be > 0")
    spots = np.empty((n_paths, n_steps + 1))
    spots[:, 0] = spot
    default_index = np.full(n_paths, -1, dtype=np.int64)
    post = np.full(n_paths, np.nan)
    alive = np.ones(n_paths, dtype=bool)
    variances = None
    var = np.zeros(n_paths)
    if heston is not None:
        variances = np.empty((n_paths, n_steps + 1))
        var = np.full(n_paths, heston.v0)
        variances[:, 0] = var
    for k in range(n_steps):
        s = spots[:, k]
        p = default.intensity(s) if default is not None else np.zeros(n_paths)
        eta = default.eta if default is not None else 0.0
        mu = drifts[k] + p * eta
        vol: float | FloatArray = vols[k]
        if heston is not None and zv is not None:
            vp = np.maximum(var, 0.0)
            vol = np.sqrt(vp)
            var = var + heston.kappa * (heston.theta - vp) * dt[k]
            var = var + heston.xi * np.sqrt(vp * dt[k]) * zv[:, k]
        spots[:, k + 1] = s * np.exp((mu - 0.5 * vol**2) * dt[k] + vol * math.sqrt(dt[k]) * z[:, k])
        if variances is not None:
            variances[:, k + 1] = np.maximum(var, 0.0)
        if dividends is not None:
            paid = sum(dividends.within(float(t[k]), float(t[k + 1])).amounts)
            if paid > 0.0:
                spots[:, k + 1] = np.maximum(spots[:, k + 1] - paid, 1e-12 * spots[:, k + 1])
        if u is not None and default is not None:
            hit = alive & (u[:, k] < -np.expm1(-p * dt[k]))
            default_index[hit] = k + 1
            post[hit] = spots[hit, k + 1] * (1.0 - default.eta)
            alive &= ~hit
    return SpotPaths(t, spots, default_index, post, variances)

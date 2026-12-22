"""Greeks of convertible bonds.

Units
-----
All Greeks refer to the **dirty price of one bond**:

=============== ========================================== ==========================
Greek           Definition                                 Unit
=============== ========================================== ==========================
``delta``       ∂V/∂S                                      per unit of share price
``gamma``       ∂²V/∂S²                                    per unit of share price²
``vega``        ∂V/∂σ · 0.01                               per 1 volatility point
``theta``       ∂V/∂t / 365 (calendar time passing)        per calendar day
``rho``         ∂V/∂r · 1e-4 (``r_c`` held fixed)          per 1 basis point
``credit_rho``  ∂V/∂r_c · 1e-4                             per 1 basis point
=============== ========================================== ==========================

Engines
-------
:func:`bump_greeks`
    Generic central bump-and-reprice for any pricer. Smooth for closed forms;
    noisy for trees, whose node positions move with the bumped inputs.
:func:`tree_greeks`
    Pelsser–Vorst: the tree starts two steps before ``t = 0`` so that Delta,
    Gamma and Theta come from nodes of a single tree. Vega and the rhos are
    central bumps with the same number of steps.
:func:`pde_greeks`
    Delta and Gamma from the grid at ``t = 0``
    (``Δ = V_x/S``, ``Γ = (V_xx − V_x)/S²``), Theta from the first two time
    levels of the same solution. Vega and rhos by repricing on the **same
    spatial grid**, which removes the noise a re-built grid would add. (Theta by
    re-pricing a contract rolled by one day is avoided: the rolled contract gets a
    different time grid, whose discretisation noise exceeds a one-day Theta.)
:func:`heston_greeks`
    Bump-and-reprice under Heston (``MarketData.heston``), with the Vega split
    into short (``√v0``) and long (``√θ``) volatility, the sensitivities to the
    correlation ``ρ`` and the vol of vol ``ξ``, and the minimum-variance Delta
    (:class:`HestonGreeks`).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol

from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData

VOL_POINT = 0.01
BASIS_POINT = 1e-4
CALENDAR_DAY = 1.0 / 365.0


@dataclass(frozen=True, slots=True)
class HestonGreeks:
    r"""Sensitivities to the Heston parameters (:func:`heston_greeks`).

    ``vega_v0 + vega_theta`` is the parallel Vega of :class:`Greeks`.

    ``delta_mv`` is the minimum-variance Delta (Bakshi, Cao and Chen 1997): the
    share and the variance move together, ``E[dv | dS] = ρξ dS/S``, so the hedge
    that minimises the variance of the hedged book over ``dt`` is

    .. math:: Δ_{MV} = \frac{∂V}{∂S} + \frac{ρξ}{S}\frac{∂V}{∂v_0}.

    With ``ρ < 0`` and a positive Vega it is below the model Delta.
    """

    vega_v0: float
    """∂V/∂√v0 · 0.01: short-term volatility, per volatility point."""
    vega_theta: float
    """∂V/∂√θ · 0.01: long-run volatility, per volatility point."""
    correlation: float
    """∂V/∂ρ · 0.01: per +0.01 of correlation."""
    vol_of_vol: float
    """∂V/∂ξ · 0.01: per +0.01 of vol of vol."""
    delta_mv: float
    """Minimum-variance Delta, per unit of share price."""


@dataclass(frozen=True, slots=True)
class Greeks:
    """Sensitivities of a convertible bond price (units in the module docstring)."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    credit_rho: float
    heston: HestonGreeks | None = None
    """Heston sensitivities (:func:`heston_greeks` only)."""


class _Prices(Protocol):
    def price(self, bond: ConvertibleBond, market: MarketData) -> "_HasPrice": ...


class _HasPrice(Protocol):
    @property
    def price(self) -> float: ...


@dataclass(frozen=True, slots=True)
class BumpSizes:
    """Bump sizes of :func:`bump_greeks` (absolute, except ``spot`` which is relative).

    ``correlation`` and ``vol_of_vol`` are the bumps of ``ρ`` and ``ξ`` in
    :func:`heston_greeks`, where ``vol`` moves ``√v0`` and ``√θ``.
    """

    spot: float = 0.01
    vol: float = 0.01
    rate: float = 1e-4
    credit: float = 1e-4
    days: int = 1
    correlation: float = 0.05
    vol_of_vol: float = 0.05


type PriceFn = Callable[[ConvertibleBond, MarketData], float]


def _central(f_up: float, f_dn: float, h: float) -> float:
    return (f_up - f_dn) / (2.0 * h)


def _theta(
    price_fn: PriceFn, bond: ConvertibleBond, market: MarketData, v0: float, days: int
) -> float:
    dt = days * CALENDAR_DAY
    return (price_fn(bond.rolled(dt), market) - v0) / days


def _rhos(
    price_fn: PriceFn, bond: ConvertibleBond, market: MarketData, h: BumpSizes, v0: float
) -> tuple[float, float]:
    """Return ``(rho, credit_rho)`` in reporting units.

    The credit bump falls back to one-sided (forward) when the pricer refuses the
    bumped-down spread: the hazard-rate models reject a negative spread.
    """
    rho = _central(
        price_fn(bond, market.bumped(rate=h.rate)),
        price_fn(bond, market.bumped(rate=-h.rate)),
        h.rate,
    )
    up = price_fn(bond, market.bumped(credit_spread=h.credit))
    try:
        dn = price_fn(bond, market.bumped(credit_spread=-h.credit))
    except ValidationError:
        if market.credit_spread >= h.credit:
            raise
        credit = (up - v0) / h.credit
    else:
        credit = _central(up, dn, h.credit)
    return rho * BASIS_POINT, credit * BASIS_POINT


def _sensitivities(
    price_fn: PriceFn, bond: ConvertibleBond, market: MarketData, h: BumpSizes, v0: float
) -> tuple[float, float, float]:
    """Return ``(vega, rho, credit_rho)`` in reporting units."""
    vega = _central(
        price_fn(bond, market.bumped(volatility=h.vol)),
        price_fn(bond, market.bumped(volatility=-h.vol)),
        h.vol,
    )
    return vega * VOL_POINT, *_rhos(price_fn, bond, market, h, v0)


def _frozen(pricer: _Prices, bond: ConvertibleBond, market: MarketData) -> _Prices:
    """Return the pricer with its exercise rule fitted once on ``market``, if it has one.

    The Monte Carlo pricer re-estimates its exercise rule on every bumped market;
    freezing it removes that noise from the finite differences.
    """
    freeze = getattr(pricer, "with_frozen_rule", None)
    return pricer if freeze is None else freeze(bond, market)


def bump_greeks(
    pricer: _Prices, bond: ConvertibleBond, market: MarketData, sizes: BumpSizes | None = None
) -> Greeks:
    """Central finite-difference Greeks of any pricer.

    A Monte Carlo pricer keeps the exercise rule fitted on ``market`` for every
    bump (:meth:`~cbresearch.pricing.monte_carlo.MonteCarloPricer.with_frozen_rule`).
    """
    h = sizes or BumpSizes()
    pricer = _frozen(pricer, bond, market)

    def price_fn(b: ConvertibleBond, m: MarketData) -> float:
        return float(pricer.price(b, m).price)

    v0 = price_fn(bond, market)
    ds = h.spot * market.spot
    up = price_fn(bond, market.bumped(spot=ds))
    dn = price_fn(bond, market.bumped(spot=-ds))
    vega, rho, credit = _sensitivities(price_fn, bond, market, h, v0)
    return Greeks(
        delta=_central(up, dn, ds),
        gamma=(up - 2.0 * v0 + dn) / ds**2,
        vega=vega,
        theta=_theta(price_fn, bond, market, v0, h.days),
        rho=rho,
        credit_rho=credit,
    )


def heston_greeks(
    pricer: _Prices, bond: ConvertibleBond, market: MarketData, sizes: BumpSizes | None = None
) -> Greeks:
    """Central bump Greeks under Heston, with :class:`HestonGreeks` attached.

    The pricer must use ``market.heston`` (the Monte Carlo pricer); with a fixed
    seed every bump reuses the same draws, and the exercise rule fitted on
    ``market`` is kept for every bump. The parallel Vega is
    ``vega_v0 + vega_theta`` (one fewer pair of prices than a separate bump). Each
    bump is capped at half the distance to the edge of its parameter's range.
    Costs 15 prices against 9 for :func:`bump_greeks`.
    """
    hes = market.heston
    if hes is None:
        raise ValidationError("heston_greeks needs MarketData.heston")
    h = sizes or BumpSizes()
    pricer = _frozen(pricer, bond, market)

    def price_fn(b: ConvertibleBond, m: MarketData) -> float:
        return float(pricer.price(b, m).price)

    def sens(field: str, size: float) -> float:
        """Central difference in one Heston parameter, per 0.01 of it."""
        up = replace(market, heston=hes.bumped(**{field: size}))
        dn = replace(market, heston=hes.bumped(**{field: -size}))
        return _central(price_fn(bond, up), price_fn(bond, dn), size) * VOL_POINT

    vol0, vol_lt = math.sqrt(hes.v0), math.sqrt(hes.theta)
    vega_v0 = sens("sqrt_v0", min(h.vol, 0.5 * vol0))
    vega_theta = sens("sqrt_theta", min(h.vol, 0.5 * vol_lt))
    correlation = sens("rho", min(h.correlation, 0.5 * (1.0 - abs(hes.rho))))
    vol_of_vol = sens("xi", min(h.vol_of_vol, 0.5 * hes.xi))

    v0 = price_fn(bond, market)
    ds = h.spot * market.spot
    up = price_fn(bond, market.bumped(spot=ds))
    dn = price_fn(bond, market.bumped(spot=-ds))
    delta = _central(up, dn, ds)
    rho, credit = _rhos(price_fn, bond, market, h, v0)
    dv_dvar = vega_v0 / VOL_POINT / (2.0 * vol0)  # ∂V/∂v0 = ∂V/∂√v0 / (2√v0)
    detail = HestonGreeks(
        vega_v0=vega_v0,
        vega_theta=vega_theta,
        correlation=correlation,
        vol_of_vol=vol_of_vol,
        delta_mv=delta + hes.rho * hes.xi / market.spot * dv_dvar,
    )
    return Greeks(
        delta=delta,
        gamma=(up - 2.0 * v0 + dn) / ds**2,
        vega=vega_v0 + vega_theta,
        theta=_theta(price_fn, bond, market, v0, h.days),
        rho=rho,
        credit_rho=credit,
        heston=detail,
    )


def three_point_derivatives(
    s: tuple[float, float, float], v: tuple[float, float, float]
) -> tuple[float, float]:
    """First and second derivatives at ``s[1]`` from three points (non-uniform spacing)."""
    h_dn, h_up = s[1] - s[0], s[2] - s[1]
    slope_dn = (v[1] - v[0]) / h_dn
    slope_up = (v[2] - v[1]) / h_up
    first = (slope_up * h_dn + slope_dn * h_up) / (h_dn + h_up)
    second = 2.0 * (slope_up - slope_dn) / (h_dn + h_up)
    return first, second


def tree_greeks(
    bond: ConvertibleBond,
    market: MarketData,
    *,
    kind: str = "trinomial",
    discounting: str = "tf",
    n_steps: int = 1000,
    smoothing: bool = True,
    call_treatment: str = "equity",
    sizes: BumpSizes | None = None,
) -> Greeks:
    """Pelsser–Vorst Delta, Gamma, Theta and bumped Vega/Rho on a lattice."""
    from cbresearch.pricing.policy import CallTreatment
    from cbresearch.pricing.trees.engine import LatticeKind, solve_lattice_extended
    from cbresearch.pricing.trees.lattice import Discounting, LatticeSolution

    h = sizes or BumpSizes()
    k, d = LatticeKind(kind), Discounting(discounting)

    def solve(b: ConvertibleBond, m: MarketData) -> LatticeSolution:
        return solve_lattice_extended(
            b,
            m,
            kind=k,
            n_steps=n_steps,
            discounting=d,
            smoothing=smoothing,
            call_treatment=CallTreatment(call_treatment),
        )

    def price_fn(b: ConvertibleBond, m: MarketData) -> float:
        lvl = solve(b, m).levels[2]
        return float(lvl.value[len(lvl.value) // 2])

    sol = solve(bond, market)
    root, lvl2 = sol.levels[0], sol.levels[2]
    mid = len(lvl2.value) // 2
    s3 = (float(lvl2.spots[mid - 1]), float(lvl2.spots[mid]), float(lvl2.spots[mid + 1]))
    v3 = (float(lvl2.value[mid - 1]), float(lvl2.value[mid]), float(lvl2.value[mid + 1]))
    delta, gamma = three_point_derivatives(s3, v3)
    theta_year = (v3[1] - float(root.value[0])) / (lvl2.time - root.time)
    vega, rho, credit = _sensitivities(price_fn, bond, market, h, v3[1])
    return Greeks(delta, gamma, vega, theta_year * CALENDAR_DAY, rho, credit)


def pde_greeks(
    bond: ConvertibleBond,
    market: MarketData,
    pricer: "object | None" = None,
    sizes: BumpSizes | None = None,
) -> Greeks:
    """Grid Delta/Gamma and frozen-grid Vega, Rho, credit Rho and Theta for a PDE pricer.

    ``pricer`` is a :class:`~cbresearch.pricing.tsiveriotis_fernandes.TFPDEPricer`
    (the default) or a :class:`~cbresearch.pricing.credit.HazardPDEPricer`. For the
    hazard model, ``credit_rho`` moves the hazard rate implied from the spread,
    ``p0 = r_c/(1 − R)``; it is 0 when the model fixes ``p0``.
    """
    from cbresearch.pricing.credit.hazard_pde import HazardPDEPricer
    from cbresearch.pricing.tsiveriotis_fernandes.tf_pde import TFPDEPricer

    p: TFPDEPricer | HazardPDEPricer = (
        pricer if isinstance(pricer, TFPDEPricer | HazardPDEPricer) else TFPDEPricer()
    )
    h = sizes or BumpSizes()
    grid = p.build_grid(bond, market)

    def price_fn(b: ConvertibleBond, m: MarketData) -> float:
        return p.solve(b, m, grid).price

    sol = p.solve(bond, market, grid)
    j = grid.spot_index
    v, x = sol.value, grid.x
    vx = (v[j + 1] - v[j - 1]) / (x[j + 1] - x[j - 1])
    vxx = (v[j + 1] - 2.0 * v[j] + v[j - 1]) / grid.dx**2
    S = market.spot
    vega, rho, credit = _sensitivities(price_fn, bond, market, h, float(sol.price))
    return Greeks(
        delta=float(vx / S),
        gamma=float((vxx - vx) / S**2),
        vega=vega,
        theta=float(
            (sol.value_next[j] - sol.value[j]) / (sol.times[1] - sol.times[0]) * CALENDAR_DAY
        ),
        rho=rho,
        credit_rho=credit,
    )


__all__ = [
    "BASIS_POINT",
    "CALENDAR_DAY",
    "VOL_POINT",
    "BumpSizes",
    "Greeks",
    "HestonGreeks",
    "bump_greeks",
    "heston_greeks",
    "pde_greeks",
    "three_point_derivatives",
    "tree_greeks",
]

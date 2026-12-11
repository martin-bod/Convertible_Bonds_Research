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
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData

VOL_POINT = 0.01
BASIS_POINT = 1e-4
CALENDAR_DAY = 1.0 / 365.0


@dataclass(frozen=True, slots=True)
class Greeks:
    """Sensitivities of a convertible bond price (units in the module docstring)."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    credit_rho: float


class _Prices(Protocol):
    def price(self, bond: ConvertibleBond, market: MarketData) -> "_HasPrice": ...


class _HasPrice(Protocol):
    @property
    def price(self) -> float: ...


@dataclass(frozen=True, slots=True)
class BumpSizes:
    """Bump sizes of :func:`bump_greeks` (absolute, except ``spot`` which is relative)."""

    spot: float = 0.01
    vol: float = 0.01
    rate: float = 1e-4
    credit: float = 1e-4
    days: int = 1


type PriceFn = Callable[[ConvertibleBond, MarketData], float]


def _central(f_up: float, f_dn: float, h: float) -> float:
    return (f_up - f_dn) / (2.0 * h)


def _theta(
    price_fn: PriceFn, bond: ConvertibleBond, market: MarketData, v0: float, days: int
) -> float:
    dt = days * CALENDAR_DAY
    return (price_fn(bond.rolled(dt), market) - v0) / days


def _sensitivities(
    price_fn: PriceFn, bond: ConvertibleBond, market: MarketData, h: BumpSizes
) -> tuple[float, float, float]:
    """Return ``(vega, rho, credit_rho)`` in reporting units."""
    vega = _central(
        price_fn(bond, market.bumped(volatility=h.vol)),
        price_fn(bond, market.bumped(volatility=-h.vol)),
        h.vol,
    )
    rho = _central(
        price_fn(bond, market.bumped(rate=h.rate)),
        price_fn(bond, market.bumped(rate=-h.rate)),
        h.rate,
    )
    credit = _central(
        price_fn(bond, market.bumped(credit_spread=h.credit)),
        price_fn(bond, market.bumped(credit_spread=-h.credit)),
        h.credit,
    )
    return vega * VOL_POINT, rho * BASIS_POINT, credit * BASIS_POINT


def bump_greeks(
    pricer: _Prices, bond: ConvertibleBond, market: MarketData, sizes: BumpSizes | None = None
) -> Greeks:
    """Central finite-difference Greeks of any pricer."""
    h = sizes or BumpSizes()

    def price_fn(b: ConvertibleBond, m: MarketData) -> float:
        return float(pricer.price(b, m).price)

    v0 = price_fn(bond, market)
    ds = h.spot * market.spot
    up = price_fn(bond, market.bumped(spot=ds))
    dn = price_fn(bond, market.bumped(spot=-ds))
    vega, rho, credit = _sensitivities(price_fn, bond, market, h)
    return Greeks(
        delta=_central(up, dn, ds),
        gamma=(up - 2.0 * v0 + dn) / ds**2,
        vega=vega,
        theta=_theta(price_fn, bond, market, v0, h.days),
        rho=rho,
        credit_rho=credit,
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
    vega, rho, credit = _sensitivities(price_fn, bond, market, h)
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
    vega, rho, credit = _sensitivities(price_fn, bond, market, h)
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
    "bump_greeks",
    "pde_greeks",
    "three_point_derivatives",
    "tree_greeks",
]

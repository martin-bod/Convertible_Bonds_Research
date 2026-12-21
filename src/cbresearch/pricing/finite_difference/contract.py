r"""Contract-dependent pieces shared by the finite-difference pricers.

* :func:`build_contract_grid`: log-space grid covering ``S0`` and every exercise level;
* :func:`cell_averaged_maturity_values`: maturity payoff averaged over each grid cell;
* :func:`exercise_obstacles`: lower and upper obstacles of the total value at one
  time level, for linear complementarity solves.
"""

import math

import numpy as np

from cbresearch.core.types import FloatArray
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.finite_difference.grid import LogSpaceGrid
from cbresearch.pricing.time_grid import ContractTerms


def relevant_levels(bond: ConvertibleBond) -> list[float]:
    """Share prices where the payoff or an exercise right has a kink or a jump."""
    kappa = bond.conversion_ratio
    levels = [bond.maturity_conversion_strike]
    for p in bond.calls.periods:
        levels.append(p.price / kappa)
        if p.trigger is not None:
            levels.append(p.trigger * bond.conversion_price)
    levels += [p.price / kappa for p in bond.puts.periods]
    if bond.contingent_conversion is not None:
        levels.append(bond.contingent_conversion.trigger * bond.conversion_price)
    return [lv for lv in levels if lv > 0.0]


def build_contract_grid(
    bond: ConvertibleBond, market: MarketData, n_space: int, width: float
) -> LogSpaceGrid:
    """Uniform grid in ``ln S`` over ``ln S0 ± width·σ√T``, extended to every level.

    The base resolution is kept: ``n_space`` nodes over the base width.
    """
    hw = width * market.volatility * math.sqrt(bond.maturity)
    x0 = math.log(market.spot)
    logs = [math.log(lv) for lv in relevant_levels(bond)]
    x_min = min(x0, *logs) - hw
    x_max = max(x0, *logs) + hw
    n_nodes = max(5, round(n_space * (x_max - x_min) / (2.0 * hw)))
    return LogSpaceGrid.build(market.spot, n_nodes, x_min, x_max)


def cell_averaged_maturity_values(
    grid: LogSpaceGrid, bond: ConvertibleBond, terms: ContractTerms
) -> tuple[FloatArray, FloatArray] | None:
    r"""Maturity values ``(V, C)`` averaged over the cells ``[x_j ± Δx/2]``.

    With ``k = ln K`` (conversion strike) and ``f_j`` the fraction of cell ``j``
    above ``k``:

    .. math::

        C_j = R_c (1 - f_j) + c_{conv} f_j, \qquad
        E_j = \frac{\kappa}{Δx} \int_{\max(k, x_j - Δx/2)}^{x_j + Δx/2} e^x \, dx,

    and ``V = C + E``. Returns ``None`` when a call or put is active at maturity or
    conversion is not allowed or contingent there (the plain nodal values are then
    used).
    """
    N = terms.n_steps
    if (
        not terms.can_convert[N]
        or terms.conversion_trigger[N] > 0.0
        or np.isfinite(terms.call_price[N])
        or np.isfinite(terms.put_price[N])
    ):
        return None
    redeem = bond.redemption_amount + float(terms.coupon[N])
    conv_cash = float(terms.accrued[N]) if bond.accrued_on_conversion else 0.0
    strike = (redeem - conv_cash) / bond.conversion_ratio
    if strike <= 0.0:
        return None
    k = math.log(strike)
    h = grid.dx
    lo, hi = grid.x - 0.5 * h, grid.x + 0.5 * h
    frac = np.clip((hi - k) / h, 0.0, 1.0)
    cash = redeem * (1.0 - frac) + conv_cash * frac
    start = np.minimum(np.maximum(k, lo), hi)
    equity = bond.conversion_ratio * (np.exp(hi) - np.exp(start)) / h
    return cash + equity, cash


def dividend_amounts(times: FloatArray, market: MarketData, maturity: float) -> FloatArray:
    """Cash dividend going ex at each time node (0 where none), ex-dates in ``(0, T)``.

    The ex-dates must lie on the grid (see
    :func:`~cbresearch.pricing.time_grid.event_aligned_times` with ``extra``).
    """
    out = np.zeros(len(times))
    for d in market.dividends_before(maturity).dividends:
        k = int(np.argmin(np.abs(times - d.time)))
        if abs(times[k] - d.time) > 1e-9:
            raise ValueError(f"ex-dividend time {d.time} is not on the time grid")
        out[k] += d.amount
    return out


def conversion_cash(bond: ConvertibleBond, terms: ContractTerms, n: int) -> float:
    """Cash paid with the shares on conversion at time level ``n``."""
    return float(terms.accrued[n]) if bond.accrued_on_conversion else 0.0


def exercise_obstacles(
    bond: ConvertibleBond, terms: ContractTerms, n: int, spots: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Lower and upper obstacles of the total value at time level ``n``.

    ``floor = max(conversion value, put price)`` and, where the issuer may call,
    ``cap = max(call price, conversion value on call)``; ``∓inf`` where no right
    applies. Under contingent conversion the floor holds only above the trigger; the
    conversion value on call includes the make-whole shares.
    """
    cash = conversion_cash(bond, terms, n)
    conv = bond.conversion_ratio * spots + cash
    conv_call = bond.call_conversion_ratio(float(terms.times[n]), spots) * spots + cash
    floor = np.full(spots.shape, -np.inf)
    if terms.can_convert[n]:
        floor = np.where(spots >= terms.conversion_trigger[n], conv, -np.inf)
    if np.isfinite(terms.put_price[n]):
        floor = np.maximum(floor, terms.put_price[n])
    cap = np.full(spots.shape, np.inf)
    if np.isfinite(terms.call_price[n]):
        level = np.full(spots.shape, terms.call_price[n])
        if terms.can_convert[n]:
            level = np.maximum(level, conv_call)
        cap = np.where(terms.call_trigger[n] <= spots, level, np.inf)
    return floor, cap

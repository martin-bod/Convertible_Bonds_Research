r"""Market inputs implied by a convertible's market price.

One input of :class:`~cbresearch.market.MarketData` is solved (Brent's method) so
that the model price matches an observed price, the others held fixed:

* :func:`implied_volatility` — the volatility priced into the bond;
* :func:`implied_credit_spread` — the credit spread ``r_c``;
* :func:`implied_hazard` — the hazard rate ``p0`` of the AFV hedge model, for given
  ``η``, ``R`` and ``α`` (the spread input is then ignored).

Prices are **clean** by default (as quoted), dirty with ``clean=False``. A solver
returns ``None`` when the price is out of the model's reach over its bracket (for
example a price below the bond floor for the implied volatility): the bracket
values are part of the answer, so no exception is raised.
"""

from collections.abc import Callable
from dataclasses import replace
from typing import Literal, Protocol

from scipy.optimize import brentq

from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.credit.default_model import HazardModel
from cbresearch.pricing.credit.hazard_pde import HazardPDEPricer

MarketField = Literal["volatility", "credit_spread", "borrow_cost", "rate"]

VOL_BRACKET = (0.01, 2.0)
SPREAD_BRACKET = (0.0, 0.30)
HAZARD_BRACKET = (0.0, 0.50)


class _Pricer(Protocol):
    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult: ...


def solve_bracket(
    f: Callable[[float], float], lo: float, hi: float, xtol: float = 1e-7
) -> float | None:
    """Root of ``f`` in ``[lo, hi]``, or ``None`` when ``f`` keeps the same sign."""
    f_lo, f_hi = f(lo), f(hi)
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    if f_lo * f_hi > 0.0:
        return None
    return float(brentq(f, lo, hi, xtol=xtol))


def _quoted(result: PricingResult, clean: bool) -> float:
    return result.clean_price if clean else result.price


def implied_input(
    pricer: _Pricer,
    bond: ConvertibleBond,
    market: MarketData,
    price: float,
    field: MarketField,
    bracket: tuple[float, float],
    *,
    clean: bool = True,
) -> float | None:
    """Value of ``market.<field>`` at which ``pricer`` returns ``price``."""

    def gap(x: float) -> float:
        bumped = market.bumped(**{field: x - getattr(market, field)})
        return _quoted(pricer.price(bond, bumped), clean) - price

    return solve_bracket(gap, *bracket)


def implied_volatility(
    pricer: _Pricer,
    bond: ConvertibleBond,
    market: MarketData,
    price: float,
    *,
    clean: bool = True,
    bracket: tuple[float, float] = VOL_BRACKET,
) -> float | None:
    """Volatility at which the model price equals ``price``."""
    return implied_input(pricer, bond, market, price, "volatility", bracket, clean=clean)


def implied_credit_spread(
    pricer: _Pricer,
    bond: ConvertibleBond,
    market: MarketData,
    price: float,
    *,
    clean: bool = True,
    bracket: tuple[float, float] = SPREAD_BRACKET,
) -> float | None:
    """Credit spread at which the model price equals ``price``."""
    return implied_input(pricer, bond, market, price, "credit_spread", bracket, clean=clean)


def implied_hazard(
    pricer: HazardPDEPricer,
    bond: ConvertibleBond,
    market: MarketData,
    price: float,
    *,
    clean: bool = True,
    bracket: tuple[float, float] = HAZARD_BRACKET,
) -> float | None:
    """Hazard rate ``p0`` of the hedge model at which its price equals ``price``.

    ``η``, ``R``, the recovery basis and ``α`` are those of ``pricer.model``.
    """

    def gap(p: float) -> float:
        model: HazardModel = replace(pricer.model, hazard=p)
        return _quoted(replace(pricer, model=model).price(bond, market), clean) - price

    return solve_bracket(gap, *bracket)


__all__ = [
    "HAZARD_BRACKET",
    "SPREAD_BRACKET",
    "VOL_BRACKET",
    "MarketField",
    "implied_credit_spread",
    "implied_hazard",
    "implied_input",
    "implied_volatility",
    "solve_bracket",
]

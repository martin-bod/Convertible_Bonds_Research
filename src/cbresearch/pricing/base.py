"""Common pricer interface and result object."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.market_data import MarketData

_DECOMPOSITION_TOL = 1e-9


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Price of a convertible bond and its decomposition.

    Three quantities are kept strictly apart:

    * ``bond_floor`` — PV at ``r + r_c`` of **all** contractual cash flows, assuming
      conversion never happens. A reference level, **not** a component of the price.
    * ``cash_component`` (TF models only) — PV at ``r + r_c`` of the cash actually
      received under the optimal policy.
    * ``equity_component`` (TF models only) — PV at ``r`` of the shares received on
      conversion. ``price == cash_component + equity_component``.

    ``option_value`` is used by the Black–Scholes approximation, where
    ``price == bond_floor + option_value``.

    All amounts are **dirty**, in the bond's currency per bond.
    """

    price: float
    model: str
    bond_floor: float
    parity: float
    accrued_interest: float
    cash_component: float | None = None
    equity_component: float | None = None
    option_value: float | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.cash_component is None) != (self.equity_component is None):
            raise ValueError("cash_component and equity_component go together")
        if self.cash_component is not None and self.equity_component is not None:
            total = self.cash_component + self.equity_component
            if not math.isclose(total, self.price, rel_tol=_DECOMPOSITION_TOL, abs_tol=1e-12):
                raise ValueError(f"price {self.price} != cash + equity {total}")

    @property
    def clean_price(self) -> float:
        """Dirty price minus accrued interest at the valuation date."""
        return self.price - self.accrued_interest

    @property
    def conversion_premium(self) -> float:
        """Premium over parity, ``price / parity − 1``."""
        return self.price / self.parity - 1.0

    @property
    def investment_premium(self) -> float:
        """Premium over the bond floor, ``price / bond_floor − 1``."""
        return self.price / self.bond_floor - 1.0


class Pricer(Protocol):
    """A pricing model."""

    @property
    def name(self) -> str:
        """Short model identifier, recorded in :attr:`PricingResult.model`."""
        ...

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Price ``bond`` in ``market``."""
        ...

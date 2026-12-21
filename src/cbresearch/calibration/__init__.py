"""Calibration of the market inputs: volatility surface, equity carry, implied values.

* :mod:`~cbresearch.calibration.vanilla` — American (CRR) and European vanilla
  prices and implied volatilities;
* :mod:`~cbresearch.calibration.carry` — equity yield ``q + b`` and borrow cost from
  put-call parity;
* :mod:`~cbresearch.calibration.vol_surface` — implied volatility surface and the
  volatility of a convertible (conversion price, bond horizon);
* :mod:`~cbresearch.calibration.local_vol` — Dupire local volatility from the
  implied surface;
* :mod:`~cbresearch.calibration.implied` — volatility, credit spread or hazard rate
  implied by a convertible's market price.
"""

from cbresearch.calibration.carry import (
    ImpliedCarry,
    american_parity_yield,
    european_parity_yield,
    implied_carry,
)
from cbresearch.calibration.implied import (
    implied_credit_spread,
    implied_hazard,
    implied_input,
    implied_volatility,
    solve_bracket,
)
from cbresearch.calibration.local_vol import SmoothSurface, dupire_local_vol
from cbresearch.calibration.vanilla import american_price, european_price, implied_vol, option_price
from cbresearch.calibration.vol_surface import (
    VolSlice,
    VolSurface,
    convertible_horizon,
    convertible_volatility,
)

__all__ = [
    "ImpliedCarry",
    "SmoothSurface",
    "VolSlice",
    "VolSurface",
    "american_parity_yield",
    "american_price",
    "convertible_horizon",
    "convertible_volatility",
    "dupire_local_vol",
    "european_parity_yield",
    "european_price",
    "implied_carry",
    "implied_credit_spread",
    "implied_hazard",
    "implied_input",
    "implied_vol",
    "implied_volatility",
    "option_price",
    "solve_bracket",
]

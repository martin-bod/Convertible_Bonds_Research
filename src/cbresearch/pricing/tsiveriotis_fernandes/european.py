r"""Closed form of the Tsiveriotis–Fernandes model with conversion only at maturity.

When the bond has no call, no put and can only be converted at ``T``, the TF
backward induction can be solved in closed form. With
``K = (R + c_N − c_conv)/κ`` (see
:attr:`~cbresearch.instruments.convertible.ConvertibleBond.maturity_conversion_strike`):

* **Equity component** — the shares, received iff ``S_T > K``, discounted at ``r``:

  .. math:: E = \kappa\, S e^{-qT} N(d_1)

* **Cash component** — every cash flow, discounted at ``r + r_c``: coupons before
  ``T`` (always received), the cash paid with the shares on conversion ``c_conv``
  (always received), and the remaining redemption cash, received iff ``S_T ≤ K``:

  .. math::

      C = \sum_{t_i < T} c_i e^{-(r+r_c) t_i}
          + c_{conv} e^{-(r+r_c)T} + \kappa K e^{-(r+r_c)T} N(-d_2)

``d1`` and ``d2`` are the Black–Scholes quantities with risk-free rate ``r`` and
dividend yield ``q``. The price is ``V = C + E``.

This formula is the analytic anchor used to validate the TF tree and the TF PDE.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.dividends import escrowed_spot
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.black_scholes.vanilla import d1_d2
from cbresearch.pricing.bond.bond_floor import bond_floor, present_value

_TIME_TOL = 1e-12


@dataclass(frozen=True, slots=True)
class TFEuropeanClosedForm:
    """Exact TF price for a bond convertible only at maturity, without call or put."""

    @property
    def name(self) -> str:
        """Model identifier."""
        return "tf_european_closed_form"

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Return the TF price with its cash/equity decomposition."""
        if not bond.is_european:
            raise ValidationError(
                "TF closed form requires conversion only at maturity and no call or put"
            )
        T = bond.maturity
        # term structures: only the discount factors to the flow dates matter, so the
        # payoff at T uses the zero rates at T and the earlier flows the curves
        flat = market.flattened(T)
        y = flat.risky_rate
        strike = bond.maturity_conversion_strike
        # discrete dividends: escrowed model, the option is written on S − PV(D)
        spot = escrowed_spot(
            market.spot, market.dividends_before(T), market.rate_curve or market.rate, T
        )
        d1, d2 = d1_d2(spot, strike, T, flat.rate, market.equity_yield, market.volatility)
        equity = bond.conversion_ratio * spot * math.exp(-market.equity_yield * T) * ndtr(d1)
        early = [
            (t, c)
            for t, c in zip(bond.coupons.payment_times, bond.coupons.amounts, strict=True)
            if t < T - _TIME_TOL
        ]
        if market.has_term_structure:
            df = market.risky_curve.discount_factor(np.array([t for t, _ in early]))
            cash = float(np.sum(np.array([c for _, c in early]) * df))
        else:
            cash = present_value([t for t, _ in early], [c for _, c in early], y)
        cash += bond.cash_on_maturity_conversion * math.exp(-y * T)
        cash += bond.conversion_ratio * strike * math.exp(-y * T) * ndtr(-d2)
        equity_f, cash_f = float(equity), float(cash)
        return PricingResult(
            price=cash_f + equity_f,
            model=self.name,
            bond_floor=bond_floor(bond, market),
            parity=float(bond.parity(market.spot)),
            accrued_interest=bond.accrued_interest(0.0),
            cash_component=cash_f,
            equity_component=equity_f,
            diagnostics={"strike": strike, "d1": d1, "d2": d2},
        )

r"""Black–Scholes approximation of a convertible bond.

With conversion allowed only at maturity, the maturity payoff decomposes as

.. math::

    \max(\kappa S_T + c_{conv},\; R + c_N) = (R + c_N) + \kappa \max(S_T - K, 0),
    \qquad K = \frac{R + c_N - c_{conv}}{\kappa},

which suggests the classical approximation

.. math::

    V_{BS} = B + \kappa\, C_{BS}(S, K, T; r, q, \sigma),

where ``B`` is the bond floor (discounted at ``r + r_c``) and ``C_BS`` a
Black–Scholes call (discounted at ``r``).

Assumptions and limitations
---------------------------
* Conversion only at maturity: early conversion, calls and puts are ignored.
* The bond is discounted at the risky rate and the option at the risk-free rate.
  This mixture is internally inconsistent: the strike paid on conversion is the
  bond itself, which is credit-risky. The Tsiveriotis–Fernandes European closed
  form (:mod:`cbresearch.pricing.tsiveriotis_fernandes.european`) resolves it, and
  the gap between the two is known exactly:

  .. math::

      V_{TF} - V_{BS} = \kappa K\, N(d_2)\,\left(e^{-rT} - e^{-(r + r_c)T}\right) \ge 0.
"""

from dataclasses import dataclass

from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.market.dividends import escrowed_spot
from cbresearch.market.market_data import MarketData
from cbresearch.pricing.base import PricingResult
from cbresearch.pricing.black_scholes.vanilla import call_greeks, call_price
from cbresearch.pricing.bond.bond_floor import bond_floor, macaulay_duration
from cbresearch.risk.greeks import BASIS_POINT, CALENDAR_DAY, VOL_POINT, Greeks


@dataclass(frozen=True, slots=True)
class BlackScholesApproximation:
    """Bond floor plus κ European calls.

    Discrete dividends use the escrowed model: the call is written on
    ``S − PV(dividends before T)``. With term structures the bond floor is discounted
    on the curves and the call priced with the zero rates at maturity
    (:meth:`MarketData.flattened`).

    Parameters
    ----------
    strict
        If ``True`` (default), refuse bonds with calls or puts, which the
        approximation cannot represent. Early conversion is always ignored.
    """

    strict: bool = True

    @property
    def name(self) -> str:
        """Model identifier."""
        return "black_scholes_approximation"

    def _check(self, bond: ConvertibleBond) -> None:
        if self.strict and (bond.calls.periods or bond.puts.periods):
            raise ValidationError(
                "the Black–Scholes approximation ignores calls and puts; use strict=False"
            )

    def price(self, bond: ConvertibleBond, market: MarketData) -> PricingResult:
        """Return ``B + κ·C_BS``."""
        self._check(bond)
        floor = bond_floor(bond, market)
        market = market.flattened(bond.maturity)
        call = call_price(
            escrowed_spot(
                market.spot, market.dividends_before(bond.maturity), market.rate, bond.maturity
            ),
            bond.maturity_conversion_strike,
            bond.maturity,
            market.rate,
            market.equity_yield,
            market.volatility,
        )
        option = bond.conversion_ratio * call
        return PricingResult(
            price=floor + option,
            model=self.name,
            bond_floor=floor,
            parity=float(bond.parity(market.spot)),
            accrued_interest=bond.accrued_interest(0.0),
            option_value=option,
            diagnostics={"strike": bond.maturity_conversion_strike},
        )

    def greeks(self, bond: ConvertibleBond, market: MarketData) -> Greeks:
        """Analytic Greeks (units of :mod:`cbresearch.risk.greeks`).

        Theta is the instantaneous rate with the payment calendar fixed; the bond
        floor accretes at ``r + r_c`` between coupon dates.
        """
        self._check(bond)
        kappa = bond.conversion_ratio
        floor = bond_floor(bond, market)
        market = market.flattened(bond.maturity)
        g = call_greeks(
            escrowed_spot(
                market.spot, market.dividends_before(bond.maturity), market.rate, bond.maturity
            ),
            bond.maturity_conversion_strike,
            bond.maturity,
            market.rate,
            market.equity_yield,
            market.volatility,
        )
        dfloor_dy = -macaulay_duration(bond, market.risky_rate) * floor
        theta_year = market.risky_rate * floor + kappa * g.theta
        return Greeks(
            delta=kappa * g.delta,
            gamma=kappa * g.gamma,
            vega=kappa * g.vega * VOL_POINT,
            theta=theta_year * CALENDAR_DAY,
            rho=(dfloor_dy + kappa * g.rho) * BASIS_POINT,
            credit_rho=dfloor_dy * BASIS_POINT,
        )

"""Market inputs of the Version 1 models."""

from dataclasses import dataclass, field, replace

from cbresearch.core.validation import require_finite, require_positive
from cbresearch.market.curves import FlatCurve
from cbresearch.market.dividends import DividendSchedule


@dataclass(frozen=True, slots=True)
class MarketData:
    """Flat market environment.

    Parameters
    ----------
    spot
        Share price ``S0``.
    volatility
        Lognormal volatility ``σ`` of the share (annualised, e.g. ``0.25``).
    rate
        Risk-free rate ``r``, continuously compounded.
    dividend_yield
        Continuous dividend yield ``q``.
    credit_spread
        Issuer credit spread ``r_c`` over ``r``, continuously compounded. The risky
        rate ``r + r_c`` discounts the bond floor and the TF cash component.
    borrow_cost
        Annual cost ``b`` of borrowing the share to short it (stock loan fee, net of
        any rebate). The hedger's share drift is ``r − q − b``: the borrow cost acts
        like an extra dividend yield on the share, never on the bond floor.
    dividends
        Discrete cash dividends per share (ex-dates in years), on top of ``q``:
        the PDEs apply the jump ``V(S, t⁻) = V(S − D, t⁺)``, the trees and the
        closed forms the escrowed dividend model (see
        :mod:`cbresearch.market.dividends`). Usually ``q = 0`` when they are given.
    """

    spot: float
    volatility: float
    rate: float
    dividend_yield: float = 0.0
    credit_spread: float = 0.0
    borrow_cost: float = 0.0
    dividends: DividendSchedule = field(default_factory=DividendSchedule)

    def __post_init__(self) -> None:
        require_positive("spot", self.spot)
        require_positive("volatility", self.volatility)
        require_finite("rate", self.rate)
        require_finite("dividend_yield", self.dividend_yield)
        require_finite("credit_spread", self.credit_spread)
        require_finite("borrow_cost", self.borrow_cost)

    @property
    def equity_yield(self) -> float:
        """Yield ``q + b`` paid away by the share in the hedger's drift ``r − q − b``."""
        return self.dividend_yield + self.borrow_cost

    def dividends_before(self, horizon: float) -> DividendSchedule:
        """Discrete dividends going ex in ``(0, horizon)``."""
        return self.dividends.within(0.0, horizon - 1e-9)

    @property
    def risky_rate(self) -> float:
        """Risky discount rate ``r + r_c``."""
        return self.rate + self.credit_spread

    @property
    def risk_free_curve(self) -> FlatCurve:
        """Flat curve at ``r``."""
        return FlatCurve(self.rate)

    @property
    def risky_curve(self) -> FlatCurve:
        """Flat curve at ``r + r_c``."""
        return FlatCurve(self.risky_rate)

    def bumped(
        self,
        *,
        spot: float = 0.0,
        volatility: float = 0.0,
        rate: float = 0.0,
        dividend_yield: float = 0.0,
        credit_spread: float = 0.0,
        borrow_cost: float = 0.0,
    ) -> "MarketData":
        """Return a copy with additive bumps applied to the chosen inputs."""
        return replace(
            self,
            spot=self.spot + spot,
            volatility=self.volatility + volatility,
            rate=self.rate + rate,
            dividend_yield=self.dividend_yield + dividend_yield,
            credit_spread=self.credit_spread + credit_spread,
            borrow_cost=self.borrow_cost + borrow_cost,
        )

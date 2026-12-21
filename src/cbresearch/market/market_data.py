"""Market inputs of the pricers."""

from dataclasses import dataclass, field, replace

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_finite, require_positive
from cbresearch.market.curves import FlatCurve, SpreadedCurve, TermStructure
from cbresearch.market.dividends import DividendSchedule
from cbresearch.market.heston import HestonParameters
from cbresearch.market.local_vol import LocalVolSurface


@dataclass(frozen=True, slots=True)
class MarketData:
    """Market environment: flat rates, or term structures of rates and credit spreads.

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
    rate_curve
        Optional risk-free term structure. When given, the PDEs, trees, Monte Carlo
        and bond floor step through time with its forward rates, and ``rate`` is
        only a summary (its zero rate at the bond maturity, set by
        :meth:`with_curves`) used by the closed-form approximations.
    credit_curve
        Optional term structure of the credit spread (zero spreads over the
        risk-free curve), with the same role for ``credit_spread``.
    local_vol
        Optional local volatility ``σ(S, t)`` (:mod:`cbresearch.market.local_vol`),
        used by the PDEs and Monte Carlo instead of ``volatility``. The trees, the
        closed forms and the hedge scenarios keep the flat ``volatility``.
    heston
        Optional Heston stochastic volatility (:mod:`cbresearch.market.heston`), used by
        Monte Carlo only; every other pricer keeps the flat ``volatility``. Not
        together with ``local_vol``.

    Bumps of ``rate`` and ``credit_spread`` (:meth:`bumped`) shift the curves in
    parallel, so Rho and the credit sensitivity are parallel-shift sensitivities;
    a ``volatility`` bump shifts ``local_vol`` in parallel, and ``√v0`` and ``√θ`` of
    ``heston`` (Vega).
    """

    spot: float
    volatility: float
    rate: float
    dividend_yield: float = 0.0
    credit_spread: float = 0.0
    borrow_cost: float = 0.0
    dividends: DividendSchedule = field(default_factory=DividendSchedule)
    rate_curve: TermStructure | None = None
    credit_curve: TermStructure | None = None
    local_vol: LocalVolSurface | None = None
    heston: HestonParameters | None = None

    def __post_init__(self) -> None:
        require_positive("spot", self.spot)
        require_positive("volatility", self.volatility)
        if self.local_vol is not None and self.heston is not None:
            raise ValidationError("give a local volatility or Heston parameters, not both")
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
    def has_term_structure(self) -> bool:
        """Whether a rate or credit curve is set."""
        return self.rate_curve is not None or self.credit_curve is not None

    @property
    def risk_free_curve(self) -> TermStructure:
        """The risk-free curve (flat at ``r`` without ``rate_curve``)."""
        return self.rate_curve if self.rate_curve is not None else FlatCurve(self.rate)

    @property
    def spread_curve(self) -> TermStructure:
        """The credit spread curve (flat at ``r_c`` without ``credit_curve``)."""
        if self.credit_curve is not None:
            return self.credit_curve
        return FlatCurve(self.credit_spread)

    @property
    def risky_curve(self) -> TermStructure:
        """The risky curve: risk-free curve plus credit spread curve."""
        if not self.has_term_structure:
            return FlatCurve(self.risky_rate)
        return SpreadedCurve(self.risk_free_curve, self.spread_curve)

    def vol_at(self, spots: FloatArray, t: float) -> FloatArray:
        """``σ(S, t)``: the local volatility, or ``volatility`` at every share price."""
        if self.local_vol is None:
            return np.full(np.shape(spots), self.volatility)
        return self.local_vol.vol(spots, t)

    def forward_rates(self, times: FloatArray) -> FloatArray:
        """Risk-free forward rate over each interval of ``times`` (``len − 1`` values).

        Exactly ``r`` everywhere without ``rate_curve``.
        """
        if self.rate_curve is None:
            return np.full(len(times) - 1, self.rate)
        return self.rate_curve.forward_rates(np.asarray(times, dtype=np.float64))

    def forward_spreads(self, times: FloatArray) -> FloatArray:
        """Forward credit spread over each interval of ``times`` (``len − 1`` values)."""
        if self.credit_curve is None:
            return np.full(len(times) - 1, self.credit_spread)
        return self.credit_curve.forward_rates(np.asarray(times, dtype=np.float64))

    def with_curves(
        self,
        rate_curve: TermStructure | None = None,
        credit_curve: TermStructure | None = None,
        *,
        horizon: float,
    ) -> "MarketData":
        """Return a copy with the given curves (``None`` keeps a flat input).

        ``rate`` and ``credit_spread`` become the curves' zero rates at ``horizon``
        (normally the bond maturity).
        """
        out = replace(self, rate_curve=rate_curve, credit_curve=credit_curve)
        if rate_curve is not None:
            out = replace(out, rate=rate_curve.zero_rate(horizon))
        if credit_curve is not None:
            out = replace(out, credit_spread=credit_curve.zero_rate(horizon))
        return out

    def flattened(self, horizon: float) -> "MarketData":
        """Flat equivalent: the curves replaced by their zero rates at ``horizon``.

        Used by the closed-form approximations; with deterministic rates a European
        payoff at ``horizon`` only depends on these zero rates.
        """
        if not self.has_term_structure:
            return self
        return replace(
            self,
            rate=self.risk_free_curve.zero_rate(horizon),
            credit_spread=self.spread_curve.zero_rate(horizon),
            rate_curve=None,
            credit_curve=None,
        )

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
        """Return a copy with additive bumps applied to the chosen inputs.

        Rate and spread bumps also shift ``rate_curve`` and ``credit_curve`` in parallel.
        """
        return replace(
            self,
            spot=self.spot + spot,
            volatility=self.volatility + volatility,
            rate=self.rate + rate,
            dividend_yield=self.dividend_yield + dividend_yield,
            credit_spread=self.credit_spread + credit_spread,
            borrow_cost=self.borrow_cost + borrow_cost,
            rate_curve=(
                self.rate_curve.shifted(rate)
                if self.rate_curve is not None and rate != 0.0
                else self.rate_curve
            ),
            credit_curve=(
                self.credit_curve.shifted(credit_spread)
                if self.credit_curve is not None and credit_spread != 0.0
                else self.credit_curve
            ),
            local_vol=(self.local_vol.shifted(volatility) if self.local_vol is not None else None),
            heston=(self.heston.shifted(volatility) if self.heston is not None else None),
        )

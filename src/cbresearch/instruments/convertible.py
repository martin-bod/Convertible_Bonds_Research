"""Convertible bond contract."""

from dataclasses import dataclass, field, replace

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.core.types import FloatArray
from cbresearch.core.validation import require_positive
from cbresearch.instruments.clauses import ContingentConversion, MakeWholeTable
from cbresearch.instruments.schedule import (
    CallSchedule,
    ConversionWindow,
    CouponSchedule,
    ExercisePeriod,
    PutSchedule,
)

_TIME_TOL = 1e-12


@dataclass(frozen=True, slots=True)
class ConvertibleBond:
    """A convertible bond, described relative to the valuation date ``t = 0``.

    Parameters
    ----------
    maturity
        Time to maturity ``T`` in years.
    conversion_ratio
        Number of shares ``κ`` received per bond on conversion.
    face
        Nominal amount per bond (prices are expressed in the same unit, 100 by default).
    coupons
        Coupon schedule. A coupon paid at ``T`` is the *final coupon*.
    redemption
        Cash paid at maturity if not converted, **excluding** the final coupon.
        Defaults to ``face``.
    calls, puts
        Issuer call and holder put schedules (clean prices).
    conversion
        Conversion window; defaults to the whole life ``[0, T]``.
    accrued_on_conversion
        If ``False`` (market standard, default) the holder forfeits accrued interest
        on conversion, so conversion is worth ``κS``. If ``True`` it is worth
        ``κS + accrued interest``.
    contingent_conversion
        Share price condition on voluntary conversion before a free conversion date
        (:class:`~cbresearch.instruments.clauses.ContingentConversion`).
    make_whole
        Additional shares on a make-whole event; applied to the conversion forced
        by a call when ``make_whole.on_call``
        (:class:`~cbresearch.instruments.clauses.MakeWholeTable`).

    Notes
    -----
    Conventions used by every pricer:

    * **Maturity payoff**: ``max(conversion value at T, redemption + final coupon)``.
      With the default convention the final coupon is paid only on redemption.
    * **Call**: the issuer pays the clean call price plus accrued interest; the holder
      may convert instead (whatever the contingent conversion condition), receiving
      the make-whole additional shares if the call is a make-whole event.
    * **Put**: the holder receives the clean put price plus accrued interest.
    """

    maturity: float
    conversion_ratio: float
    face: float = 100.0
    coupons: CouponSchedule = field(default_factory=CouponSchedule)
    redemption: float | None = None
    calls: CallSchedule = field(default_factory=CallSchedule)
    puts: PutSchedule = field(default_factory=PutSchedule)
    conversion: ConversionWindow | None = None
    accrued_on_conversion: bool = False
    contingent_conversion: ContingentConversion | None = None
    make_whole: MakeWholeTable | None = None

    def __post_init__(self) -> None:
        T = require_positive("maturity", self.maturity)
        require_positive("conversion_ratio", self.conversion_ratio)
        require_positive("face", self.face)
        if self.redemption is not None:
            require_positive("redemption", self.redemption)
        if self.coupons.periods and self.coupons.periods[-1].end > T + _TIME_TOL:
            raise ValidationError("coupon payments must not be after maturity")
        for name, periods in (("call", self.calls.periods), ("put", self.puts.periods)):
            for p in periods:
                if p.start < -_TIME_TOL or p.end > T + _TIME_TOL:
                    raise ValidationError(f"{name} periods must lie within [0, maturity]")
        w = self.conversion
        if w is not None and (w.start < -_TIME_TOL or w.end > T + _TIME_TOL):
            raise ValidationError("conversion window must lie within [0, maturity]")

    # ------------------------------------------------------------------ basic terms

    @property
    def redemption_amount(self) -> float:
        """Redemption cash at maturity, excluding the final coupon."""
        return self.face if self.redemption is None else self.redemption

    @property
    def final_coupon(self) -> float:
        """Coupon paid at maturity (0 if none)."""
        return self.coupons.coupon_at(self.maturity)

    @property
    def terminal_cash(self) -> float:
        """Cash received at maturity if the bond is redeemed: redemption + final coupon."""
        return self.redemption_amount + self.final_coupon

    @property
    def cash_on_maturity_conversion(self) -> float:
        """Cash received *in addition to the shares* when converting at maturity.

        The final coupon if ``accrued_on_conversion`` is set, otherwise 0.
        """
        return self.final_coupon if self.accrued_on_conversion else 0.0

    @property
    def maturity_conversion_strike(self) -> float:
        """Share price above which conversion at maturity beats redemption.

        The maturity payoff ``max(κS + c_conv, R + c_N)`` equals
        ``R + c_N + κ·max(S − K, 0)`` with ``K = (R + c_N − c_conv) / κ``.
        """
        return (self.terminal_cash - self.cash_on_maturity_conversion) / self.conversion_ratio

    @property
    def conversion_price(self) -> float:
        """Effective share price paid on conversion: ``face / κ``."""
        return self.face / self.conversion_ratio

    @property
    def conversion_window(self) -> ConversionWindow:
        """Conversion window, resolved to ``[0, T]`` when not specified."""
        return self.conversion or ConversionWindow(0.0, self.maturity)

    @property
    def is_european(self) -> bool:
        """Conversion only at maturity, and no call or put."""
        w = self.conversion_window
        return (
            w.start >= self.maturity - _TIME_TOL
            and not self.calls.periods
            and not self.puts.periods
        )

    def accrued_interest(self, t: float) -> float:
        """Accrued interest at ``t`` (full coupon on a payment date)."""
        return self.coupons.accrued_interest(t)

    def parity(self, spot: float | FloatArray) -> float | FloatArray:
        """Conversion value ``κS`` (parity), ignoring accrued interest."""
        if isinstance(spot, np.ndarray):
            return self.conversion_ratio * spot
        return self.conversion_ratio * float(spot)

    def can_convert(self, t: float) -> bool:
        """Whether conversion is allowed at ``t`` (window only; see :meth:`conversion_trigger`)."""
        return self.conversion_window.is_active(t)

    def conversion_trigger(self, t: float) -> float:
        """Share price needed for voluntary conversion at ``t`` (0 when free)."""
        coco = self.contingent_conversion
        if coco is None or not coco.is_active(t):
            return 0.0
        return coco.trigger * self.conversion_price

    def call_conversion_ratio(self, t: float, spot: FloatArray) -> FloatArray:
        """Shares per bond when converting a bond called at ``t``: ``κ`` plus make-whole."""
        s = np.asarray(spot, dtype=np.float64)
        mw = self.make_whole
        if mw is None or not mw.on_call:
            return np.full(s.shape, self.conversion_ratio)
        out: FloatArray = self.conversion_ratio + mw.additional(t, s)
        return out

    def call_period(self, t: float) -> ExercisePeriod | None:
        """Call period active at ``t``."""
        return self.calls.active_period(t)

    def put_period(self, t: float) -> ExercisePeriod | None:
        """Put period active at ``t``."""
        return self.puts.active_period(t)

    def cash_flows(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """All contractual cash flows assuming no conversion, call or put.

        Returns ``(times, amounts)``: every coupon, plus the redemption amount added
        to the payment at maturity.
        """
        times = list(self.coupons.payment_times)
        amounts = list(self.coupons.amounts)
        if times and abs(times[-1] - self.maturity) <= _TIME_TOL:
            amounts[-1] += self.redemption_amount
        else:
            times.append(self.maturity)
            amounts.append(self.redemption_amount)
        return tuple(times), tuple(amounts)

    # ------------------------------------------------------------------ transformations

    def rolled(self, dt: float) -> "ConvertibleBond":
        """Return the same contract seen from the valuation date ``t = dt``.

        All times are shifted by ``dt``; coupons paid at or before ``dt`` and
        exercise periods that ended before ``dt`` are removed. Used for Theta.
        """
        if not 0.0 <= dt < self.maturity:
            raise ValidationError("dt must lie in [0, maturity)")
        return replace(
            self,
            maturity=self.maturity - dt,
            coupons=self.coupons.rolled(dt),
            calls=self.calls.rolled(dt),
            puts=self.puts.rolled(dt),
            conversion=None if self.conversion is None else self.conversion.rolled(dt),
            contingent_conversion=(
                None
                if self.contingent_conversion is None
                else self.contingent_conversion.rolled(dt)
            ),
            make_whole=None if self.make_whole is None else self.make_whole.rolled(dt),
        )

    def with_european_conversion(self) -> "ConvertibleBond":
        """Return the same bond with conversion only at maturity and no call or put."""
        return replace(
            self,
            calls=CallSchedule(),
            puts=PutSchedule(),
            conversion=ConversionWindow(self.maturity, self.maturity),
            contingent_conversion=None,
        )

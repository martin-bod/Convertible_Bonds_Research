"""Term sheets of real convertible bonds stored in ``library/terms``.

A term sheet is a JSON file holding the contractual terms in calendar dates, as
read from the issuer's filings and offering documents
(``library/documents/<id>``). :func:`load_terms`
reads it and :meth:`TermSheet.to_bond` turns it into a :class:`ConvertibleBond`
seen from a valuation date, with the price unit ``face`` (100 by default).
"""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments.clauses import ContingentConversion, MakeWholeTable
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.instruments.schedule import (
    CallSchedule,
    ConversionWindow,
    CouponPeriod,
    CouponSchedule,
    ExercisePeriod,
    PutSchedule,
    year_fraction,
)
from cbresearch.market.dividends import DividendSchedule

LIBRARY = Path(__file__).resolve().parents[3] / "library"
"""Default library folder (``<project>/library``)."""

ConversionMode = Literal["anytime", "contingent", "free_period"]

RECOVERY_BY_SENIORITY = {
    "senior secured": 0.60,
    "senior unsecured": 0.40,
    "subordinated": 0.20,
}
"""Market-convention recovery rates by seniority (ISDA CDS standard: 40% senior
unsecured, 20% subordinated). Assumptions to override, not data."""
DEFAULT_RECOVERY = 0.40


def default_recovery(rank: str | None) -> float:
    """Convention recovery rate for a seniority such as ``"senior unsecured"``.

    Matches the most specific known seniority contained in ``rank`` (case
    ignored); unknown or missing ranks get the senior unsecured 40%.
    """
    text = (rank or "").lower()
    for seniority in sorted(RECOVERY_BY_SENIORITY, key=len, reverse=True):
        if seniority in text:
            return RECOVERY_BY_SENIORITY[seniority]
    if "subordinated" in text:
        return RECOVERY_BY_SENIORITY["subordinated"]
    return DEFAULT_RECOVERY


def thirty_360(start: date, end: date) -> float:
    """30/360 (US bond basis) year fraction between two dates."""
    d1 = min(start.day, 30)
    d2 = 30 if end.day == 31 and d1 == 30 else end.day
    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + d2 - d1
    return days / 360.0


def _add_months(d: date, months: int) -> date:
    m = d.month - 1 + months
    return date(d.year + m // 12, m % 12 + 1, d.day)


@dataclass(frozen=True, slots=True)
class TermSheet:
    """Contractual terms of one convertible bond, in calendar dates."""

    id: str
    name: str
    ticker: str
    issue_date: date
    maturity_date: date
    denomination: float
    coupon_rate: float
    coupon_frequency: int
    first_coupon_date: date
    accrual_start: date
    day_count: str
    conversion_rate: float
    """Shares per ``denomination``."""
    free_conversion_start: date
    redemption_price: float
    """Redemption at maturity as a fraction of the denomination."""
    raw: dict[str, Any]

    @property
    def seniority(self) -> str | None:
        """Ranking of the notes as written in the term sheet (``rank``)."""
        rank = self.raw.get("rank")
        return None if rank is None else str(rank)

    @property
    def default_recovery(self) -> float:
        """Convention recovery rate for the seniority (see :data:`RECOVERY_BY_SENIORITY`)."""
        return default_recovery(self.seniority)

    @property
    def desk_alpha(self) -> float | None:
        """Hazard exponent ``α`` set by hand (``credit_model.alpha``), if any.

        A desk value for ``p(S) = p0 (S/S_ref)^α`` in the hedge model: the joint
        calibration then keeps it and fits only ``σ`` and ``p0``.
        """
        alpha = (self.raw.get("credit_model") or {}).get("alpha")
        return None if alpha is None else float(alpha)

    @property
    def conversion_price(self) -> float:
        """Conversion price per share: ``denomination / conversion_rate``."""
        return self.denomination / self.conversion_rate

    @property
    def currency(self) -> str:
        """Currency of the notes (``USD`` if not stated)."""
        return str(self.raw.get("currency", "USD"))

    @property
    def dividend_protection(self) -> str:
        """``full``, ``threshold``, ``none`` or ``unknown`` (``dividend_protection.type``)."""
        dp = self.raw.get("dividend_protection") or {}
        return str(dp.get("type", "unknown"))

    def priced_dividend_yield(self, dividend_yield: float) -> float:
        """Dividend yield to use in the share drift, given the dividend protection.

        With **full** protection the conversion rate is raised for every cash
        dividend, which compensates the holder: the bond is priced with ``q = 0``.
        With a **threshold** (``dividend_protection.threshold_yield``) only the
        dividends above it are compensated: ``q`` is capped at the threshold.
        Otherwise (``none`` or ``unknown``) the full yield is used.
        """
        kind = self.dividend_protection
        if kind == "full":
            return 0.0
        if kind == "threshold":
            threshold = float(self.raw["dividend_protection"]["threshold_yield"])
            return min(dividend_yield, threshold)
        return dividend_yield

    def priced_dividends(self, dividends: DividendSchedule, spot: float) -> DividendSchedule:
        """Discrete dividends to price with, given the dividend protection.

        Same rule as :meth:`priced_dividend_yield`: **full** protection compensates
        every cash dividend (none is priced); a **threshold** keeps each dividend up
        to ``threshold_amount`` per share, or else up to its share of
        ``threshold_yield × spot`` (the yearly threshold split over the payments of
        the first year); ``none`` or ``unknown`` keep them all.
        """
        kind = self.dividend_protection
        if kind == "full":
            return DividendSchedule()
        if kind == "threshold":
            dp = self.raw["dividend_protection"]
            if "threshold_amount" in dp:
                return dividends.capped(float(dp["threshold_amount"]))
            per_year = max(len(dividends.within(0.0, 1.0)), 1)
            return dividends.capped(float(dp["threshold_yield"]) * spot / per_year)
        return dividends

    def coupon_dates(self) -> list[date]:
        """Every coupon payment date, from the first coupon to maturity (none if zero)."""
        if self.coupon_rate == 0.0:
            return []
        step = 12 // self.coupon_frequency
        dates, d = [], self.first_coupon_date
        while d <= self.maturity_date:
            dates.append(d)
            d = _add_months(d, step)
        if dates[-1] != self.maturity_date:
            raise ValidationError("the coupon dates do not end on the maturity date")
        return dates

    def coupon_amount(self, start: date, end: date, face: float) -> float:
        """Coupon paid at ``end`` for the period ``(start, end]``."""
        if self.day_count == "30/360":
            return face * self.coupon_rate * thirty_360(start, end)
        if self.day_count == "ACT/365F":
            return face * self.coupon_rate * year_fraction(start, end)
        if self.day_count == "ACT/ACT":
            # ICMA: full period coupon, prorated by actual days for a short or long
            # period measured against the regular period ending on ``end``.
            regular_start = _add_months(end, -12 // self.coupon_frequency)
            ratio = (end - start).days / (end - regular_start).days
            return face * self.coupon_rate / self.coupon_frequency * ratio
        raise ValidationError(f"unsupported day count {self.day_count!r}")

    def to_bond(
        self,
        valuation_date: date,
        *,
        face: float = 100.0,
        conversion: ConversionMode = "anytime",
    ) -> ConvertibleBond:
        """Return the bond seen from ``valuation_date``, quoted per ``face`` of nominal.

        ``conversion="anytime"`` ignores the contingent conversion conditions;
        ``"contingent"`` requires the share at or above the stock price trigger
        (``conversion.contingent_conversion.stock_price_trigger``) before the free
        conversion date, applied instantaneously (see
        :class:`~cbresearch.instruments.clauses.ContingentConversion`);
        ``"free_period"`` allows conversion only from the free conversion date.
        Provisional (soft) and hard calls and fixed-date holder puts are modelled;
        the soft-call trigger is applied instantaneously, not on 20 of 30 days.
        The make-whole table (:meth:`make_whole_table`) is attached to the bond: it
        adds shares on conversion after a call when ``applies_on_call`` is set.
        Other event-driven clauses (cleanup and tax calls, fundamental change put)
        are not modelled.
        """
        if not self.issue_date <= valuation_date < self.maturity_date:
            raise ValidationError("valuation_date must lie in [issue date, maturity)")

        def t(d: date) -> float:
            return year_fraction(valuation_date, d)

        periods = []
        start = self.accrual_start
        for end in self.coupon_dates():
            if end > valuation_date:
                amount = self.coupon_amount(start, end, face)
                periods.append(CouponPeriod(t(start), t(end), amount))
            start = end

        maturity = t(self.maturity_date)
        coco = None
        if conversion == "anytime":
            window = ConversionWindow(0.0, maturity)
        elif conversion == "contingent":
            window = ConversionWindow(0.0, maturity)
            coco = self.contingent_conversion(valuation_date)
        elif conversion == "free_period":
            window = ConversionWindow(max(t(self.free_conversion_start), 0.0), maturity)
        else:
            raise ValidationError(f"unknown conversion mode {conversion!r}")

        return ConvertibleBond(
            maturity=maturity,
            conversion_ratio=self.conversion_rate * face / self.denomination,
            face=face,
            coupons=CouponSchedule(tuple(periods)),
            redemption=self.redemption_price * face,
            calls=CallSchedule(tuple(self._calls(valuation_date, face))),
            puts=PutSchedule(tuple(self._puts(valuation_date, face))),
            conversion=window,
            contingent_conversion=coco,
            make_whole=self.make_whole_table(valuation_date, face),
        )

    @property
    def stock_price_trigger(self) -> float | None:
        """Contingent conversion trigger as a fraction of the conversion price, if any."""
        coco = self.raw["conversion"].get("contingent_conversion") or {}
        trigger = coco.get("stock_price_trigger")
        return None if trigger is None else float(trigger)

    def contingent_conversion(self, valuation_date: date) -> ContingentConversion | None:
        """Stock price condition until the free conversion date (``None`` if none applies)."""
        trigger = self.stock_price_trigger
        if trigger is None or self.free_conversion_start <= valuation_date:
            return None
        until = year_fraction(valuation_date, self.free_conversion_start)
        month = 3 * ((valuation_date.month - 1) // 3) + 1  # start of the current quarter
        quarter = year_fraction(valuation_date, date(valuation_date.year, month, 1))
        return ContingentConversion(trigger, until, quarter)

    def make_whole_table(self, valuation_date: date, face: float = 100.0) -> MakeWholeTable | None:
        """Make-whole table (``conversion.make_whole``) in shares per ``face``.

        The table is given per 1,000 of principal and its effective dates are turned
        into year fractions from ``valuation_date``. ``applies_on_call`` (default
        false) says whether a call notice is a make-whole event.
        """
        mw = self.raw["conversion"].get("make_whole")
        if not mw:
            return None
        scale = face / 1000.0
        return MakeWholeTable(
            stock_prices=tuple(float(p) for p in mw["stock_prices"]),
            times=tuple(
                year_fraction(valuation_date, date.fromisoformat(d)) for d in mw["effective_dates"]
            ),
            additional_shares=tuple(
                tuple(float(a) * scale for a in row) for row in mw["additional_shares_per_1000"]
            ),
            on_call=bool(mw.get("applies_on_call", False)),
        )

    def _calls(self, valuation_date: date, face: float) -> list[ExercisePeriod]:
        """Return the optional redemptions of type ``provisional`` (soft call) or ``hard``.

        ``cleanup`` and ``tax`` calls are event-driven and skipped.
        """
        out = []
        for call in self.raw.get("calls", []):
            if call["type"] not in ("provisional", "hard"):
                continue
            start, end = date.fromisoformat(call["start"]), date.fromisoformat(call["end"])
            if end <= valuation_date:
                continue
            trigger = call.get("trigger") if call["type"] == "provisional" else None
            out.append(
                ExercisePeriod(
                    max(year_fraction(valuation_date, start), 0.0),
                    year_fraction(valuation_date, end),
                    float(call["price"]) * face,
                    None if trigger is None else float(trigger),
                )
            )
        return out

    def _puts(self, valuation_date: date, face: float) -> list[ExercisePeriod]:
        """Return the holder puts on fixed dates (``fundamental_change`` puts are skipped)."""
        out = []
        for put in self.raw.get("puts", []):
            if put["type"] != "holder":
                continue
            day = date.fromisoformat(put["date"])
            if day <= valuation_date:
                continue
            t = year_fraction(valuation_date, day)
            out.append(ExercisePeriod(t, t, float(put["price"]) * face))
        return out


def load_terms(bond_id: str | Path, library: Path = LIBRARY) -> TermSheet:
    """Read ``library/terms/<bond_id>.json`` (or a JSON path) into a :class:`TermSheet`."""
    path = Path(bond_id)
    if path.suffix != ".json":
        path = library / "terms" / f"{bond_id}.json"
    raw = json.loads(path.read_text())
    coupon, conv = raw["coupon"], raw["conversion"]
    denomination = float(raw["denomination"])
    return TermSheet(
        id=raw["id"],
        name=raw["name"],
        ticker=raw["ticker"],
        issue_date=date.fromisoformat(raw["issue_date"]),
        maturity_date=date.fromisoformat(raw["maturity_date"]),
        denomination=denomination,
        coupon_rate=float(coupon["rate"]),
        coupon_frequency=int(coupon.get("frequency", 2)),
        first_coupon_date=date.fromisoformat(
            coupon.get("first_payment_date") or raw["maturity_date"]
        ),
        accrual_start=date.fromisoformat(coupon.get("accrual_start") or raw["issue_date"]),
        day_count=coupon.get("day_count", "30/360"),
        conversion_rate=float(conv["rate_per_1000"]) * denomination / 1000.0,
        free_conversion_start=date.fromisoformat(conv["free_conversion_start"]),
        redemption_price=float(raw.get("redemption_price", 1.0)),
        raw=raw,
    )


def available_terms(library: Path = LIBRARY) -> list[str]:
    """Ids of every term sheet in the library."""
    return sorted(p.stem for p in (library / "terms").glob("*.json"))


__all__ = [
    "DEFAULT_RECOVERY",
    "LIBRARY",
    "RECOVERY_BY_SENIORITY",
    "TermSheet",
    "available_terms",
    "default_recovery",
    "load_terms",
    "thirty_360",
]

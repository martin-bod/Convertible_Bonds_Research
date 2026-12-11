"""Term sheets of real convertible bonds stored in ``library/terms``.

A term sheet is a JSON file holding the contractual terms in calendar dates, as
read from the issuer's EDGAR filings (``library/edgar/<id>``). :func:`load_terms`
reads it and :meth:`TermSheet.to_bond` turns it into a :class:`ConvertibleBond`
seen from a valuation date, with the price unit ``face`` (100 by default).
"""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments.convertible import ConvertibleBond
from cbresearch.instruments.schedule import (
    ConversionWindow,
    CouponPeriod,
    CouponSchedule,
    year_fraction,
)

LIBRARY = Path(__file__).resolve().parents[3] / "library"
"""Default library folder (``<project>/library``)."""

ConversionMode = Literal["anytime", "free_period"]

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
    def conversion_price(self) -> float:
        """Conversion price per share: ``denomination / conversion_rate``."""
        return self.denomination / self.conversion_rate

    def coupon_dates(self) -> list[date]:
        """Every coupon payment date, from the first coupon to maturity."""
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
        ``"free_period"`` allows conversion only from the free conversion date.
        Event-driven clauses (cleanup call, fundamental change put, make-whole)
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
        if conversion == "anytime":
            window = ConversionWindow(0.0, maturity)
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
            conversion=window,
        )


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
        coupon_frequency=int(coupon["frequency"]),
        first_coupon_date=date.fromisoformat(coupon["first_payment_date"]),
        accrual_start=date.fromisoformat(coupon["accrual_start"]),
        day_count=coupon["day_count"],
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

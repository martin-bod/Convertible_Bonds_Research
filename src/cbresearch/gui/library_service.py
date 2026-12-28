"""Back end of the library GUI (*CB Pricer Arb*): real bonds and market snapshots.

No widget code here. The GUI picks a term sheet of ``library/terms``, fills the
market from a saved or freshly downloaded :class:`MarketSnapshot`, prices with
the model of :mod:`cbresearch.gui.service`, and compares with a market price
through the implied volatility and implied credit spread.
"""

import urllib.error
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np

from cbresearch.calibration import ImpliedCarry, VolSurface, convertible_horizon, solve_bracket
from cbresearch.calibration.heston import HestonCalibration, calibrate_heston
from cbresearch.calibration.joint import (
    ALPHA_PRIOR,
    ALPHA_WEIGHT,
    JointCalibration,
    calibrate_hazard_model,
)
from cbresearch.calibration.local_vol import dupire_local_vol
from cbresearch.core.exceptions import ValidationError
from cbresearch.gui.service import MarketInputs, ModelSpec, price
from cbresearch.hedging import DefaultScenario, JumpAwareHedge, ValueSurface
from cbresearch.instruments import ConvertibleBond
from cbresearch.instruments.library import (
    LIBRARY,
    ConversionMode,
    TermSheet,
    available_terms,
    load_terms,
)
from cbresearch.instruments.schedule import year_fraction
from cbresearch.market import MarketData
from cbresearch.market.curves import TermStructure
from cbresearch.market.dividends import DividendSchedule
from cbresearch.market.heston import HestonParameters
from cbresearch.market.yahoo import MarketSnapshot, VolChoice, fetch_snapshot, snapshot_path
from cbresearch.pricing.credit import HazardPDEPricer, RecoveryBasis
from cbresearch.risk import credit_delta

MARKET_DATA = LIBRARY.parent / "data" / "market"
"""Folder of saved market snapshots (``<project>/data/market``)."""

VolMode = Literal["surface", "local", "heston", "conversion", "atm", "historical"]
"""The snapshot volatility choices, plus ``local`` (Dupire local volatility) and
``heston`` (Heston calibrated to the surface)."""

VOL_CHOICES: dict[str, VolMode] = {
    "Calibrated surface (conversion price, bond horizon)": "surface",
    "Local volatility (Dupire, calibrated surface)": "local",
    "Heston (calibrated surface, Monte Carlo only)": "heston",
    "Implied at the conversion price": "conversion",
    "Implied at the money": "atm",
    "Historical 1 year": "historical",
}
DIVIDEND_MODES: dict[str, str] = {
    "Continuous yield (trailing 12 months)": "yield",
    "Discrete (last 12 months repeated)": "discrete",
}
RATE_MODES: dict[str, str] = {
    "Flat (zero rate at maturity)": "flat",
    "Curves (snapshot: risk-free and credit)": "curve",
}
RATE_MODE_ALIASES = {"Risk-free curve (snapshot)": "Curves (snapshot: risk-free and credit)"}
"""Labels of :data:`RATE_MODES` saved by earlier versions."""
CONVERSION_MODES: dict[str, ConversionMode] = {
    "Contingent (stock price trigger until the free period)": "contingent",
    "Any time (contingent conditions ignored)": "anytime",
    "Free conversion period only": "free_period",
}


def bond_choices(library: Path = LIBRARY) -> dict[str, str]:
    """Display name → bond id, for every term sheet of the library."""
    return {f"{load_terms(i, library).name}  [{i}]": i for i in available_terms(library)}


def term_rows(terms: TermSheet) -> list[tuple[str, str]]:
    """Return the main terms of a bond, for display."""
    raw = terms.raw
    conv = raw["conversion"]
    rows = [
        ("Issuer", raw.get("issuer", "")),
        ("Ticker / currency", f"{terms.ticker} / {terms.currency}"),
        ("Issue / maturity", f"{terms.issue_date} → {terms.maturity_date}"),
        ("Coupon", f"{terms.coupon_rate:.3%} × {terms.coupon_frequency}/y ({terms.day_count})"),
        ("Conversion price", f"{terms.conversion_price:.2f}"),
        ("Shares per 100 nominal", f"{terms.conversion_rate * 100 / terms.denomination:.5f}"),
        ("Free conversion from", str(terms.free_conversion_start)),
        ("Seniority", terms.seniority or "not stated"),
    ]
    coco = conv.get("contingent_conversion")
    if coco:
        rows.append(("CoCo trigger", f"{coco['stock_price_trigger']:.0%} of conversion price"))
    for call in raw.get("calls", []):
        when = f" {call['start']} → {call['end']}" if "start" in call else ""
        trig = f", trigger {call['trigger']:.0%}" if call.get("trigger") else ""
        modelled = "" if call["type"] in ("provisional", "hard") else " (not modelled)"
        rows.append(("Call", f"{call['type']}{when}{trig}{modelled}"))
    if not raw.get("calls"):
        rows.append(("Call", "none in the term sheet"))
    if not raw.get("puts"):
        rows.append(("Put", "none in the term sheet"))
    for put in raw.get("puts", []):
        when = f" on {put['date']}" if "date" in put else ""
        modelled = "" if put["type"] == "holder" else " (not modelled)"
        rows.append(("Put", f"{put['type']}{when} at {put['price']:.0%}{modelled}"))
    rows.append(("Dividend protection", terms.dividend_protection))
    if raw.get("credit_rating"):
        rows.append(("Rating bucket", raw["credit_rating"]))
    desk = terms.desk_alpha
    rows.append(
        (
            "Hazard exponent α",
            "fitted to the smile" if desk is None else f"{desk:+.2f} (desk value)",
        )
    )
    return rows


# ---------------------------------------------------------------- fields to verify

#: ``to_verify`` entry prefix → (rows of :func:`term_rows`, form fields) it concerns.
VERIFY_TARGETS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("coupon", ("Coupon",), ()),
    ("conversion period", ("Free conversion from",), ("conversion_mode",)),
    ("conversion", ("Conversion price", "Shares per 100 nominal"), ()),
    ("credit_rating", ("Rating bucket",), ("credit_spread",)),
    ("dividend_protection", ("Dividend protection",), ("dividend_yield",)),
    ("rank", ("Seniority",), ("recovery",)),
    ("calls and puts", ("Call", "Put"), ()),
    ("calls", ("Call",), ()),
    ("puts", ("Put",), ()),
)


@dataclass(frozen=True, slots=True)
class VerifyMap:
    """Where the unchecked fields of a term sheet show in the GUI."""

    items: tuple[str, ...]
    """Every ``to_verify`` entry, verbatim."""
    rows: dict[str, list[str]]
    """Label of a :func:`term_rows` row → the entries that concern it."""
    fields: dict[str, list[str]]
    """Form field key → the entries that concern it."""


def verify_map(terms: TermSheet) -> VerifyMap:
    """Map the ``to_verify`` entries to term rows and form fields (first prefix wins)."""
    rows: dict[str, list[str]] = {}
    fields: dict[str, list[str]] = {}
    items = tuple(str(x) for x in terms.raw.get("to_verify", []))
    for item in items:
        text = item.lower()
        for prefix, row_labels, field_keys in VERIFY_TARGETS:
            if text.startswith(prefix):
                for label in row_labels:
                    rows.setdefault(label, []).append(item)
                for key in field_keys:
                    fields.setdefault(key, []).append(item)
                break
    return VerifyMap(items, rows, fields)


def input_gaps(snap: MarketSnapshot | None, borrow_cost: str, market_price: str) -> dict[str, str]:
    """Form fields still waiting for a hand input or filled by a fallback.

    The borrow cost is never in a snapshot (left at 0 it is probably unset), the
    market price is needed for the comparison, and without listed options the
    volatility is the historical one.
    """
    gaps = {}
    if snap is not None and not snap.options:
        gaps["volatility"] = "no listed options: historical volatility used"
    if snap is not None and calibrate(snap).carry is not None:
        gaps["borrow_cost"] = "estimated from put-call parity (floored at 0): check"
    elif borrow_cost.strip() in ("", "0", "0.0"):
        gaps["borrow_cost"] = "borrow cost is set by hand (not in this snapshot)"
    if not market_price.strip():
        gaps["market_price"] = "market price needed for rich/cheap and implied values"
    return gaps


def saved_snapshots(bond_id: str, folder: Path = MARKET_DATA) -> list[Path]:
    """Return the saved snapshots of a bond, most recent first."""
    return sorted(folder.glob(f"{bond_id}_*.json"), reverse=True)


def download_snapshot(terms: TermSheet, folder: Path = MARKET_DATA) -> tuple[MarketSnapshot, Path]:
    """Download today's market data for ``terms`` (Yahoo, FRED, ECB) and save it.

    FRED refuses some automated requests (HTTP 403): the credit spread and curve of
    the latest saved snapshot are then carried over, and ``credit_source`` says so.
    Without a saved snapshot the error is raised.
    """
    rating = terms.raw.get("credit_rating")
    try:
        snap = fetch_snapshot(
            terms.ticker, terms.maturity_date, rating=rating, currency=terms.currency
        )
    except urllib.error.HTTPError as exc:
        previous = saved_snapshots(terms.id, folder)
        if "fred.stlouisfed.org" not in str(exc.url) or not previous:
            raise
        exc.close()
        old = MarketSnapshot.load(previous[0])
        snap = fetch_snapshot(
            terms.ticker,
            terms.maturity_date,
            rating=rating,
            credit_spread=old.credit_spread,
            currency=terms.currency,
        )
        base = old.credit_source.split(", carried")[0]  # no chain of carry-overs
        source = f"{base}, carried over from the {old.as_of} snapshot (FRED refused)"
        snap = replace(snap, credit_source=source, credit_curve=old.credit_curve)
    return snap, snap.save(snapshot_path(terms.id, snap.as_of, folder))


@dataclass(frozen=True, slots=True)
class SnapshotCalibration:
    """What :mod:`cbresearch.calibration` reads from a snapshot's options."""

    carry: ImpliedCarry | None
    """Put-call parity on the longest expiry with puts (``None`` without puts)."""
    surface: VolSurface | None
    """Implied volatility surface (``None`` without enough usable options)."""
    borrow_cost: float | None
    """``max(y − q, 0)`` (``None`` without puts)."""


_CALIBRATIONS: dict[tuple[str, str, int, int, float], SnapshotCalibration] = {}


def calibrate(snap: MarketSnapshot) -> SnapshotCalibration:
    """Calibrate a snapshot once (a few seconds), then serve it from a cache."""
    key = (snap.ticker, snap.as_of, len(snap.options), len(snap.puts), snap.spot)
    if key not in _CALIBRATIONS:
        carry = snap.implied_carry()
        try:
            surface = snap.vol_surface(carry) if snap.options else None
        except ValidationError:  # too few usable quotes on every expiry
            surface = None
        _CALIBRATIONS[key] = SnapshotCalibration(
            carry, surface, snap.implied_borrow_cost(carry) if carry is not None else None
        )
    return _CALIBRATIONS[key]


def bond_horizon(snap: MarketSnapshot, terms: TermSheet) -> float:
    """Horizon of the embedded option (first put, else maturity) from the snapshot date."""
    return convertible_horizon(terms.to_bond(snap.valuation_date))


def discrete_dividends(
    snap: MarketSnapshot, terms: TermSheet, valuation_date: date | None = None
) -> DividendSchedule:
    """Projected cash dividends to price with, seen from ``valuation_date``.

    The dividends of the snapshot's last 12 months are repeated up to the bond
    maturity (:meth:`MarketSnapshot.projected_dividends`), then reduced for the
    dividend protection (:meth:`TermSheet.priced_dividends`).
    """
    projected = terms.priced_dividends(snap.projected_dividends(terms.maturity_date), snap.spot)
    day = valuation_date or snap.valuation_date
    return projected.rolled(year_fraction(snap.valuation_date, day))


def uses_discrete_dividends(snap: MarketSnapshot | None, mode_label: str) -> bool:
    """Whether the discrete mode applies (it needs a snapshot with dividend history)."""
    return (
        snap is not None
        and DIVIDEND_MODES.get(mode_label) == "discrete"
        and bool(snap.dividend_history)
    )


def uses_local_vol(snap: MarketSnapshot | None, mode_label: str) -> bool:
    """Whether the local volatility mode applies (it needs a calibrated surface)."""
    return (
        snap is not None
        and VOL_CHOICES.get(mode_label) == "local"
        and calibrate(snap).surface is not None
    )


_HESTON: dict[tuple[str, str, int, int, float], HestonCalibration] = {}


def heston_calibration(snap: MarketSnapshot) -> HestonCalibration:
    """Heston fitted to every slice of the snapshot's surface (cached, about a second)."""
    key = (snap.ticker, snap.as_of, len(snap.options), len(snap.puts), snap.spot)
    if key not in _HESTON:
        surface = calibrate(snap).surface
        if surface is None:
            raise ValidationError("this snapshot has no calibrated volatility surface")
        _HESTON[key] = calibrate_heston(surface)
    return _HESTON[key]


def uses_heston(snap: MarketSnapshot | None, mode_label: str) -> bool:
    """Whether the Heston mode applies (it needs a calibrated surface)."""
    return (
        snap is not None
        and VOL_CHOICES.get(mode_label) == "heston"
        and calibrate(snap).surface is not None
    )


def heston_default_calibration(
    snap: MarketSnapshot, recovery: float, credit_spread: float
) -> HestonCalibration:
    """Heston and a constant default intensity fitted together to the snapshot.

    Every slice of the surface, the hazard anchored to ``credit_spread`` with weight 1
    (:func:`~cbresearch.calibration.heston.calibrate_heston`).
    """
    surface = calibrate(snap).surface
    if surface is None:
        raise ValidationError("this snapshot has no calibrated volatility surface")
    return calibrate_heston(surface, credit_spread=credit_spread, recovery=recovery)


def heston_default_rows(fit: HestonCalibration) -> list[tuple[str, str]]:
    """Rows describing a Heston + default calibration, for display."""
    p = fit.params
    return [
        ("Expiries fitted", f"{len(fit.maturities)}, {sum(len(k) for k in fit.strikes)} strikes"),
        ("√v0 / √θ", f"{p.v0**0.5:.2%} / {p.theta**0.5:.2%}"),
        ("κ / ξ / ρ", f"{p.kappa:.2f} / {p.xi:.2f} / {p.rho:+.2f}"),
        ("Default intensity p", f"{fit.hazard:.2%}"),
        ("Spread: market / model", f"{fit.market_spread or 0.0:.2%} / {fit.implied_spread:.2%}"),
        ("Smile error (RMS)", f"{fit.rmse * 100:.2f} vol pts"),
        ("Applied", "model = Monte Carlo, η = 1, α = 0, Heston; spread = p (1 − R)"),
    ]


def heston_market(
    market: MarketData,
    snap: MarketSnapshot,
    terms: TermSheet,
    params: HestonParameters | None = None,
) -> MarketData:
    """``market`` with the Heston parameters calibrated to the snapshot.

    ``√v0`` and ``√θ`` are shifted by the difference between the form's ``σ`` and
    the surface at the conversion price and horizon, so that editing ``σ`` moves the
    volatility level (as a Vega bump does). Only Monte Carlo uses them. ``params``
    replaces the pure Heston fit (a Heston + default fit).
    """
    surface = calibrate(snap).surface
    if surface is None:
        raise ValidationError("this snapshot has no calibrated volatility surface")
    shift = market.volatility - surface.vol(terms.conversion_price, bond_horizon(snap, terms))
    base = params if params is not None else heston_calibration(snap).params
    return replace(market, heston=base.shifted(shift))


def heston_rows(snap: MarketSnapshot) -> list[tuple[str, str]]:
    """Calibrated Heston parameters and fit, for display."""
    c = heston_calibration(snap)
    p = c.params
    return [
        ("Heston √v0 / √θ", f"{p.v0**0.5:.2%} / {p.theta**0.5:.2%}"),
        ("Heston κ / ξ / ρ", f"{p.kappa:.2f} / {p.xi:.2f} / {p.rho:+.2f}"),
        ("Heston fit (RMS, all expiries)", f"{c.rmse * 100:.2f} vol pts"),
    ]


def local_vol_market(
    market: MarketData, snap: MarketSnapshot, terms: TermSheet, bond: ConvertibleBond
) -> MarketData:
    """``market`` with the Dupire local volatility of the snapshot's calibrated surface.

    The local volatilities are shifted in parallel by the difference between the
    form's ``σ`` and the surface at the conversion price and horizon, so that
    editing ``σ`` moves the whole surface (as a Vega bump does).
    """
    surface = calibrate(snap).surface
    if surface is None:
        raise ValidationError("this snapshot has no calibrated volatility surface")
    local = dupire_local_vol(surface, max(bond.maturity, 1e-3))
    shift = market.volatility - surface.vol(terms.conversion_price, bond_horizon(snap, terms))
    return replace(market, local_vol=local.shifted(shift))


def uses_rate_curve(snap: MarketSnapshot | None, mode_label: str) -> bool:
    """Whether the curve mode applies (it needs a snapshot with risk-free yields)."""
    return (
        snap is not None
        and RATE_MODES.get(mode_label) == "curve"
        and bool(snap.zero_curve or snap.treasury_yields)
    )


def curve_market(
    market: MarketData, snap: MarketSnapshot, maturity: float, valuation_date: date
) -> MarketData:
    """``market`` with the snapshot's risk-free curve, seen from ``valuation_date``.

    The curve is shifted in parallel so that its zero rate at the bond ``maturity``
    (years from ``valuation_date``) is the form's rate ``market.rate``: the flat and
    curve modes then agree at maturity, and editing the rate shifts the curve.
    The snapshot's credit curve, when it has one, is attached the same way: shifted
    to the form's credit spread at maturity (else the spread stays flat).
    """
    dt = year_fraction(snap.valuation_date, valuation_date)
    curve = snap.rate_curve().rolled(dt)
    curve = curve.shifted(market.rate - curve.zero_rate(maturity))
    credit: TermStructure | None = market.credit_curve
    spreads = snap.spread_curve()
    if spreads is not None:
        spreads = spreads.rolled(dt)
        credit = spreads.shifted(market.credit_spread - spreads.zero_rate(maturity))
    return market.with_curves(curve, credit, horizon=maturity)


def market_inputs(
    snap: MarketSnapshot,
    terms: TermSheet,
    vol: VolMode,
    dividends: str = "yield",
) -> MarketInputs:
    """Form values of the market frame from a snapshot.

    The dividend yield is the one to price with given the bond's dividend
    protection (:meth:`TermSheet.priced_dividend_yield`); it is 0 with
    ``dividends="discrete"`` when the snapshot has a dividend history, the
    dividends then being priced as cash amounts (:func:`discrete_dividends`).
    With ``vol="surface"`` (and ``"local"``, whose local volatility surface is
    attached by :func:`local_vol_market`) the volatility is the calibrated surface at
    the conversion price and the bond's horizon. The borrow cost is the one implied
    by put-call parity when the snapshot has puts, else 0.
    """
    cal = calibrate(snap)
    sigma: VolChoice | float
    if vol in ("surface", "local", "heston") and cal.surface is not None:
        sigma = cal.surface.vol(terms.conversion_price, bond_horizon(snap, terms))
    elif vol in ("surface", "local", "heston"):
        sigma = "conversion"  # no surface: the single-expiry reading (historical without options)
    else:
        sigma = vol  # type: ignore[assignment, unused-ignore]  # "local" is handled above
    md = snap.to_market_data(terms.conversion_price, sigma)
    q = terms.priced_dividend_yield(md.dividend_yield)
    if dividends == "discrete" and snap.dividend_history:
        q = 0.0
    b = cal.borrow_cost or 0.0
    return MarketInputs(md.spot, md.volatility, md.rate, q, md.credit_spread, b)


CURVE_DISPLAY_TENORS = (0.25, 1.0, 2.0, 5.0, 10.0, 30.0)
"""Tenors at which the risk-free zero curve is shown."""


def curve_text(snap: MarketSnapshot) -> str:
    """Zero rates of the snapshot's risk-free curve at a few tenors, for display.

    The stored official curve is shown at :data:`CURVE_DISPLAY_TENORS` (up to its
    longest pillar); an older snapshot shows its few Yahoo or ECB points.
    """
    if not (snap.zero_curve or snap.treasury_yields):
        return "not in this snapshot"
    c = snap.rate_curve()
    if snap.zero_curve:
        tenors = [t for t in CURVE_DISPLAY_TENORS if t <= c.times[-1] + 1e-9]
        points = [(t, c.zero_rate(t)) for t in tenors]
    else:
        points = list(zip(c.times, c.rates, strict=True))
    return ", ".join(f"{t:g}y {z:.2%}" for t, z in points)


@dataclass(frozen=True, slots=True)
class JointFit:
    """Hedge model fitted to the smile and the credit spread (:func:`joint_calibration`)."""

    anchored: JointCalibration
    """Fit to the smile with the hazard anchored to the credit spread (weight 1)."""
    equity_only: JointCalibration
    """Fit to the smile alone (same ``α`` rule): the credit implied by the options."""
    free: JointCalibration | None = None
    """Anchored fit with ``α`` free and no prior (``None`` when ``α`` is not fitted
    freely anyway): shows how far the prior or the desk value moves ``α``."""

    @property
    def alpha_source(self) -> str:
        """Where ``α`` comes from: desk value, smile with a prior, or smile alone."""
        a = self.anchored
        if a.alpha_fixed:
            return "desk value (term sheet credit_model.alpha)"
        if a.alpha_prior is not None:
            return f"smile, pulled towards {a.alpha_prior:+.2f} (weight {a.alpha_weight:g})"
        return "smile alone"


def joint_calibration(
    snap: MarketSnapshot,
    terms: TermSheet,
    recovery: float,
    credit_spread: float,
    *,
    alpha_prior: float | None = ALPHA_PRIOR,
    alpha_weight: float = ALPHA_WEIGHT,
    with_free: bool = True,
) -> JointFit:
    """Fit ``(σ, p0, α)`` of the hedge model with total default to the snapshot.

    The smile is the calibrated surface's slice nearest to the bond's horizon,
    ``S_ref`` the conversion price; see :mod:`cbresearch.calibration.joint`. ``α``
    is the term sheet's desk value (:attr:`TermSheet.desk_alpha`) when it has one,
    otherwise fitted with ``alpha_prior`` (``None``: no prior). ``with_free`` adds
    the fit with ``α`` free, for comparison.
    """
    surface = calibrate(snap).surface
    if surface is None:
        raise ValidationError("this snapshot has no calibrated volatility surface")
    horizon = bond_horizon(snap, terms)
    slice_ = min(surface.slices, key=lambda s: abs(s.maturity - horizon))
    desk = terms.desk_alpha

    def fit(weight: float, prior: float | None, fixed: float | None) -> JointCalibration:
        return calibrate_hazard_model(
            surface,
            credit_spread,
            terms.conversion_price,
            recovery=recovery,
            credit_weight=weight,
            maturities=[slice_.maturity],
            fix_alpha=fixed,
            alpha_prior=prior,
            alpha_weight=alpha_weight,
        )

    anchored = fit(1.0, alpha_prior, desk)
    equity_only = fit(0.0, alpha_prior, desk)
    constrained = desk is not None or alpha_prior is not None
    free = fit(1.0, None, None) if with_free and constrained else None
    return JointFit(anchored, equity_only, free)


def joint_rows(fit: JointFit) -> list[tuple[str, str]]:
    """Rows describing the joint calibration, for display."""
    a, e = fit.anchored, fit.equity_only
    rows = [
        ("Expiry fitted", f"{a.maturities[0]:.2f} y, {len(a.strikes[0])} strikes"),
        ("α source", fit.alpha_source),
        ("σ (diffusion)", f"{a.params.sigma:.2%}"),
        ("p0 at the conversion price / α", f"{a.params.hazard:.2%} / {a.params.alpha:+.2f}"),
        ("Spread: market / model", f"{a.market_spread:.2%} / {a.implied_spread:.2%}"),
        ("Smile error (RMS)", f"{a.rmse * 100:.2f} vol pts (flat vol: {a.flat_rmse * 100:.2f})"),
        (
            "Options alone: spread, σ, α",
            f"{e.implied_spread:.2%}, {e.params.sigma:.2%}, {e.params.alpha:+.2f}",
        ),
    ]
    if fit.free is not None:
        f = fit.free
        rows.append(
            (
                "α free (no prior): α, smile error",
                f"{f.params.alpha:+.2f}, {f.rmse * 100:.2f} vol pts",
            )
        )
    rows.append(("Applied", "model = hedge model PDE, η = 1, σ, α; spread = p0 (1 − R)"))
    return rows


def credit_curve_text(snap: MarketSnapshot) -> str:
    """Spreads of the snapshot's credit curve at its pillars, for display."""
    c = snap.spread_curve()
    if c is None:
        return f"not in this snapshot: flat {snap.credit_spread:.2%}"
    return ", ".join(f"{t:g}y {z:.2%}" for t, z in zip(c.times, c.rates, strict=True))


def snapshot_rows(snap: MarketSnapshot, terms: TermSheet) -> list[tuple[str, str]]:
    """Where the market data comes from, for display."""
    kc = terms.conversion_price
    expiries = sorted({o.expiry for o in snap.options})
    rows = [
        ("Snapshot date", snap.as_of),
        ("Options expiries", f"{len(expiries)}, last {snap.option_expiry or 'none'}"),
        ("Usable calls / puts", f"{len(snap.options)} / {len(snap.puts)}"),
        ("Rate source", snap.rate_source),
        ("Risk-free curve", curve_text(snap)),
        ("Credit source", snap.credit_source),
        ("Credit curve", credit_curve_text(snap)),
        ("Trailing dividend yield", f"{snap.dividend_yield:.2%}"),
        ("Dividend protection", terms.dividend_protection),
    ]
    if snap.dividend_history:
        projected = snap.projected_dividends(terms.maturity_date)
        priced = discrete_dividends(snap, terms)
        if len(projected):
            first = projected.dividends[0]
            rows.append(
                (
                    "Projected dividends to maturity",
                    f"{len(projected)}, next in {first.time * 365:.0f} d: {first.amount:.4g}",
                )
            )
            rows.append(("Priced after protection", f"{sum(priced.amounts):.4g} in total"))
    else:
        rows.append(("Dividend history", "not in this snapshot: discrete mode uses the yield"))
    if not snap.options:
        rows.append(("Implied vol", "no listed options: historical vol used"))
    else:
        cal = calibrate(snap)
        horizon = bond_horizon(snap, terms)
        if cal.surface is not None:
            rows.append(
                (
                    f"Surface vol @ conversion price, {horizon:.2f} y",
                    f"{cal.surface.vol(kc, horizon):.2%}",
                )
            )
            if cal.surface.calendar_violations():
                rows.append(("Surface check", "calendar arbitrage in the quotes"))
        if cal.carry is not None:
            rows += [
                (
                    f"Parity q + b ({cal.carry.maturity:.2f} y, {len(cal.carry.strikes)} strikes)",
                    f"{cal.carry.equity_yield:+.2%} ± {cal.carry.dispersion:.2%}",
                ),
                ("Implied borrow cost (floored at 0)", f"{cal.borrow_cost or 0.0:.2%}"),
            ]
        rows += [
            ("Implied vol @ conversion price", f"{snap.volatility('conversion', kc):.2%}"),
            ("Implied vol ATM", f"{snap.volatility('atm', kc):.2%}"),
        ]
    rows.append(("Historical vol 1y", f"{snap.historical_vol:.2%}"))
    return rows


def bond_at(terms: TermSheet, valuation_date: date, mode_label: str) -> ConvertibleBond:
    """Return the bond seen from ``valuation_date``, per 100 of nominal."""
    return terms.to_bond(valuation_date, conversion=CONVERSION_MODES[mode_label])


# ---------------------------------------------------------------- market comparison


@dataclass(frozen=True, slots=True)
class Comparison:
    """Model against market for one bond (clean prices per 100)."""

    market_price: float
    model_price: float
    implied_vol: float | None
    implied_spread: float | None

    @property
    def richness(self) -> float:
        """Market − model: positive when the bond trades rich (expensive)."""
        return self.market_price - self.model_price

    def rows(self, market: MarketData) -> list[tuple[str, str]]:
        """Display rows."""
        verdict = "rich (expensive)" if self.richness > 0 else "cheap"
        rows = [
            ("Market price (clean)", f"{self.market_price:.4f}"),
            ("Model price (clean)", f"{self.model_price:.4f}"),
            ("Market − model", f"{self.richness:+.4f}  → {verdict}"),
        ]
        if self.implied_vol is None:
            rows.append(("Implied volatility", "outside 1%–200%"))
        else:
            gap = (self.implied_vol - market.volatility) * 100
            rows.append(("Implied volatility", f"{self.implied_vol:.2%}  ({gap:+.2f} vol pts)"))
        if self.implied_spread is None:
            rows.append(("Implied credit spread", "outside 0–30%"))
        else:
            gap_bp = (self.implied_spread - market.credit_spread) * 1e4
            rows.append(("Implied credit spread", f"{self.implied_spread:.2%}  ({gap_bp:+.0f} bp)"))
        return rows


def credit_delta_rows(
    bond: ConvertibleBond, market: MarketData, spec: ModelSpec
) -> list[tuple[str, str]]:
    """Credit part of the Delta and the jump-aware hedges, for display.

    Uses the hedge model of the form (η, recovery, α, ``p0`` from the spread) on the
    form's PDE grid, whatever the pricing model: the TF, ``α = 0`` and ``α`` Deltas
    (:func:`~cbresearch.risk.credit_delta`), then the jump-to-default hedge ``h_J``
    and the minimum-variance hedge ``h_MV`` (:class:`~cbresearch.hedging.JumpAwareHedge`;
    face recovery and ``η > 0`` only). See theory note 19.
    """
    model = spec.hazard_model()
    split = credit_delta(bond, market, model, n_space=spec.n_space, n_time=spec.n_time)
    rows = split.rows()
    if model.eta <= 0.0 or (model.basis is not RecoveryBasis.FACE and model.recovery > 0.0):
        rows.append(("Jump-aware hedges", "need η > 0 and a face recovery"))
        return rows
    pricer = HazardPDEPricer(spec.n_space, spec.n_time, model=model)
    surface = ValueSurface.from_pde(bond, market, pricer)
    scenario = DefaultScenario.from_model(model, bond, market)
    spot = np.array([market.spot])
    mv = JumpAwareHedge(surface, scenario, market.volatility, bond.face)
    h_mv = float(mv.at(0.0, spot).delta[0])
    h_j = float(replace(mv, jump_only=True).at(0.0, spot).delta[0])

    def show(d: float) -> str:
        return f"{d:.4f} ({split.ratio(d):.1%})"

    rows += [
        ("Default intensity at the spot p(S)", f"{float(scenario.intensity(spot)[0]):.2%}"),
        ("Jump-to-default hedge h_J", show(h_j)),
        ("Minimum-variance hedge h_MV (shares only)", show(h_mv)),
        ("Jump left to hedge apart, h_J − Δ", show(h_j - split.delta)),
    ]
    return rows


def clean_price(bond: ConvertibleBond, market: MarketData, spec: ModelSpec) -> float:
    """Model clean price."""
    r = price(bond, market, spec)
    return r.price - r.accrued_interest


def compare(
    bond: ConvertibleBond, market: MarketData, spec: ModelSpec, market_price: float
) -> Comparison:
    """Model price, implied volatility and implied credit spread for a clean market price."""
    if market_price <= 0:
        raise ValidationError("the market price must be positive")
    model = clean_price(bond, market, spec)
    vol = solve_bracket(
        lambda v: clean_price(bond, replace(market, volatility=v), spec) - market_price,
        0.01,
        2.0,
        xtol=1e-6,
    )
    spread = solve_bracket(
        lambda c: (
            clean_price(bond, market.bumped(credit_spread=c - market.credit_spread), spec)
            - market_price
        ),
        0.0,
        0.30,
        xtol=1e-6,
    )
    return Comparison(market_price, model, vol, spread)


__all__ = [
    "CONVERSION_MODES",
    "DIVIDEND_MODES",
    "MARKET_DATA",
    "RATE_MODES",
    "RATE_MODE_ALIASES",
    "VERIFY_TARGETS",
    "VOL_CHOICES",
    "Comparison",
    "JointFit",
    "SnapshotCalibration",
    "VerifyMap",
    "bond_at",
    "bond_choices",
    "bond_horizon",
    "calibrate",
    "compare",
    "credit_curve_text",
    "credit_delta_rows",
    "curve_market",
    "curve_text",
    "discrete_dividends",
    "download_snapshot",
    "heston_calibration",
    "heston_default_calibration",
    "heston_default_rows",
    "heston_market",
    "heston_rows",
    "input_gaps",
    "joint_calibration",
    "joint_rows",
    "local_vol_market",
    "market_inputs",
    "saved_snapshots",
    "snapshot_rows",
    "term_rows",
    "uses_discrete_dividends",
    "uses_heston",
    "uses_local_vol",
    "uses_rate_curve",
    "verify_map",
]

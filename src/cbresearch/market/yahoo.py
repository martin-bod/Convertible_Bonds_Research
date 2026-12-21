"""Market snapshot of a convertible's underlying from free sources.

* **Share** (Yahoo Finance, via ``yfinance``): last close, trailing dividends,
  one-year historical volatility and listed calls and puts on several expiries up
  to the bond maturity. Implied volatilities are recomputed from bid/ask mids with
  :func:`implied_volatility` instead of using the values Yahoo publishes; the
  calibrated surface and the borrow cost implied by put-call parity come from
  :mod:`cbresearch.calibration` (:meth:`MarketSnapshot.vol_surface`,
  :meth:`MarketSnapshot.implied_carry`).
* **Rates**: the official curves of :mod:`cbresearch.market.rate_curves`, stored as a
  zero curve in the snapshot: the US Treasury par yield curve (1 month to 30 years,
  bootstrapped) for ``USD``, the ECB AAA Svensson curve (1 month to 30 years) for
  ``EUR``. If they cannot be downloaded: the Yahoo Treasury yields ``^IRX``, ``^FVX``,
  ``^TNX`` (USD) or seven tenors of the ECB curve (EUR). ``rate`` is the zero rate at
  the bond maturity.
* **Credit** (FRED, no API key): a spread curve for the issuer's rating bucket
  (:func:`credit_term_structure`). Its level is the ICE BofA US option-adjusted
  spread of the bucket, its shape that of the six ICE BofA US Corporate maturity
  indices (1–3 to 15+ years). ``credit_spread`` is its zero spread at the bond
  maturity.

:func:`fetch_snapshot` needs network access and the optional dependency
``yfinance`` (``pip install -e ".[market]"``). The resulting
:class:`MarketSnapshot` is plain data: save it with :meth:`MarketSnapshot.save`
to reprice later without the network.
"""

import csv
import io
import json
import math
import ssl
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cbresearch.calibration.carry import ImpliedCarry, implied_carry
from cbresearch.calibration.vanilla import OptionKind, implied_vol
from cbresearch.calibration.vol_surface import VolSurface
from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments.schedule import year_fraction
from cbresearch.market.curves import ZeroCurve
from cbresearch.market.dividends import DividendSchedule
from cbresearch.market.market_data import MarketData
from cbresearch.market.options import implied_volatility
from cbresearch.market.rate_curves import (
    bootstrap_par_curve,
    ecb_svensson,
    treasury_par_yields,
)

TREASURIES = {"^IRX": 0.25, "^FVX": 5.0, "^TNX": 10.0}
"""Yahoo Treasury yield tickers and their tenor in years."""

FRED_OAS = {
    "AAA": "BAMLC0A1CAAA",
    "AA": "BAMLC0A2CAA",
    "A": "BAMLC0A3CA",
    "BBB": "BAMLC0A4CBBB",
    "BB": "BAMLH0A1HYBB",
    "B": "BAMLH0A2HYB",
    "CCC": "BAMLH0A3HYC",
}
"""FRED series of the ICE BofA US option-adjusted spread, by rating bucket."""

FRED_OAS_ALL = "BAMLC0A0CM"
"""ICE BofA US Corporate (investment grade, all maturities) option-adjusted spread."""

FRED_OAS_TENORS = {
    "BAMLC1A0C13Y": 2.0,
    "BAMLC2A0C35Y": 4.0,
    "BAMLC3A0C57Y": 6.0,
    "BAMLC4A0C710Y": 8.5,
    "BAMLC7A0C1015Y": 12.5,
    "BAMLC8A0C15PY": 20.0,
}
"""ICE BofA US Corporate maturity indices and the tenor (years) each one stands for:
the middle of its bucket, 20 years for 15+."""

INVESTMENT_GRADE = frozenset({"AAA", "AA", "A", "BBB"})

VolChoice = Literal["surface", "conversion", "atm", "historical"]


@dataclass(frozen=True, slots=True)
class OptionQuote:
    """One listed call with the volatility implied by its mid price."""

    expiry: str
    strike: float
    bid: float
    ask: float
    implied_vol: float

    @property
    def mid(self) -> float:
        """Mid price ``(bid + ask) / 2``."""
        return 0.5 * (self.bid + self.ask)


def _add_years(day: date, years: int) -> date:
    """Return the same day ``years`` later (29 February becomes 28 February)."""
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Market inputs observed on ``as_of`` for one underlying."""

    ticker: str
    as_of: str
    spot: float
    dividend_yield: float
    historical_vol: float
    treasury_yields: dict[str, float]
    rate: float
    """Continuously compounded risk-free rate at the bond maturity."""
    rating: str | None
    credit_spread: float
    credit_source: str
    option_expiry: str | None
    """Longest expiry not after the bond maturity (the single-expiry vol choices)."""
    options: list[OptionQuote] = field(default_factory=list)
    """Calls, possibly on several expiries."""
    currency: str = "USD"
    rate_source: str = "US Treasury yields (Yahoo)"
    puts: list[OptionQuote] = field(default_factory=list)
    """Puts on the same expiries (empty in snapshots saved before puts were kept)."""
    dividend_history: list[tuple[str, float]] = field(default_factory=list)
    """``(ex-date, cash amount)`` of the last two years (empty in older snapshots)."""
    zero_curve: list[tuple[float, float]] = field(default_factory=list)
    """``(years, continuous zero rate)`` of the official risk-free curve (empty in
    snapshots saved before the official curves: :meth:`rate_curve` then uses
    ``treasury_yields``)."""
    credit_curve: list[tuple[float, float]] = field(default_factory=list)
    """``(years, spread)`` of the credit spread curve (:func:`credit_term_structure`;
    empty in snapshots saved before it, or with a typed spread)."""

    def spread_curve(self) -> ZeroCurve | None:
        """Credit spread curve, used as zero spreads (``None`` if not in the snapshot)."""
        return ZeroCurve.from_pairs(self.credit_curve) if self.credit_curve else None

    def projected_dividends(self, until: date) -> DividendSchedule:
        """Cash dividends going ex after ``as_of`` and up to ``until`` (years from ``as_of``).

        Every dividend of the last 365 days is repeated each year on the same day,
        with the same amount (no growth): this keeps the pattern of interim and final
        dividends. Empty without history.
        """
        start = self.valuation_date
        cutoff = start - timedelta(days=365)
        recent = [(date.fromisoformat(d), a) for d, a in self.dividend_history]
        recent = [(d, a) for d, a in recent if cutoff < d <= start and a > 0.0]
        pairs: list[tuple[float, float]] = []
        for day, amount in recent:
            k = 1
            while True:
                nxt = _add_years(day, k)
                if nxt > until:
                    break
                if nxt > start:
                    pairs.append((year_fraction(start, nxt), amount))
                k += 1
        merged: dict[float, float] = {}
        for t, a in pairs:
            merged[t] = merged.get(t, 0.0) + a
        return DividendSchedule.from_pairs(sorted(merged.items()))

    def implied_vol_at(self, strike: float) -> float:
        """Implied vol of the longest expiry at ``strike``, linear in strike, flat outside."""
        quotes = [o for o in self.options if o.expiry == self.option_expiry] or self.options
        if not quotes:
            raise ValidationError("no option quotes in the snapshot")
        strikes = np.array([o.strike for o in quotes])
        vols = np.array([o.implied_vol for o in quotes])
        order = np.argsort(strikes)
        return float(np.interp(strike, strikes[order], vols[order]))

    def rate_curve(self) -> ZeroCurve:
        """Risk-free zero curve, continuously compounded.

        The stored official curve (:attr:`zero_curve`), else the curve of the stored
        yields: Yahoo Treasuries (``USD``: 13 weeks, 5 and 10 years) or the ECB spot
        rates (``EUR``: 3 months to 10 years).
        """
        if self.zero_curve:
            return ZeroCurve.from_pairs(self.zero_curve)
        if self.currency == "EUR":
            pairs = [
                (ECB_TENORS[k], v / 100.0)
                for k, v in self.treasury_yields.items()
                if k in ECB_TENORS
            ]
        else:
            pairs = [
                (TREASURIES[k], continuous_from_bond_equivalent(v))
                for k, v in self.treasury_yields.items()
                if k in TREASURIES
            ]
        if not pairs:
            raise ValidationError("no risk-free yields in this snapshot")
        return ZeroCurve.from_pairs(pairs)

    @property
    def valuation_date(self) -> date:
        """``as_of`` as a date."""
        return date.fromisoformat(self.as_of)

    def quotes_by_expiry(self) -> dict[float, tuple[dict[float, float], dict[float, float]]]:
        """Maturity (years) → (call mids, put mids), each ``strike → mid``."""
        out: dict[float, tuple[dict[float, float], dict[float, float]]] = {}
        for book, side in ((self.options, 0), (self.puts, 1)):
            for o in book:
                t = year_fraction(self.valuation_date, date.fromisoformat(o.expiry))
                if t <= 0.0:
                    continue
                out.setdefault(t, ({}, {}))[side][o.strike] = o.mid
        return dict(sorted(out.items()))

    def implied_carry(self, *, american: bool = True, n_steps: int = 100) -> ImpliedCarry | None:
        """Equity yield ``q + b`` from put-call parity on the longest expiry with puts.

        ``None`` when the snapshot has no usable call/put pair.
        """
        for t, (calls, puts) in reversed(self.quotes_by_expiry().items()):
            if not puts:
                continue
            try:
                return implied_carry(
                    calls, puts, self.spot, t, self.rate, american=american, n_steps=n_steps
                )
            except ValidationError:
                continue
        return None

    def implied_borrow_cost(
        self, carry: ImpliedCarry | None = None, *, american: bool = True
    ) -> float | None:
        """Borrow cost ``b = max(y − q, 0)`` implied by put-call parity.

        ``q`` is the trailing dividend yield. Parity only measures ``r − y``: with
        ``r`` from the Treasury curve, the premium of the options' funding rate over
        Treasuries also lands in ``y`` and can make ``y − q`` negative, which is not a
        borrow cost; it is then floored at 0 (general collateral). ``None`` without a
        usable call/put pair.
        """
        c = carry if carry is not None else self.implied_carry(american=american)
        return None if c is None else max(c.borrow_cost(self.dividend_yield), 0.0)

    def vol_surface(
        self,
        carry: ImpliedCarry | None = None,
        *,
        american: bool = True,
        n_steps: int = 100,
    ) -> VolSurface:
        """Implied volatility surface of the snapshot's options.

        The forward uses the equity yield implied by put-call parity (``carry``, or
        computed) when puts are available, else the trailing dividend yield.
        """
        if carry is None:
            carry = self.implied_carry(american=american, n_steps=n_steps)
        y = carry.equity_yield if carry is not None else self.dividend_yield
        return VolSurface.from_quotes(
            self.quotes_by_expiry(), self.spot, self.rate, y, american=american, n_steps=n_steps
        )

    def volatility(
        self, choice: VolChoice, conversion_price: float, horizon: float | None = None
    ) -> float:
        """Volatility for pricing.

        ``surface``: calibrated surface at the conversion price and ``horizon`` (the
        bond's, see :func:`~cbresearch.calibration.convertible_horizon`; the longest
        expiry if not given). ``conversion`` / ``atm``: the longest expiry at the
        conversion price / at the money. ``historical``: one-year historical vol.
        Without listed options the implied choices fall back to the historical vol.
        """
        if choice in ("surface", "conversion", "atm") and not self.options:
            return self.historical_vol
        if choice == "surface":
            surface = self.vol_surface()
            return surface.vol(conversion_price, horizon or surface.maturities[-1])
        if choice == "conversion":
            return self.implied_vol_at(conversion_price)
        if choice == "atm":
            return self.implied_vol_at(self.spot)
        if choice == "historical":
            return self.historical_vol
        raise ValidationError(f"unknown volatility choice {choice!r}")

    def to_market_data(
        self,
        conversion_price: float,
        vol: VolChoice | float = "conversion",
        *,
        horizon: float | None = None,
        borrow_cost: float = 0.0,
    ) -> MarketData:
        """Build the flat :class:`MarketData` used by the pricers."""
        sigma = vol if isinstance(vol, float) else self.volatility(vol, conversion_price, horizon)
        return MarketData(
            spot=self.spot,
            volatility=sigma,
            rate=self.rate,
            dividend_yield=self.dividend_yield,
            credit_spread=self.credit_spread,
            borrow_cost=borrow_cost,
        )

    def save(self, path: Path) -> Path:
        """Write the snapshot as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))
        return path

    @classmethod
    def load(cls, path: Path) -> "MarketSnapshot":
        """Read a snapshot written by :meth:`save`."""
        raw: dict[str, Any] = json.loads(path.read_text())
        raw["options"] = [OptionQuote(**o) for o in raw["options"]]
        raw["puts"] = [OptionQuote(**o) for o in raw.get("puts", [])]
        raw["dividend_history"] = [(str(d), float(a)) for d, a in raw.get("dividend_history", [])]
        raw["zero_curve"] = [(float(t), float(z)) for t, z in raw.get("zero_curve", [])]
        raw["credit_curve"] = [(float(t), float(z)) for t, z in raw.get("credit_curve", [])]
        return cls(**raw)

    def with_official_curve(self, maturity_date: date) -> "MarketSnapshot":
        """Copy with the official curve of the snapshot date (``rate`` re-read at maturity).

        Used to upgrade snapshots saved before the official curves.
        """
        curve, yields, source = official_curve(self.currency, self.valuation_date)
        return replace(
            self,
            treasury_yields=yields,
            zero_curve=list(zip(curve.times, curve.rates, strict=True)),
            rate=curve.zero_rate(year_fraction(self.valuation_date, maturity_date)),
            rate_source=source,
        )

    def with_credit_curve(self, maturity_date: date) -> "MarketSnapshot":
        """Copy with the FRED credit curve of the snapshot date (:func:`fred_credit_curve`).

        ``credit_spread`` becomes its zero spread at maturity. Used to upgrade
        snapshots saved before the credit curves; needs a ``rating``.
        """
        if self.rating is None:
            raise ValidationError("the snapshot has no rating bucket")
        curve, source = fred_credit_curve(self.rating, self.valuation_date)
        if self.currency != "USD":
            source += ", US-dollar indices used as a proxy"
        return replace(
            self,
            credit_curve=curve,
            credit_spread=ZeroCurve.from_pairs(curve).zero_rate(
                year_fraction(self.valuation_date, maturity_date)
            ),
            credit_source=source,
        )


# --------------------------------------------------------------------------- helpers


def continuous_from_bond_equivalent(yield_pct: float) -> float:
    """Convert a semi-annual bond-equivalent yield in percent to continuous compounding."""
    return 2.0 * math.log1p(yield_pct / 200.0)


def interpolate_rate(yields: dict[str, float], maturity: float) -> float:
    """Continuous risk-free rate at ``maturity``, linear between Treasury tenors."""
    pts = sorted((TREASURIES[k], continuous_from_bond_equivalent(v)) for k, v in yields.items())
    tenors, rates = zip(*pts, strict=True)
    return float(np.interp(maturity, tenors, rates))


def option_implied_vols(
    quotes: list[tuple[float, float, float]],
    expiry: str,
    spot: float,
    maturity: float,
    rate: float,
    dividend_yield: float,
    *,
    max_relative_spread: float = 0.25,
    kind: OptionKind = "call",
) -> list[OptionQuote]:
    """Black–Scholes implied vols of the options ``(strike, bid, ask)`` with a usable quote.

    A first, European reading: the calibrated surface recomputes them.
    """
    out = []
    for strike, bid, ask in quotes:
        if not (bid > 0.0 and ask > bid) or (ask - bid) / (0.5 * (bid + ask)) > max_relative_spread:
            continue
        try:
            mid = 0.5 * (bid + ask)
            if kind == "call":
                vol = implied_volatility(mid, spot, strike, maturity, rate, dividend_yield)
            else:
                vol = implied_vol(
                    "put", mid, spot, strike, maturity, rate, dividend_yield, american=False
                )
        except ValidationError:
            continue
        out.append(OptionQuote(expiry, float(strike), float(bid), float(ask), vol))
    return out


def _ssl_context() -> ssl.SSLContext:
    """Default SSL context, with ``certifi``'s roots when installed (python.org builds)."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


ECB_TENORS = {"3M": 0.25, "1Y": 1.0, "2Y": 2.0, "3Y": 3.0, "5Y": 5.0, "7Y": 7.0, "10Y": 10.0}
"""Tenors read from the ECB euro-area AAA government yield curve."""


def ecb_curve() -> tuple[str, dict[str, float]]:
    """Latest ECB AAA euro-area spot rates (Svensson fit, continuous compounding, %)."""
    day, out = "", {}
    for tenor in ECB_TENORS:
        url = (
            "https://data-api.ecb.europa.eu/service/data/YC/"
            f"B.U2.EUR.4F.G_N_A.SV_C_YM.SR_{tenor}?lastNObservations=1&format=csvdata"
        )
        with urllib.request.urlopen(url, timeout=30, context=_ssl_context()) as response:
            rows = list(csv.DictReader(io.StringIO(response.read().decode())))
        day, out[tenor] = rows[-1]["TIME_PERIOD"], float(rows[-1]["OBS_VALUE"])
    return day, out


def _fallback_rate(yf: Any, currency: str, maturity: float) -> tuple[dict[str, float], float, str]:
    """Yahoo Treasury yields (USD) or seven ECB tenors (EUR), read at ``maturity``."""
    if currency == "USD":
        yields: dict[str, float] = {}
        for symbol in TREASURIES:
            closes = yf.Ticker(symbol).history(period="5d")["Close"]
            if len(closes):
                yields[symbol] = float(closes.iloc[-1])
        if not yields:
            raise ValidationError("no Treasury yields from Yahoo")
        return yields, interpolate_rate(yields, maturity), "US Treasury yields (Yahoo)"
    day, yields = ecb_curve()
    tenors = [ECB_TENORS[k] for k in yields]
    rate = float(np.interp(maturity, tenors, [v / 100.0 for v in yields.values()]))
    return yields, rate, f"ECB AAA euro-area spot curve ({day})"


def official_curve(currency: str, on: date) -> tuple[ZeroCurve, dict[str, float], str]:
    """Official risk-free curve of ``currency`` on (or just before) ``on``.

    Returns the zero curve, the raw inputs (Treasury par yields in percent, or the
    ECB Svensson parameters) and a source label. ``on`` before today reads the
    history (the ECB's dated queries are slow and sometimes time out).
    """
    if currency == "USD":
        day, par = treasury_par_yields(on)
        return bootstrap_par_curve(par), par, f"US Treasury par yield curve ({day}), bootstrapped"
    if currency == "EUR":
        latest = on >= date.today() - timedelta(days=1)
        day, params = ecb_svensson(None if latest else on)
        if day > on:
            raise ValidationError(f"ECB curve dated {day}, after {on}")
        return params.to_curve(), params.as_dict(), f"ECB AAA Svensson curve ({day})"
    raise ValidationError(f"no risk-free curve for currency {currency!r}")


def fred_latest(series: str, on: date | None = None) -> tuple[str, float]:
    """Latest ``(date, value)`` of a FRED series on or before ``on``, from its public CSV.

    ``on=None`` reads the latest value.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    with urllib.request.urlopen(url, timeout=30, context=_ssl_context()) as response:
        rows = list(csv.reader(io.StringIO(response.read().decode())))
    last = None if on is None else on.isoformat()
    for day, value in reversed(rows[1:]):
        if value not in ("", ".") and (last is None or day <= last):
            return day, float(value)
    raise ValidationError(f"no value in FRED series {series}")


def credit_term_structure(
    rating: str, level: float, market_level: float, buckets: dict[float, float]
) -> list[tuple[float, float]]:
    """Credit spread curve ``(years, spread)`` of a rating bucket.

    ``level`` is the bucket's option-adjusted spread (all maturities),
    ``market_level`` that of the investment-grade index and ``buckets`` the spreads
    of its maturity indices by tenor. The investment-grade curve is scaled to the
    bucket, ``s(t) = level · b(t) / market_level`` (spreads move in proportion
    across ratings); high yield gets the same slope in absolute terms,
    ``s(t) = max(level + b(t) − market_level, 0)``: its curves are flat or
    inverted, so a proportional slope would overstate them.
    """
    if rating not in FRED_OAS:
        raise ValidationError(f"unknown rating bucket {rating!r}")
    if not market_level > 0.0 or not buckets:
        raise ValidationError("the market spread level and the buckets are required")
    if rating in INVESTMENT_GRADE:
        return [(t, level * b / market_level) for t, b in sorted(buckets.items())]
    return [(t, max(level + b - market_level, 0.0)) for t, b in sorted(buckets.items())]


def fred_credit_curve(rating: str, on: date | None = None) -> tuple[list[tuple[float, float]], str]:
    """Credit curve of ``rating`` from FRED on (or just before) ``on``, and its source.

    Reads the bucket's OAS, the investment-grade OAS and the six maturity indices
    (:data:`FRED_OAS_TENORS`), in decimals, then :func:`credit_term_structure`.
    """
    series = FRED_OAS[rating]
    day, level = fred_latest(series, on)
    _, market = fred_latest(FRED_OAS_ALL, on)
    buckets = {t: fred_latest(code, on)[1] / 100.0 for code, t in FRED_OAS_TENORS.items()}
    curve = credit_term_structure(rating, level / 100.0, market / 100.0, buckets)
    return curve, f"FRED {series} ({day}), shaped by the ICE BofA US Corporate maturity indices"


# --------------------------------------------------------------------------- fetch


def fetch_snapshot(
    ticker: str,
    maturity_date: date,
    *,
    rating: str | None = None,
    credit_spread: float | None = None,
    currency: str = "USD",
    strike_range: tuple[float, float] = (0.6, 2.0),
    max_expiries: int = 6,
    min_days: int = 60,
) -> MarketSnapshot:
    """Download today's market inputs for ``ticker`` and a bond maturing on ``maturity_date``.

    The risk-free rate comes from US Treasuries (``USD``) or the ECB AAA curve
    (``EUR``). The credit spread is ``credit_spread`` if given (flat), else the zero
    spread at maturity of the FRED credit curve of ``rating``
    (:func:`fred_credit_curve`; US-dollar indices, a proxy for other currencies). Options are
    taken on up to ``max_expiries`` listed expiries between ``min_days`` days and the
    bond maturity (always including the longest), calls and puts, for strikes in
    ``strike_range × spot``; without options the implied vols fall back to the
    historical one.
    """
    import yfinance as yf  # optional dependency

    stock = yf.Ticker(ticker)
    history = stock.history(period="1y", auto_adjust=False).dropna(subset=["Close"])
    if history.empty:
        raise ValidationError(f"no Yahoo price history for {ticker}")
    closes = history["Close"].to_numpy(dtype=float)
    spot = float(closes[-1])
    as_of = history.index[-1].date()
    log_returns = np.diff(np.log(closes))
    historical_vol = float(np.std(log_returns, ddof=1) * math.sqrt(252.0))

    dividends = stock.dividends
    if len(dividends):
        cutoff = history.index[-1] - np.timedelta64(365, "D")
        trailing = float(dividends[dividends.index > cutoff].sum())
    else:
        trailing = 0.0
    dividend_yield = math.log1p(trailing / spot)
    two_years = history.index[-1] - np.timedelta64(730, "D")
    dividend_history = [
        (ts.date().isoformat(), float(a))
        for ts, a in dividends.items()
        if ts > two_years and float(a) > 0.0
    ]

    maturity = year_fraction(as_of, maturity_date)
    if currency not in ("USD", "EUR"):
        raise ValidationError(f"no risk-free curve for currency {currency!r}")
    try:
        curve, yields, rate_source = official_curve(currency, as_of)
        zero_curve = list(zip(curve.times, curve.rates, strict=True))
        rate = curve.zero_rate(maturity)
    except (OSError, ValidationError):  # official source unreachable: previous sources
        yields, rate, rate_source = _fallback_rate(yf, currency, maturity)
        zero_curve = []

    credit_curve: list[tuple[float, float]] = []
    if credit_spread is not None:
        spread, source = credit_spread, "user input"
    elif rating is not None:
        credit_curve, source = fred_credit_curve(rating)
        spread = ZeroCurve.from_pairs(credit_curve).zero_rate(maturity)
        if currency != "USD":
            source += ", US-dollar index used as a proxy"
    else:
        raise ValidationError("give a rating or a credit_spread")

    listed = [
        e
        for e in stock.options
        if date.fromisoformat(e) <= maturity_date
        and (date.fromisoformat(e) - as_of).days >= min_days
    ]
    expiry = listed[-1] if listed else None
    chosen = pick_expiries(listed, max_expiries)
    options: list[OptionQuote] = []
    puts: list[OptionQuote] = []
    lo, hi = strike_range[0] * spot, strike_range[1] * spot
    for exp in chosen:
        chain = stock.option_chain(exp)
        t_opt = year_fraction(as_of, date.fromisoformat(exp))
        for frame, book, kind in ((chain.calls, options, "call"), (chain.puts, puts, "put")):
            quotes = [
                (float(k), float(b), float(a))
                for k, b, a in zip(frame["strike"], frame["bid"], frame["ask"], strict=True)
                if lo <= k <= hi
            ]
            book += option_implied_vols(quotes, exp, spot, t_opt, rate, dividend_yield, kind=kind)  # type: ignore[arg-type]

    return MarketSnapshot(
        ticker=ticker,
        as_of=as_of.isoformat(),
        spot=spot,
        dividend_yield=dividend_yield,
        historical_vol=historical_vol,
        treasury_yields=yields,
        rate=rate,
        rating=rating,
        credit_spread=spread,
        credit_source=source,
        option_expiry=expiry,
        options=options,
        currency=currency,
        rate_source=rate_source,
        puts=puts,
        dividend_history=dividend_history,
        zero_curve=zero_curve,
        credit_curve=credit_curve,
    )


def pick_expiries(expiries: list[str], n: int) -> list[str]:
    """Up to ``n`` expiries spread over the list, always keeping the last one."""
    if len(expiries) <= n:
        return list(expiries)
    idx = np.unique(np.round(np.linspace(0, len(expiries) - 1, n)).astype(int))
    return [expiries[i] for i in idx]


def snapshot_path(bond_id: str, as_of: str, root: Path) -> Path:
    """Default location of a saved snapshot: ``<root>/<bond_id>_<as_of>.json``."""
    return root / f"{bond_id}_{as_of}.json"


__all__ = [
    "ECB_TENORS",
    "FRED_OAS",
    "FRED_OAS_ALL",
    "FRED_OAS_TENORS",
    "INVESTMENT_GRADE",
    "TREASURIES",
    "MarketSnapshot",
    "OptionQuote",
    "continuous_from_bond_equivalent",
    "credit_term_structure",
    "ecb_curve",
    "fetch_snapshot",
    "fred_credit_curve",
    "fred_latest",
    "interpolate_rate",
    "official_curve",
    "option_implied_vols",
    "snapshot_path",
]

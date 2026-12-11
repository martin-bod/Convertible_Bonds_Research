"""Market snapshot of a convertible's underlying from free sources.

* **Share** (Yahoo Finance, via ``yfinance``): last close, trailing dividends,
  one-year historical volatility and listed call options. Implied volatilities
  are recomputed from bid/ask mids with :func:`implied_volatility` instead of
  using the values Yahoo publishes.
* **Rates** (Yahoo Finance): US Treasury yields ``^IRX`` (13 weeks), ``^FVX``
  (5 years) and ``^TNX`` (10 years), interpolated at the bond maturity.
* **Credit** (FRED, no API key): ICE BofA US Corporate option-adjusted spread
  of the issuer's rating bucket.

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
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments.schedule import year_fraction
from cbresearch.market.market_data import MarketData
from cbresearch.market.options import implied_volatility

TREASURIES = {"^IRX": 0.25, "^FVX": 5.0, "^TNX": 10.0}
"""Yahoo Treasury yield tickers and their tenor in years."""

FRED_OAS = {
    "AAA": "BAMLC0A1CAAA",
    "AA": "BAMLC0A2CAA",
    "A": "BAMLC0A3CA",
    "BBB": "BAMLC0A4CBBB",
    "BB": "BAMLH0A1HYBB",
    "B": "BAMLH0A2HYB",
}
"""FRED series of the ICE BofA US option-adjusted spread, by rating bucket."""

VolChoice = Literal["conversion", "atm", "historical"]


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
    options: list[OptionQuote] = field(default_factory=list)
    currency: str = "USD"
    rate_source: str = "US Treasury yields (Yahoo)"

    def implied_vol_at(self, strike: float) -> float:
        """Implied volatility at ``strike``, linear in strike, flat outside the quotes."""
        if not self.options:
            raise ValidationError("no option quotes in the snapshot")
        strikes = np.array([o.strike for o in self.options])
        vols = np.array([o.implied_vol for o in self.options])
        return float(np.interp(strike, strikes, vols))

    def volatility(self, choice: VolChoice, conversion_price: float) -> float:
        """Volatility for pricing: implied at the conversion price, ATM, or historical.

        Without listed options (``options`` empty) the implied choices fall back
        to the historical volatility.
        """
        if choice in ("conversion", "atm") and not self.options:
            return self.historical_vol
        if choice == "conversion":
            return self.implied_vol_at(conversion_price)
        if choice == "atm":
            return self.implied_vol_at(self.spot)
        if choice == "historical":
            return self.historical_vol
        raise ValidationError(f"unknown volatility choice {choice!r}")

    def to_market_data(
        self, conversion_price: float, vol: VolChoice | float = "conversion"
    ) -> MarketData:
        """Build the flat :class:`MarketData` used by the pricers."""
        sigma = vol if isinstance(vol, float) else self.volatility(vol, conversion_price)
        return MarketData(
            spot=self.spot,
            volatility=sigma,
            rate=self.rate,
            dividend_yield=self.dividend_yield,
            credit_spread=self.credit_spread,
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
        return cls(**raw)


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
) -> list[OptionQuote]:
    """Implied vols of the calls ``(strike, bid, ask)`` with a usable two-sided quote."""
    out = []
    for strike, bid, ask in quotes:
        if not (bid > 0.0 and ask > bid) or (ask - bid) / (0.5 * (bid + ask)) > max_relative_spread:
            continue
        try:
            mid = 0.5 * (bid + ask)
            vol = implied_volatility(mid, spot, strike, maturity, rate, dividend_yield)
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


def fred_latest(series: str) -> tuple[str, float]:
    """Latest ``(date, value)`` of a FRED series, from its public CSV."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    with urllib.request.urlopen(url, timeout=30, context=_ssl_context()) as response:
        rows = list(csv.reader(io.StringIO(response.read().decode())))
    for day, value in reversed(rows[1:]):
        if value not in ("", "."):
            return day, float(value)
    raise ValidationError(f"no value in FRED series {series}")


# --------------------------------------------------------------------------- fetch


def fetch_snapshot(
    ticker: str,
    maturity_date: date,
    *,
    rating: str | None = None,
    credit_spread: float | None = None,
    currency: str = "USD",
    strike_range: tuple[float, float] = (0.6, 2.0),
) -> MarketSnapshot:
    """Download today's market inputs for ``ticker`` and a bond maturing on ``maturity_date``.

    The risk-free rate comes from US Treasuries (``USD``) or the ECB AAA curve
    (``EUR``). The credit spread is ``credit_spread`` if given, else the FRED OAS
    of ``rating`` (US-dollar indices, a proxy for other currencies). Options are
    taken from the longest listed expiry not after the bond maturity, for strikes
    in ``strike_range × spot``; without options the implied vols fall back to the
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

    maturity = year_fraction(as_of, maturity_date)
    yields: dict[str, float] = {}
    if currency == "USD":
        for symbol in TREASURIES:
            closes_t = yf.Ticker(symbol).history(period="5d")["Close"]
            if len(closes_t):
                yields[symbol] = float(closes_t.iloc[-1])
        if not yields:
            raise ValidationError("no Treasury yields from Yahoo")
        rate = interpolate_rate(yields, maturity)
        rate_source = "US Treasury yields (Yahoo)"
    elif currency == "EUR":
        day, yields = ecb_curve()
        tenors = [ECB_TENORS[k] for k in yields]
        rate = float(np.interp(maturity, tenors, [v / 100.0 for v in yields.values()]))
        rate_source = f"ECB AAA euro-area spot curve ({day})"
    else:
        raise ValidationError(f"no risk-free curve for currency {currency!r}")

    if credit_spread is not None:
        spread, source = credit_spread, "user input"
    elif rating is not None:
        series = FRED_OAS[rating]
        day, value = fred_latest(series)
        spread, source = value / 100.0, f"FRED {series} ({day})"
        if currency != "USD":
            source += ", US-dollar index used as a proxy"
    else:
        raise ValidationError("give a rating or a credit_spread")

    expiries = [e for e in stock.options if date.fromisoformat(e) <= maturity_date]
    options: list[OptionQuote] = []
    expiry = expiries[-1] if expiries else None
    if expiry is not None:
        calls = stock.option_chain(expiry).calls
        lo, hi = strike_range[0] * spot, strike_range[1] * spot
        quotes = [
            (float(k), float(b), float(a))
            for k, b, a in zip(calls["strike"], calls["bid"], calls["ask"], strict=True)
            if lo <= k <= hi
        ]
        t_opt = year_fraction(as_of, date.fromisoformat(expiry))
        options = option_implied_vols(quotes, expiry, spot, t_opt, rate, dividend_yield)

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
    )


def snapshot_path(bond_id: str, as_of: str, root: Path) -> Path:
    """Default location of a saved snapshot: ``<root>/<bond_id>_<as_of>.json``."""
    return root / f"{bond_id}_{as_of}.json"


__all__ = [
    "ECB_TENORS",
    "FRED_OAS",
    "TREASURIES",
    "MarketSnapshot",
    "OptionQuote",
    "continuous_from_bond_equivalent",
    "ecb_curve",
    "fetch_snapshot",
    "fred_latest",
    "interpolate_rate",
    "option_implied_vols",
    "snapshot_path",
]

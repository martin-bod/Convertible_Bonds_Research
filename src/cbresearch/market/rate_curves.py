r"""Official risk-free curves: US Treasury par yields and the ECB Svensson curve.

US Treasury (``USD``)
---------------------
The US Treasury publishes every business day its *Daily Treasury Par Yield Curve*:
par yields (semi-annual, bond-equivalent, in percent) at 1, 1.5, 2, 3, 4 and 6
months and 1, 2, 3, 5, 7, 10, 20 and 30 years, read off the most recently auctioned
securities. :func:`bootstrap_par_curve` turns them into continuous zero rates:

* up to 6 months there is no coupon before maturity: ``P(t) = (1 + y/2)^{−2t}``;
* beyond, par yields are interpolated linearly on the semi-annual grid
  ``t_k = k/2`` and each par bond prices at 1:
  ``(y_k/2)·Σ_{i≤k} P(t_i) + P(t_k) = 1``, solved for ``P(t_k)`` in turn.

ECB (``EUR``)
-------------
The ECB fits a Svensson model to AAA-rated euro-area government bonds and publishes
its six parameters every day. The spot rate (continuously compounded, percent) is

.. math::

    z(m) = β_0 + β_1 \frac{1 − e^{−m/τ_1}}{m/τ_1}
         + β_2 \Big(\frac{1 − e^{−m/τ_1}}{m/τ_1} − e^{−m/τ_1}\Big)
         + β_3 \Big(\frac{1 − e^{−m/τ_2}}{m/τ_2} − e^{−m/τ_2}\Big),

which reproduces the ECB's published spot rates exactly. :class:`SvenssonParams`
samples it on a grid from 1 month to 30 years.

Both downloads are plain CSV files that need no API key. The parsers are separate
from the downloads so that they can be tested offline.
"""

import csv
import io
import math
import ssl
import time
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np

from cbresearch.core.exceptions import ValidationError
from cbresearch.market.curves import ZeroCurve

UST_PAR_TENORS: dict[str, float] = {
    "1 Mo": 1 / 12,
    "1.5 Month": 1.5 / 12,
    "2 Mo": 2 / 12,
    "3 Mo": 3 / 12,
    "4 Mo": 4 / 12,
    "6 Mo": 6 / 12,
    "1 Yr": 1.0,
    "2 Yr": 2.0,
    "3 Yr": 3.0,
    "5 Yr": 5.0,
    "7 Yr": 7.0,
    "10 Yr": 10.0,
    "20 Yr": 20.0,
    "30 Yr": 30.0,
}
"""Columns of the Treasury par yield curve CSV and their maturity in years."""

UST_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
ECB_SVENSSON_KEYS = ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")
ECB_URL = (
    "https://data-api.ecb.europa.eu/service/data/YC/"
    "B.U2.EUR.4F.G_N_A.SV_C_YM.{keys}?{period}&format=csvdata"
)
SAMPLE_TENORS: tuple[float, ...] = (
    *(k / 12 for k in range(1, 6)),  # monthly to 5 months
    *(0.25 * k for k in range(2, 8)),  # quarterly to 1.75 years
    *(0.5 * k for k in range(4, 10)),  # half-yearly to 4.5 years
    *(float(y) for y in range(5, 31)),  # yearly to 30 years
)
"""Grid on which the Svensson curve is sampled (years): finer where it bends most."""


# --------------------------------------------------------------------------- Treasury


def bootstrap_par_curve(par_yields: Mapping[str, float]) -> ZeroCurve:
    """Continuous zero curve from Treasury par yields (``column → percent``).

    Unknown columns and missing values are ignored; at least one tenor is needed.
    Pillars: the tenors up to 6 months, then every half year to the longest tenor.
    """
    pts = sorted(
        (UST_PAR_TENORS[k], v / 100.0)
        for k, v in par_yields.items()
        if k in UST_PAR_TENORS and math.isfinite(v)
    )
    if not pts:
        raise ValidationError("no Treasury par yield to build a curve from")
    tenors = np.array([t for t, _ in pts])
    yields = np.array([y for _, y in pts])
    pairs: list[tuple[float, float]] = [
        (t, 2.0 * math.log1p(y / 2.0)) for t, y in pts if t < 0.5 - 1e-9
    ]
    last = float(tenors[-1])
    n = round(last * 2.0)
    if n >= 1:
        dfs: list[float] = []
        for k in range(1, n + 1):
            t = 0.5 * k
            c = float(np.interp(t, tenors, yields)) / 2.0
            # k = 1 (6 months): only the coupon and the face at maturity
            p = (1.0 - c * sum(dfs)) / (1.0 + c)
            if p <= 0.0:
                raise ValidationError("par yields imply a non-positive discount factor")
            dfs.append(p)
            pairs.append((t, -math.log(p) / t))
    return ZeroCurve.from_pairs(pairs)


def parse_treasury_csv(text: str, on_or_before: date) -> tuple[date, dict[str, float]]:
    """Latest row of a Treasury par yield CSV dated on or before ``on_or_before``."""
    best: tuple[date, dict[str, float]] | None = None
    for row in csv.DictReader(io.StringIO(text)):
        raw = (row.get("Date") or "").strip()
        try:
            day = datetime.strptime(raw, "%m/%d/%Y").date()
        except ValueError:
            continue
        if day > on_or_before or (best is not None and day <= best[0]):
            continue
        values: dict[str, float] = {}
        for key in UST_PAR_TENORS:
            cell = (row.get(key) or "").strip()
            if cell:
                try:
                    values[key] = float(cell)
                except ValueError:
                    continue
        if values:
            best = (day, values)
    if best is None:
        raise ValidationError(f"no Treasury par yields on or before {on_or_before}")
    return best


def treasury_par_yields(on_or_before: date) -> tuple[date, dict[str, float]]:
    """Download the Treasury par yields of the last business day up to ``on_or_before``."""
    for year in (on_or_before.year, on_or_before.year - 1):
        text = _get(UST_URL.format(year=year))
        try:
            return parse_treasury_csv(text, on_or_before)
        except ValidationError:
            continue  # early January: the last curve is in the previous year's file
    raise ValidationError(f"no Treasury par yields on or before {on_or_before}")


# --------------------------------------------------------------------------- ECB


@dataclass(frozen=True, slots=True)
class SvenssonParams:
    """Parameters of the ECB Svensson curve (betas in percent, taus in years)."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    def __post_init__(self) -> None:
        if not (self.tau1 > 0.0 and self.tau2 > 0.0):
            raise ValidationError("Svensson taus must be positive")

    def zero_rate(self, maturity: float) -> float:
        """Spot rate at ``maturity`` years, continuously compounded, as a decimal."""
        m = max(maturity, 1e-6)
        a, b = m / self.tau1, m / self.tau2
        f1 = -math.expm1(-a) / a
        f2 = -math.expm1(-b) / b
        z = (
            self.beta0
            + self.beta1 * f1
            + self.beta2 * (f1 - math.exp(-a))
            + self.beta3 * (f2 - math.exp(-b))
        )
        return z / 100.0

    def to_curve(self, tenors: tuple[float, ...] = SAMPLE_TENORS) -> ZeroCurve:
        """Zero curve sampled at ``tenors``."""
        return ZeroCurve(tenors, tuple(self.zero_rate(t) for t in tenors))

    def as_dict(self) -> dict[str, float]:
        """Parameters keyed as in the ECB series (``BETA0`` … ``TAU2``)."""
        return dict(
            zip(
                ECB_SVENSSON_KEYS,
                (self.beta0, self.beta1, self.beta2, self.beta3, self.tau1, self.tau2),
                strict=True,
            )
        )

    @classmethod
    def from_dict(cls, values: Mapping[str, float]) -> "SvenssonParams":
        """Build from ``BETA0`` … ``TAU2``."""
        missing = [k for k in ECB_SVENSSON_KEYS if k not in values]
        if missing:
            raise ValidationError(f"missing Svensson parameters: {', '.join(missing)}")
        return cls(*(float(values[k]) for k in ECB_SVENSSON_KEYS))


def parse_ecb_svensson_csv(text: str) -> tuple[date, SvenssonParams]:
    """Parameters and date from an ECB CSV with the six Svensson series (latest date)."""
    by_day: dict[str, dict[str, float]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        key = (row.get("KEY") or "").rsplit(".", 1)[-1]
        day = (row.get("TIME_PERIOD") or "").strip()
        value = (row.get("OBS_VALUE") or "").strip()
        if key in ECB_SVENSSON_KEYS and day and value:
            by_day.setdefault(day, {})[key] = float(value)
    complete = sorted(d for d, v in by_day.items() if len(v) == len(ECB_SVENSSON_KEYS))
    if not complete:
        raise ValidationError("the ECB file has no complete set of Svensson parameters")
    day = complete[-1]
    return date.fromisoformat(day), SvenssonParams.from_dict(by_day[day])


def ecb_svensson(on_or_before: date | None = None) -> tuple[date, SvenssonParams]:
    """Download the ECB Svensson parameters (latest, or the last up to a date)."""
    if on_or_before is None:
        period = "lastNObservations=1"
    else:
        start = on_or_before - timedelta(days=31)  # holidays: look back a month
        period = f"startPeriod={start.isoformat()}&endPeriod={on_or_before.isoformat()}"
    url = ECB_URL.format(keys="+".join(ECB_SVENSSON_KEYS), period=period)
    return parse_ecb_svensson_csv(_get(url))


# --------------------------------------------------------------------------- helpers


def _get(url: str, attempts: int = 3, timeout: float = 30.0) -> str:
    """GET ``url`` as text, retrying on network errors (the ECB API is sometimes slow)."""
    try:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    error: OSError | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=timeout, context=context) as response:
                body: bytes = response.read()
            return body.decode("utf-8-sig")
        except OSError as exc:  # URLError and timeouts are OSErrors
            error = exc
            time.sleep(1.0 + attempt)
    assert error is not None
    raise error


__all__ = [
    "ECB_SVENSSON_KEYS",
    "SAMPLE_TENORS",
    "UST_PAR_TENORS",
    "SvenssonParams",
    "bootstrap_par_curve",
    "ecb_svensson",
    "parse_ecb_svensson_csv",
    "parse_treasury_csv",
    "treasury_par_yields",
]

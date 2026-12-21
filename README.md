# cbresearch

A Python quantitative research library for **convertible bond pricing**. It prioritises
mathematical correctness, numerical stability, convergence and reproducibility.

## Scope — Version 1 (classical models)

| # | Model | Module |
|---|-------|--------|
| 1 | Bond floor (straight-bond investment value) | `cbresearch.pricing.bond` |
| 2 | Black–Scholes approximation (bond floor + κ·call) | `cbresearch.pricing.black_scholes` |
| 3 | Cox–Ross–Rubinstein binomial tree | `cbresearch.pricing.trees` |
| 4 | Trinomial tree | `cbresearch.pricing.trees` |
| 5 | Tsiveriotis–Fernandes binomial model | `cbresearch.pricing.tsiveriotis_fernandes` |
| 6 | Tsiveriotis–Fernandes PDE (Crank–Nicolson) | `cbresearch.pricing.tsiveriotis_fernandes` |
| 7 | Greeks: Delta, Gamma, Vega, Theta, Rho (+ credit-spread sensitivity) | `cbresearch.risk` |

## Credit models — Version 2

| # | Model | Module |
|---|-------|--------|
| 8 | AFV (2003) hedge model: Poisson default, share jump η, recovery R of the face or of the bond component, hazard rate p(S) = p0 (S/S_ref)^α | `cbresearch.pricing.credit` |
| 8b | Least-squares Monte Carlo (Longstaff–Schwartz) under the hedge model: soft call and contingent conversion on 20 of 30 trading days, full dividend protection by conversion-ratio adjustment | `cbresearch.pricing.monte_carlo` |

## Hedging and calibration — Version 3

| # | Tool | Module |
|---|------|--------|
| 9 | Delta-hedge simulator: value surface from one PDE solve, GBM scenarios with optional Poisson default, carry, borrow fee, trading costs, exercise, P&L attribution (theta, gamma, carry, costs, default) and break-even volatility | `cbresearch.hedging` |
| 10 | Calibration: implied volatility surface from listed calls and puts (American CRR), equity carry and borrow cost from put-call parity, volatility of a convertible (conversion price, bond horizon), volatility / spread / hazard rate implied by a market price | `cbresearch.calibration` |
| 11 | Contract clauses: contingent conversion (stock price trigger until the free conversion date) in every pricer, make-whole table (extra shares on conversion after a call, fundamental change scenario) | `cbresearch.instruments.clauses`, `cbresearch.pricing.events` |
| 12 | Discrete cash dividends: jump condition in the PDEs, escrowed model (Beneder–Vorst volatility) in the trees and closed forms, dividend protection, forecasts from the snapshot history, dividends in the hedge simulator | `cbresearch.market.dividends` |
| 13 | Rate and credit term structures: zero curves (piecewise-flat forwards), forward rate and spread per time step in the PDEs, trees and Monte Carlo, bond floor on the curves, parallel-shift Rho, official risk-free curves in the snapshots (US Treasury par yield curve bootstrapped, ECB Svensson curve), credit curve per rating bucket from the FRED ICE BofA maturity indices | `cbresearch.market.curves`, `cbresearch.market.rate_curves` |
| 14 | Local volatility: Dupire from the calibrated surface (quadratic smiles, smooth wings, standardised-moneyness extrapolation), σ(S, t) in the TF and hedge-model PDEs and Monte Carlo | `cbresearch.calibration.local_vol`, `cbresearch.market.local_vol` |
| 15 | Joint calibration of volatility and credit: σ, p0 and α of the hedge model with total default fitted to the option smile and the credit spread (European calls by PDE under default risk), equity-implied credit spread | `cbresearch.calibration.joint` |
| 16 | Heston stochastic volatility: European prices (characteristic function, Lewis integral), calibration to every expiry of the surface, convertibles by Monte Carlo (full truncation, variance in the exercise regression) | `cbresearch.market.heston`, `cbresearch.calibration.heston` |

```python
from cbresearch.hedging import ValueSurface, simulate_paths, hedge_times, delta_hedge, HedgeCosts

surface = ValueSurface.from_pde(bond, market)  # TF PDE by default
paths = simulate_paths(
    market.spot,
    hedge_times(1.0),
    volatility=0.30,
    drift=market.rate - market.equity_yield,
    n_paths=2000,
    seed=1,
)
delta_hedge(
    surface, bond, market, paths, purchase_price=98.5, costs=HedgeCosts(share_cost_bps=5)
).summary()
```

### Three quantities that must not be confused

* **Bond floor B** — present value, at the risky rate r + r_c, of *all* contractual cash flows
  assuming conversion never happens. It does not depend on S, and it is **not** a component of V.
* **TF cash component C(S, t)** — present value, at r + r_c, of the cash actually received under
  the optimal policy (coupons before conversion, redemption, put or call cash).
* **TF equity component E(S, t) = V − C** — present value, at r, of the shares received on
  conversion.

## Installation (development)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Quality checks

```bash
ruff check . && ruff format --check .
mypy
pytest -m "not slow"      # fast suite
pytest -m slow            # convergence and cross-model validation
```

## Conventions

* Prices are **dirty**, per **100 nominal**, unless stated otherwise.
* Calls and puts are exercised at the dirty price (clean + accrued). At a coupon date before
  maturity, rights are exercised **ex-coupon** and the coupon is always paid. At maturity the
  payoff is `max(κS, F + final coupon)`.
* Holders forfeit accrued interest on conversion (configurable per bond).
* TF models book a call as **equity** by default (original TF convention); `call_treatment="cash"`
  books it in the cash component.
* Time is measured in **year fractions** (ACT/365F when converted from dates).
* Rates are continuously compounded. `MarketData` takes flat `rate` / `credit_spread`, or
  term structures `rate_curve` / `credit_curve` (`ZeroCurve`, set with `with_curves`).
* Greeks units: Delta per unit of S, Gamma per unit of S², Vega per 1 vol point,
  Rho and credit sensitivity per 1 bp, Theta per calendar day.

## Validation

Besides analytic anchors (Black–Scholes limits, the TF European closed form), the test suite
reproduces the benchmark of Ayache, Forsyth and Vetzal (2003), *The Valuation of Convertible
Bonds With Credit Risk*, Tables 2-4: no-default value 125.9529, TF value 123.9705, and the
hedge model with partial default (124.9178) and total default (122.7316).
190 frozen values (`tests/regression/golden_values.json`) guard every engine against any
unintended change.

The full convergence study (observed orders, AFV comparison, Greeks across engines) is in
[`docs/research/validation_report.md`](docs/research/validation_report.md). To reproduce it:

```bash
PYTHONPATH=src python scripts/convergence_report.py           # about 35 s
PYTHONPATH=src python scripts/convergence_report.py --quick   # smoke run
```

## Desktop pricer (GUI)

```bash
pip install -e ".[gui]"
cbresearch-gui            # or: python -m cbresearch.gui
```

Enter the contract (coupons, call, put, conversion style) and the market, choose a model
(Black–Scholes approximation, TF closed form, CRR, trinomial, TF trees, TF PDE, AFV hedge
model) and press
**Price**: the bottom-left panel shows the price, bond floor, TF cash and equity components,
premiums and all inputs. **Greeks** then fills the bottom-right panel, one tab per Greek with
its profile against the share price, and the *Hedging* tab simulates the delta-hedged book
(long the bond, short Δ shares) at a realised volatility: P&L distribution, attribution
and break-even volatility, in a results window. Examples (canonical contracts, AFV
benchmark) can be loaded from the *Example* list.

### Real convertibles: CB Pricer Arb

```bash
pip install -e ".[gui,market]"
cbresearch-arb            # or: python -m cbresearch.gui.arb
```

Pick a bond of [`library/`](library/README.md) in the drop-down list: its terms come from
the term sheet and the market inputs from a saved snapshot in `data/market`, or from
*Download today* (Yahoo Finance + FRED). The models, result panel and Greeks are those of
`cbresearch-gui`; the hedge simulation buys the bond at the market price when one is
typed. Enter a market price to see whether the bond is rich or cheap, with its
implied volatility and implied credit spread. Hand-set inputs (borrow cost, hedge-model
η, R, α, …) are kept as named parameter sets in `library/params/<id>.json`
(*Load / Save / Save as / Delete*).

**User guide:** [`docs/guide/user_guide.md`](docs/guide/user_guide.md)
(French: [`user_guide_fr.md`](docs/guide/user_guide_fr.md)): every input, where it comes
from, how to calibrate it and where it is saved.

## Documentation and notebooks

* [`docs/theory/`](docs/theory/index.md): one note per model (conventions, bond floor,
  Black–Scholes approximation, CRR, trinomial, Tsiveriotis–Fernandes, TF PDE, Greeks,
  convergence, AFV hedge model, delta hedging, calibration, contract clauses, discrete dividends, Monte Carlo,
  term structures, local volatility).
* `notebooks/00_introduction/00_model_comparison.ipynb`: all models side by side, and why their
  prices differ (contract features, credit treatment, numerical error).
* `notebooks/01_*` to `notebooks/06_*`, `notebooks/08_credit_models/` and
  `notebooks/12_risk_and_hedging/`: one notebook per model. They only call the library and
  use the canonical contracts of `cbresearch.examples`. Install the extras with
  `pip install -e ".[notebooks]"`.

## Repository layout

```
src/cbresearch/   library code
tests/            unit, integration, regression tests and fixtures
docs/theory/      mathematical notes, one per model
docs/research/    validation reports
notebooks/        research notebooks (they call the library; no pricing logic inside)
research_papers/  reference literature
scripts/          reproducible validation and figure-generation scripts
```

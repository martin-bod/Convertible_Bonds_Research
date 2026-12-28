# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Hedging tab: **Heston world**. The share paths follow the calibrated Heston model
  (`simulate_paths(..., heston=)`, full truncation Euler, variances kept in
  `SpotPaths.variances`), while the bond stays marked and hedged at the flat pricing
  vol (`HedgeInputs.heston_world`). The report gives the Heston parameters and the
  spread of the realised vol over the paths. The P&L dispersion of the flat-vol Delta
  hedge goes from 0.19 to 1.28 on BABA 0% 2032 (×1.7 on AMZN, ×2.6 on MSTR). Theory
  note 10.
- Monte Carlo control variate (`MonteCarloPricer(control_variate=True)`, the
  default): the conversion shares stopped at the bond's exercise time have a known
  mean, κS0. The regressions fit the time value against them and the price is
  corrected with them. On ASTS 1.625% 2034 (σ = 99%) the price over seeds goes from
  78.9 ± 1.5 to 80.44 ± 0.06 at 20,000 paths (hazard PDE 81.1). The Delta goes from
  ± 0.32 to ± 0.01 and the Vega from ± 0.15 to ± 0.006, at the same cost. Theory
  note 14.
- GUI: the Monte Carlo Gamma is labelled as noise, not usable, in the Greeks summary.
- GitHub workflow *Snapshots* (`.github/workflows/snapshots.yml`): every Friday at
  21:00 UTC, and on demand, it runs `scripts/refresh_snapshots.py` and commits the
  new `data/market/` files, so cb-watch's evening brief prices from fresh data. A
  failed bond is skipped, the others are committed, and the run is marked failed.

- CB Pricer Arb: **Credit Delta (α model)** button (after *Price*). It shows the TF,
  α = 0 and α Deltas, the α part, ∂Δ/∂α, the default intensity at the spot, h_J,
  h_MV and the jump left to hedge apart (`library_service.credit_delta_rows`). The
  term sheet's desk α fills the α field when a bond is selected (`default_model`),
  and the term panel shows the α source.

- Minimum-variance hedge under default. `hedging.JumpAwareHedge` gives
  `h_MV = (σ² V_S + p η² h_J) / (σ² + p η²)`, the weighted mean of the model Delta
  and the jump-to-default hedge `h_J = (V − V_D)/(η S)`, or `h_J` alone. Any such
  rule plugs into `delta_hedge(..., hedge_surface=)` (protocol `DeltaSource`).
  `compare_hedges` accepts `MinVariance(pricer)` hedgers, and
  `credit_hedgers(..., jump_aware=True)` adds both. With world α = −1.5, `h_MV` cuts
  the P&L dispersion by 30–50 % from the model Delta. The cost: shorting more shares
  than the conversion ratio out of the money, and a ten times noisier P&L without
  default. Theory note 10.

- Theory note 19, *The alpha model*: credit Delta, calibration of α, hedge study and
  minimum-variance hedge in one chapter.

- Credit hedge study. `delta_hedge(..., hedge_surface=)` takes the Delta from
  another model while the bond stays marked on the first. `hedging.compare_hedges`
  hedges along paths of a world with p(S) = p0 (S/S_ref)^α, using several
  hedgers' Deltas on common paths (`credit_hedgers`: TF, α = 0, the world's α,
  other α). `scripts/credit_hedge_study.py` prints the tables. With world α = −1.5
  at spot 40, the world's Delta cuts the P&L dispersion by 30 % (75 % without
  default) against TF. An α wrong by 0.5 keeps part of the gain. The model Delta is
  not the minimum-variance hedge once the default jump is counted. Theory note 10.

- Credit part of the Delta. `cbresearch.risk.credit_delta` solves the TF PDE and the
  hedge-model PDE with α = 0 and with α on one grid, and returns `CreditDelta`: the
  three Deltas, the α part `Δ(α) − Δ(α = 0)` (the short put sliding down with the
  share) and `∂Δ/∂α`. On the AFV bond at spot 40 with α = −1.2, the hedge is 0.36
  share against 0.035 for TF. Theory note 9.

- Prior on α and desk α. `calibrate_hazard_model(..., alpha_prior=, alpha_weight=)`
  pulls α towards a prior (default −1, weight 0.2: a gap of 1 costs 0.2 vol point per
  strike), because the smile alone leaves α in a flat valley. The term sheet field
  `credit_model.alpha` (`TermSheet.desk_alpha`) fixes α. The library joint fit uses
  the desk value, otherwise the prior, and adds the free fit for comparison
  (`JointFit.free`, `JointFit.alpha_source`). Theory note 17.

- Greeks under Heston. `cbresearch.risk.heston_greeks` bumps the Monte Carlo with
  common random numbers and attaches `Greeks.heston` (`HestonGreeks`): the Vega split
  into short (√v0) and long-run (√θ) volatility, whose sum is the parallel Vega; the
  sensitivities to ρ and ξ; and the minimum-variance Delta `Δ + ρξ/S · ∂V/∂v0`.
  `HestonParameters.bumped` moves one parameter at a time. The GUI uses it for
  *Monte Carlo* under Heston and adds six rows to the Greek summary. Checked against
  the closed form of a European zero-coupon convertible (bond + κ Heston calls). On
  the five-year example the minimum-variance Delta is 6 points of the conversion
  shares below the model Delta. The ρ and ξ sensitivities are noisy at 20,000 paths.
  Theory note `docs/theory/18_heston.md`.

- Heston and default calibrated together. `calibrate_heston(..., credit_spread=,
  recovery=, credit_weight=)` fits the five Heston parameters and a constant default
  intensity with a jump to zero. Calls are the Heston call at the rate `r + p`, still in
  closed form (`heston_smile(..., hazard=)`). The spread anchor is the same as in
  `calibration.joint`. CB Pricer Arb: the button is now *Fit default to smile + spread*.
  With the Heston volatility choice it fits Heston and the default on every expiry,
  then puts Monte Carlo, η = 1, α = 0, the fitted parameters and the spread `p (1 − R)`
  in the form; otherwise it runs the hedge-model fit as before. On the snapshots of
  2026-12-21 the fit error barely moves, the default takes over part of the skew (ρ
  towards 0), the ASTS fit is no longer degenerate, and the double count it removes is
  worth 0.15–0.45 per 100 (AMZN, MSTR, BABA).
- Heston stochastic volatility. `cbresearch.market.HestonParameters` (Feller check,
  average variance, Vega `shifted`) and `MarketData.heston` (not together with
  `local_vol`; Vega bumps move √v0 and √θ). `cbresearch.calibration.heston` computes
  European calls by the characteristic function in the "little trap" form and Lewis's
  integral (`heston_call_prices`, `heston_smile`); `calibrate_heston` fits every
  expiry of the surface. The Monte Carlo simulates the variance by full truncation
  Euler, correlated with the share and in antithetic pairs, and uses it as a regression
  state of the exercise rule. CB Pricer Arb: volatility choice *Heston (calibrated
  surface, Monte Carlo only)*, with the fit in the snapshot details. On the snapshots of
  2026-12-21 the fit is 0.6–1.2 vol points RMS over six expiries for AMZN, MSTR and BABA
  (a flat vol: 1.7–4.3); the ASTS fit is degenerate. Theory note
  `docs/theory/18_heston.md`.
- Joint calibration of volatility and credit, `cbresearch.calibration.joint`. The hedge
  model with total default (η = 1) prices the listed options too. European calls are
  solved by a PDE with the hazard `p(S) = p0 (S/S_ref)^α` in the drift and the
  discounting, all strikes at once (`hazard_call_prices`, `hazard_smile`); puts follow
  by parity. `calibrate_hazard_model` fits `(σ, p0, α)` to the smile and the credit
  spread (`credit_weight`: 0 gives the credit implied by the options alone).
  CB Pricer Arb: a *Fit default to smile + spread* button fits the expiry nearest
  to the bond's horizon. It puts the hedge-model PDE, η = 1, the fitted σ and α and the
  spread `p0 (1 − R)` in the form, and shows the fit and the equity-implied spread. On
  the snapshots of 2026-12-21 the smile is fitted within 0.2–0.4 vol point (a flat vol:
  1–2.4). The diffusion σ is 1 to 7 points below the surface's, because pricing the
  hedge model with the surface vol counts the default risk twice (ASTS: 96.57 against
  91.28 after the fit). Theory note `docs/theory/17_joint_calibration.md`.
- Credit spread curves from data. `fetch_snapshot` builds a curve for the rating bucket
  from FRED (`fred_credit_curve`, `credit_term_structure`). Its level is the bucket's
  ICE BofA OAS. Its shape comes from the six ICE BofA US Corporate maturity indices
  (1–3, 3–5, 5–7, 7–10, 10–15, 15+ years): the curve is scaled to the bucket for
  investment grade and keeps the absolute slope for high yield. `credit_spread` is now
  the curve's zero spread at the bond maturity, no longer the all-maturity OAS.
  `MarketSnapshot.credit_curve`, `spread_curve`, `with_credit_curve`; `fred_latest`
  reads a past date; new `CCC` bucket. CB Pricer Arb: the *Rates* menu choice is now
  *Curves (snapshot: risk-free and credit)*. It attaches the credit curve too, shifted
  so that its spread at maturity is the form's value; parameter sets saved with the old
  label still load. The snapshot details show the curve. A FRED refusal carries the
  previous curve over. `scripts/refresh_credit_curves.py` adds the curve of their date
  to saved snapshots; the ten snapshots of the repository now carry it (on 2026-12-21,
  the AA bucket runs from 0.50% at 2 years to 0.82% at 8.5 years).
- Hedging scenarios. *Hedging* tab: **share drift** (real-world expected return, blank
  for the risk-neutral `r − q − b`), **implied vol shock** (vol points) at a **shock
  date** (blank: mid-horizon) and **realised vol after** the shock. On the shock date
  the bond is re-marked on a second value surface solved at the shocked volatility,
  and from then on it is hedged and exercised on that surface; the jump of the mark is
  a new **vega** component of the P&L attribution (the components still add up to the
  P&L exactly). Library: `simulate_paths` takes a realised volatility per step
  (`volatility` array), `delta_hedge(..., remark=Remark(time, surface))`,
  `HedgeInputs.vol_shock`, `shock_time`, `realised_vol_after`.
- `scripts/refresh_snapshots.py`: downloads today's snapshot of every bond of the library
  (or the ones named) and prints the option count, the expiries kept in the surface, the
  borrow cost and the credit spread source. The five snapshots of 2026-12-21 are the
  first with calls and puts on six expiries (the earlier ones, downloaded before the
  calibration release, had calls on one expiry): the surfaces and Dupire local
  volatilities now have a real term structure, with no clipped point, and European
  options priced in local vol match the smoothed surface within 0.2 vol point.
- `download_snapshot` (and *Download today* in the GUI): when FRED refuses the request
  (HTTP 403, as it now does for some automated clients), the credit spread of the latest
  saved snapshot is carried over and `credit_source` says so.
- Local volatility: `cbresearch.calibration.dupire_local_vol` builds `σ(S, t)` from the
  calibrated implied surface with Dupire's formula in total variance (quadratic smile
  per expiry, smooth bounded `tanh` wings, smile held in standardised moneyness `k/√T`
  beyond the last expiry, analytic derivatives, clipping counted).
  `cbresearch.market.LocalVolSurface` (grid in log-moneyness and time, follows the
  forward, parallel `shifted`); `MarketData.local_vol` and `vol_at`; volatility bumps
  shift it. The finite-difference operator takes a volatility per node; the TF and
  hedge-model PDEs and Monte Carlo use `σ(S, t)`, the trees and closed forms the flat σ.
  CB Pricer Arb: *Local volatility (Dupire, calibrated surface)* volatility choice
  (shifted to the form's σ); the results show whether the model uses it. Theory note
  `docs/theory/16_local_volatility.md`.
- Official risk-free curves `cbresearch.market.rate_curves`: US Treasury par yield curve
  (14 tenors, 1 month to 30 years, bootstrapped to continuous zero rates) and ECB AAA
  Svensson curve (six daily parameters, sampled from 1 month to 30 years). Snapshots
  store the curve (`MarketSnapshot.zero_curve`, raw inputs in `treasury_yields`) and
  `rate` is its zero rate at maturity; the Yahoo Treasuries and seven ECB tenors remain
  as a fallback. `MarketSnapshot.with_official_curve` and
  `scripts/refresh_rate_curves.py` upgrade saved snapshots (the five snapshots of the
  repository now carry the official curve of their date).
- Rate and credit term structures `cbresearch.market.curves`: `ZeroCurve` (linear in
  `z(t)·t`, piecewise-flat forwards, flat zero rate outside the pillars; `shifted`,
  `rolled`), `SpreadedCurve`, `TermStructure` protocol. `MarketData.rate_curve` /
  `credit_curve` (`with_curves`, `forward_rates`, `forward_spreads`, `flattened`);
  bumps shift the curves in parallel. The TF and hedge-model PDEs, the trees (level
  drifts and discount factors), Monte Carlo and the hedging simulator use the forward
  rate and spread (hazard) of each time step; the bond floor and the TF closed form
  discount on the curves; the Black–Scholes approximation prices the call at the
  maturity zero rates. Without curves prices are unchanged.
  `MarketSnapshot.rate_curve()` (Treasuries or ECB yields of the snapshot); CB Pricer Arb
  *Rates* choice (flat or risk-free curve shifted to the form's rate at maturity), saved
  in parameter sets. Theory note `docs/theory/15_term_structures.md`.
- *Hedging* tab in CB Pricer and CB Pricer Arb (`cbresearch.gui.hedging_service`):
  delta-hedge simulation of the priced bond (realised vol, horizon, daily / weekly /
  monthly rebalancing, paths, share cost, hedge ratio, funding spread, purchase price,
  hedge-model defaults); the tab shows the mean P&L and the break-even volatility, a
  results window the book value over time, the final P&L histogram, the attribution, the
  exits and the break-even. CB Pricer Arb buys at the typed market price.
- Least-squares Monte Carlo `cbresearch.pricing.monte_carlo.MonteCarloPricer`
  (Longstaff–Schwartz under the hedge model, face recovery): daily paths, weekly decisions
  on the event grid, regression on the parity with cubic and hinge terms, regressions
  fitted on independent paths, antithetic draws and standard error. Path-dependent
  clauses: soft call and contingent conversion on 20 of 30 trading days
  (`ContingentConversion.quarter_start`, set by the library), full dividend protection by
  conversion-ratio adjustment. GUI model *Monte Carlo* (paths, trading-day triggers;
  Greeks by bumps with common random numbers). Theory note `docs/theory/14_monte_carlo.md`.
- Discrete cash dividends `cbresearch.market.dividends` (`DividendSchedule`,
  `MarketData.dividends`): jump condition `V(S, t⁻) = V(S − D, t⁺)` in the TF and
  hedge-model PDEs (rights applied ex- and cum-dividend, ex-dates on the time grid);
  escrowed dividend model with the Beneder–Vorst volatility in the trees; escrowed spot in
  the Black–Scholes approximation and the TF closed form; dividend drops and dividend
  carry in the hedge simulator (`simulate_paths(dividends=)`, `hedge_times(extra=)`).
- `TermSheet.priced_dividends` (full / threshold / none protection); snapshots keep two
  years of dividend history (`MarketSnapshot.dividend_history`, `projected_dividends`:
  last 12 months repeated). CB Pricer Arb: *Dividends* choice (continuous yield or
  discrete), saved in parameter sets. Theory note `docs/theory/13_discrete_dividends.md`.
- Contract clauses `cbresearch.instruments.clauses`: `ContingentConversion` (voluntary
  conversion needs `S ≥ trigger × conversion price` before the free conversion date,
  applied instantaneously; a called bond stays convertible; conversion at default under
  the same condition) and `MakeWholeTable` (extra shares, bilinear in price and date, 0
  outside the price range). Both are fields of `ConvertibleBond`. They are applied by the
  shared exercise policy, the TF and hedge-model PDEs and the trees (`ContractTerms.conversion_trigger`,
  `ConvertibleBond.call_conversion_ratio`), and the hedging simulator honours the trigger.
- `TermSheet.to_bond(conversion="contingent")`, the default mode in CB Pricer Arb;
  `TermSheet.make_whole_table`. Strategy 2030B make-whole table (Indenture 5.07) with
  `applies_on_call: true`.
- Fundamental change scenario `cbresearch.pricing.events.fundamental_change_value`:
  `max(put + accrued, (κ + MW)·S)`. Theory note `docs/theory/12_contract_clauses.md`.
- Calibration `cbresearch.calibration`: American (drift-centred CRR) and European vanilla
  prices and implied vols; equity yield `q + b` from put-call parity (`implied_carry`,
  American: the yield at which call and put implied vols agree); implied volatility
  surface (`VolSurface`: OTM quotes, total variance in log-moneyness, calendar-arbitrage
  check) and `convertible_volatility` (conversion price, first put or maturity);
  `implied_volatility`, `implied_credit_spread`, `implied_hazard` from a market price.
  Theory note `docs/theory/11_calibration.md`.
- Snapshots keep calls **and puts** on up to 6 expiries (`MarketSnapshot.puts`, older files
  still load) and give `vol_surface`, `implied_carry` and `implied_borrow_cost`
  (`max(y − q, 0)`). New volatility choice `surface`.
- CB Pricer Arb: default volatility is the calibrated surface at the conversion price and
  the bond's horizon; the borrow cost is filled from put-call parity when the snapshot has
  puts (yellow until checked); the snapshot panel shows the parity carry, the implied
  borrow cost and calendar-arbitrage warnings. `compare` uses the shared solver.
- Term sheets checked against the downloaded filings: Amazon (30/360, full dividend
  protection, Indenture 2.03(a) and 14.04(d)), AST SpaceMobile (30/360, full make-whole
  table of Section 14.03(e)), Alibaba (conversion rate from the HKEX return, soft-call
  condition), Strategy (call period ends 2030-01-31, Section 4.04(B)). 20 fields remain in
  `to_verify` (ratings, issue prices, identifiers, and documents not public).
- Delta-hedge simulator `cbresearch.hedging`: `ValueSurface` (value, Delta and Gamma
  over `[0, T]` from one PDE solve, TF or hedge model), `simulate_paths` (GBM at a
  realised volatility, optional Poisson default with share jump, `DefaultScenario`),
  `delta_hedge` (long bond / short Δ shares: funding, dividends, borrow fee, coupons,
  trading costs, rebalancing frequency, hedge ratio, conversion / call / put / default
  exits) with a P&L attribution (initial edge, theta, gamma, delta slippage, carry,
  costs, default, residual) and `breakeven` (break-even volatility and daily move).
  Theory note `docs/theory/10_delta_hedging.md`, notebook 12.
- `TFPDEPricer.solve` and `HazardPDEPricer.solve` take `keep_history=True` to keep the
  ex-coupon value at every time node (`history`).
- Library of real convertibles: `library/terms/<id>.json` (terms read from EDGAR filings,
  with sources and fields still to verify) and `library/documents/<id>/` (the filings,
  downloaded by `scripts/fetch_edgar.py`). First bond: Amazon 0.75% 2030.
  `cbresearch.instruments.library.load_terms(...).to_bond(valuation_date)`.
- Market snapshot from free sources (`cbresearch.market.yahoo`, extra `market`): spot,
  dividends, historical vol and option-implied vols recomputed from mids (Yahoo Finance),
  Treasury rate at the bond maturity (Yahoo), rating-bucket OAS (FRED). Saved as JSON in
  `data/market` for offline repricing. `scripts/price_library_bond.py` prices a library
  bond with TF and the hedge model.
- Second desktop GUI, *CB Pricer Arb* (`cbresearch-arb`, `python -m cbresearch.gui.arb`):
  pick a library bond in a drop-down list, market inputs filled from a saved or freshly
  downloaded snapshot, same models and Greeks as `cbresearch-gui`; an optional market
  price gives rich/cheap, the implied volatility and the implied credit spread.
- Stock borrow cost `MarketData.borrow_cost` (b): every pricer uses the hedger's share drift
  `r − q − b` (`MarketData.equity_yield = q + b`); field added to both GUIs.
- Named parameter sets per library bond in `library/params/<id>.json`
  (`cbresearch.gui.param_sets`), with Load / Save / Save as / Delete in CB Pricer Arb.
- Convention recovery by seniority (`TermSheet.default_recovery`: 60% senior secured,
  40% senior unsecured, 20% subordinated); CB Pricer Arb starts the hedge model at η = 1
  and this R.
- Library: AST SpaceMobile 1.625% 2034, Strategy 0% 2030B, Alibaba 0% 2032 and VINCI 0.70%
  2030 (cash-settled synthetic, EUR) term sheets and market snapshots. Term sheets now
  model soft (`provisional`) and hard calls and fixed-date holder puts, zero coupons,
  ACT/ACT ICMA coupons and the dividend protection (`full` → q = 0, `threshold` → capped q).
- EUR bonds: ECB AAA euro-area curve for the risk-free rate; snapshots without listed
  options fall back to the historical volatility.
- GUIs: Delta also shown in percent of the conversion shares (Δ/κ, hedge ratio) next to
  Delta in the summary, in the Delta tab, and as a right-hand axis of the Delta profile.
- CB Pricer Arb paints in yellow the term rows and form fields concerned by the term
  sheet's `to_verify` entries and the inputs still missing (borrow cost, market price,
  historical-vol fallback), with *To verify* and *Input needed* lists under the terms.
- User guide `docs/guide/user_guide.md` (English, French copy in `user_guide_fr.md`):
  inputs, sources, calibration, parameter sets, market comparison, dividends, limits.
- Project scaffolding: packaging (`pyproject.toml`), linting (ruff), static typing (mypy --strict),
  test suite (pytest, hypothesis), pre-commit hooks and GitHub Actions CI.
- Domain model: `ConvertibleBond` (coupons, calls with optional soft-call trigger, puts,
  conversion window, accrued interest, rolling), `MarketData`, `PricingResult`
  (bond floor, TF cash and TF equity components kept apart), event-to-grid mapping.
- Bond floor, put-adjusted bond floor, yield to maturity, duration.
- Black–Scholes vanilla prices and analytic Greeks.
- Black–Scholes convertible approximation (bond floor + κ·call) with analytic Greeks.
- Tsiveriotis–Fernandes closed form for conversion at maturity only (validation anchor).
- Shared exercise policy (call with forced conversion, soft-call trigger, put, conversion).
- Lattice engine shared by all trees, with four discounting schemes: risk-free, risky,
  Goldman Sachs blended, Tsiveriotis–Fernandes. Broadie–Detemple smoothing of the last step.
- CRR binomial and trinomial pricers; TF binomial and TF trinomial pricers.
- TF PDE solved by Crank–Nicolson in x = ln S: C and E = V − C decouple in the continuation
  region (two tridiagonal solves per step), Rannacher start-up after maturity and each event,
  cell-averaged maturity data, exact event dates on the time grid, projection for constraints.
  Second-order convergence on the European anchor.
- Greeks (Delta, Gamma, Vega, Theta, Rho, credit Rho) with three engines: Pelsser–Vorst
  extended trees, grid-based PDE Greeks with frozen-grid bumps, and generic bump-and-reprice.

- Reproduction of Ayache, Forsyth and Vetzal (2003), Tables 2-4 (regression tests): no-default
  value 125.9530 vs 125.9529; TF value 123.9703 vs 123.9705 (6400 × 6400).
- TF PDE: partially implicit constraints (AFV 2003, appendix A.1) with a penalty solver for the
  two-sided linear complementarity problem; now the default (`constraints="implicit"`).
- `CallTreatment`: the original TF convention books a call as equity (B = 0, C = B_c, AFV eqs.
  5.6-5.7), now the default; `"cash"` keeps the call price in the cash component.

- `cbresearch.examples`: canonical contracts, markets and the AFV (2003) benchmark, shared by
  tests, scripts and notebooks.
- `cbresearch.analytics.convergence`: convergence studies with observed orders and Richardson
  extrapolation (`run_convergence`, `richardson`).
- `scripts/convergence_report.py`: reproducible validation report
  (`docs/research/validation_report.md`, CSV data and figures), with a `--quick` mode.
- Frozen regression values for every engine and canonical contract
  (`tests/regression/golden_values.json`, regenerated by `tests/regression/golden_cases.py`).
- Theory notes in `docs/theory/` (one per model) and notebooks 01–06.

- Desktop GUI (`cbresearch-gui`, Tkinter + matplotlib): contract, market and model inputs,
  pricing result with bond floor and TF decomposition, Greeks in tabs with profiles against S.
  The back end (`cbresearch.gui.service`) has no widget code and is unit-tested.

- **Phase 9 — AFV (2003) hedge model** (`cbresearch.pricing.credit`): Poisson default with
  hazard rate `p(S) = p0 (S/S_ref)^α`, share jump `η` on default, recovery `R` of the face
  (one LCP) or of the bond component (coupled B/C system, AFV algorithm A.2). `p0` is implied
  from the market spread, `p0 = r_c/(1 − R)`, unless given. `HazardPDEPricer` reuses the
  Crank–Nicolson/Rannacher/penalty machinery of the TF PDE; `pde_greeks` accepts it.
- Reproduction of AFV (2003) Table 2 for the hedge model: partial default 124.9180 vs 124.9178
  (6400 × 6400), total default 122.7313 (Richardson 3200/6400) vs 122.7316.
- Theory note `docs/theory/09_hazard_rate.md`, notebook `notebooks/08_credit_models/`,
  hedge model in the GUI (η, R, recovery basis, α), 42 new frozen regression values.

### Changed
- `BlackScholesOperator` accepts a drift and a discount rate per grid node, with optional
  upwind convection at the nodes whose Péclet number exceeds 1. Scalars give exactly the
  previous results (all frozen values unchanged).
- Grid construction, cell-averaged maturity values and exercise obstacles moved from
  `tf_pde.py` to `pricing/finite_difference/contract.py`, shared by both PDE pricers.
- **Coupon dates**: before maturity, rights are exercised ex-coupon and the coupon is added after
  the exercise decision, V(t⁻) = V(t⁺) + K (AFV eq. 6.4). Previously an issuer could call an
  instant before a coupon to avoid paying it, which lowered the AFV benchmark by about 1.5.

### Fixed
- Monte Carlo Greeks: the bumps now keep the exercise rule fitted on the base market
  (`MonteCarloPricer.with_frozen_rule`, `FrozenRulePricer`), used by `bump_greeks` and
  `heston_greeks`. Refitting the regressions on every bumped market moved the rule
  between the up and down prices. On AMZN 0.75% 2030 the standard deviation of the
  Delta over seeds falls from 4.7 to 1.7 points of the conversion shares (flat σ,
  trading-day triggers) and from 1.8 to 1.1 under Heston; the Vega √θ from 0.036 to
  0.007. Gamma stays noise.
- Monte Carlo on long, very volatile bonds: the Longstaff–Schwartz regression is now
  weighted by `1/(1 + x)²` (x the parity). Unweighted, a few paths at a parity of 100
  or more set the fit and the simulated holder converted far too early: ASTS 1.625%
  2034 (7 years, σ = 96%) was 80.5 against 89.3 for the hedge-model PDE, 46.9 against
  93.9 with conversion at any time. Weighted: 89.3 and 94.1 at 80,000 paths (about 3
  low at 20,000). The other library bonds and the example contracts move by 0.05 at
  most.
- Bump Greeks at a zero credit spread. When the pricer refuses the bumped-down
  spread, as the hazard-rate models do (hedge-model PDE, Monte Carlo), the credit Rho
  is now a one-sided (forward) bump instead of an error.
- Volatility surface: a strike whose out-of-the-money quote is missing is no longer read
  from the deep in-the-money option (only within 5% of the forward, `itm_band`). Stale
  deep in-the-money puts read as 48–107% volatilities on Amazon's two-month expiry,
  bent the smoothed smile and clipped 763 local volatilities.
- Penalty iteration of the PDE obstacle step: a repeated pair of active sets of any period
  (not only period 2) now stops the iteration. It made the TF PDE fail to converge on
  Strategy 0% 2030 (σ = 86%, soft call and put) at 1600 × 1000.

### Known limitations
- TF trees on **callable bonds with coupons** converge erratically, in O(N^-1/2): the TF
  cash component jumps by about the call price at the forced-conversion boundary, and that
  boundary moves with accrued interest. Use the TF PDE as the reference for such contracts.
- The TF PDE converges at first order in Δt when constraints are active (as stated by AFV for
  their partially implicit method); the fully coupled LCP is not implemented.

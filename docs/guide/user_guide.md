# Convertible bond pricer: user guide

This guide explains how to use the two desktop interfaces and the library of real
convertible bonds. For every input it says where the value comes from, how to calibrate
it and where it is saved. The notes in [`docs/theory/`](../theory/index.md) give the
mathematics; this guide is about practice.

*Version française : [`user_guide_fr.md`](user_guide_fr.md).*

---

## 1. Getting started

```bash
git clone https://github.com/martin-bod/Convertible_Bonds_Research.git
cd Convertible_Bonds_Research
python -m venv .venv && source .venv/bin/activate      # Python 3.12 or later
pip install -e ".[gui,market]"
cbresearch-gui      # free-form tests
cbresearch-arb      # real bonds of library/, compared with the market
```

On macOS you can wrap either command in a double-clickable app (Script Editor → *Export
as application*, or `osacompile`) that runs `.venv/bin/cbresearch-arb` from the project
folder.

## 2. The two interfaces

| | **CB Pricer** (`cbresearch-gui`) | **CB Pricer Arb** (`cbresearch-arb`) |
|---|---|---|
| Use | Free-form tests, theoretical contracts | Real bonds of the library, comparison with the market |
| Contract | Typed in (maturity, κ, coupon, call, put) | Loaded from `library/terms/<id>.json` |
| Market | Typed in, or built-in examples | Yahoo + FRED snapshot, hand-set values, saved parameter sets |
| Models, Greeks | All 9 models (Monte Carlo: no profiles, Greeks by bumps), Greeks and profiles against S, delta-hedge simulation (*Hedging* tab) | Same |
| Extra | — | Market price → rich/cheap, implied volatility, implied credit spread |

Both share the same pricing back end, so a price in one is reproducible in the other.

---

## 3. CB Pricer Arb, step by step

1. **Convertible** (column 1): pick the bond in the drop-down list. The main terms are
   shown: coupon, maturity, conversion price, contingent conversion (CoCo) trigger,
   calls, puts and rating. The model is reset to TF PDE, with η = 1 and R set from
   the seniority for the hedge model (§ 5).
2. **Valuation date** and **conversion mode**:
   - *Contingent* (default): before the free conversion date, conversion needs the
     share at or above the stock price trigger (130% or 150% of the conversion price),
     applied instantaneously, not on 20 of 30 days (the *Monte Carlo* model counts the
     trading days, theory note 14). A called bond can always be
     converted. Theory note 12.
   - *Any time* ignores the contingent conversion conditions. It is slightly
     optimistic for the holder.
   - *Free conversion period only* allows conversion only after the free conversion
     date. It is pessimistic.
   - The three are ordered: free period ≤ contingent ≤ any time. Without dividends and
     default they are close, because early conversion is rarely optimal.
   - The make-whole table adds shares on conversion after a call when the indenture
     makes the call a make-whole event (Strategy 2030B).
3. **Market data** (column 2):
   - pick a saved **snapshot**, or press **Download today** (Yahoo + FRED; saved in
     `data/market/`; if FRED refuses the request, the credit spread and curve of the
     latest snapshot are carried over and its source says so). To refresh every bond at once:
     `python scripts/refresh_snapshots.py`. The GitHub workflow *Snapshots* runs it
     every Friday at 21:00 UTC and commits the new files (or on demand: *Actions →
     Snapshots → Run workflow*); `git pull` brings them here;
   - pick the **volatility**: calibrated surface at the conversion price and the bond's
     horizon (recommended, default), implied at the conversion price or at the money on
     the longest expiry, or 1-year historical; or **local volatility (Dupire)**: the
     whole calibrated surface becomes σ(S, t), used by the TF PDE, the hedge-model PDE
     and Monte Carlo (the trees and closed forms keep the flat σ, and the Market section
     of the results says so). The σ of column 3 still shows the surface at the
     conversion price; editing it shifts the whole local volatility surface. Theory
     note 16. Or **Heston**: the Heston stochastic volatility model calibrated to every
     expiry of the surface (about a second, once per snapshot; the fit shows in the
     snapshot details), used by the *Monte Carlo* model only (the others keep the flat
     σ). Editing σ moves √v0 and √θ by the same amount. **Greeks** then add the
     minimum-variance Delta (the hedge that accounts for the volatility moving with
     the share), the Vega split into short (√v0) and long (√θ) volatility, and the
     sensitivities to ρ and ξ (about 30 s at 20,000 paths). Theory note 18;
   - pick the **rates**: *Flat* (one rate, the zero rate at maturity: the previous
     behaviour, default) or *Curves* (the snapshot's Treasury or ECB curve, rolled to the
     valuation date and shifted so that its zero rate at maturity is the rate of
     column 3; the pricers then use the forward rate of each time step; the snapshot's
     credit curve likewise, shifted to the credit spread of column 3). Saved in
     parameter sets. Theory note 15.
4. **Market** (column 3): the fields filled by the snapshot stay editable. The **borrow
   cost b** is filled with the estimate from put-call parity when the snapshot has puts
   (snapshots downloaded since the calibration release), and stays yellow until checked;
   otherwise it is set by hand.
5. **Market price** (optional): a *clean* price per 100 of nominal. *Price* then adds a
   "Market comparison" section (§ 7).
6. **Parameter set**: **Save as…** keeps every choice under a name, **Load** brings it
   back (§ 6).
7. **Price**, then **Greeks**.

**Yellow highlights.** Everything still to check or to enter is painted yellow:
- rows of the term summary concerned by an entry of the term sheet's `to_verify`
  (coupon, call, put, dividend protection, rating, seniority…);
- input boxes whose value depends on such an entry (credit spread ← rating, dividend
  yield ← dividend protection, recovery R ← seniority), with black text on the yellow;
  a drop-down menu concerned (conversion mode ← conversion period) gets a ⚠ before its
  label;
- inputs still waiting for you: borrow cost left at 0 or estimated from put-call parity,
  empty market price, volatility that fell back to the historical one (no listed options).

Below the term summary, **To verify** lists every `to_verify` entry with its reason and
**Input needed** lists the missing inputs. A highlight disappears when the entry is
removed from `to_verify` or the input is filled in.

---

## 4. Inputs: meaning, source, calibration

Notation: prices per 100 of nominal, continuously compounded rates. The share seen by
the hedger follows `dS/S = (r − q − b) dt + σ dW`; in the hedge model it also jumps by
`−η·S` on default.

### 4.1 Market

| Input | Role in the model | Liquid underlying | Illiquid underlying | Saved in |
|---|---|---|---|---|
| **Spot S** | Conversion value κS | Yahoo (last close) | Same, or a hand-set price | snapshot, set |
| **Volatility σ** | Value of the conversion option. The dominant input. | **Calibrated surface** (calls and puts, up to 6 expiries before the bond maturity, American implied vols) read at the **conversion price** and the bond's **horizon** (first put, else maturity; flat beyond the last expiry). Yahoo has no options on European stocks: historical vol is then used | Historical vol (often too low for a CB), implied vol of comparable issuers, or the **vol implied by the CB price** | snapshot, set |
| **Risk-free rate r** | Discounting and share drift | USD: official US Treasury par yield curve (1 month to 30 years, bootstrapped to zero rates); EUR: ECB AAA Svensson curve (1 month to 30 years); zero rate at maturity. Fallback if unreachable: Yahoo Treasuries (13 weeks, 5, 10 years) or 7 ECB tenors. With *Rates = Curves*, the whole curve is used, shifted so that its maturity zero rate is the value typed here | Same | snapshot, set |
| **Dividend yield q** | Drift r − q − b | Trailing 12-month dividends / spot, then adjusted for the dividend protection (§ 8) | Same, corrected for announcements | snapshot, set |
| **Credit spread r_c** | Bond floor, TF cash component, hazard rate p0 = r_c / (1 − R) | Curve of the rating bucket from FRED: ICE BofA OAS of the bucket, shaped by the six maturity indices; zero spread at maturity. With *Rates = Curves*, the whole curve, shifted to the value typed here | Issuer's straight bonds (TRACE), CDS, rating plus an adjustment, or the **spread implied by the CB price** | snapshot, set |
| **Borrow cost b** | Drift r − q − b, like an extra dividend. Does not affect the bond floor. | **Put-call parity** of the longest expiry with puts: `b = max(y − q, 0)` (§ 4.1) | Prime broker or Interactive Brokers: often 2–20%, **decisive** | snapshot (estimate), set |
| **Market price** | Comparison only | TRACE, broker | Same | set |

**Orders of magnitude, Amazon 0.75% 2030 on 2026-12-11 (TF PDE):** +1 vol point ≈ +0.52 of
price; +1% borrow cost ≈ −1.0; +1 bp of spread ≈ −0.019.

**Choosing the volatility.** A convertible is a long-dated option, out of the money at
issue. The implied vol *at the conversion price* and at the bond's horizon is the right
reference: the calibrated surface reads it there (`cbresearch.calibration`, theory note
11). At-the-money vol often overstates it because of the skew. Historical vol is a
fallback, not a reference. The snapshot panel shows the surface vol, a *calendar
arbitrage* warning when the quotes make the total variance fall between two expiries,
and the single-expiry readings for comparison.

**Borrow cost from put-call parity.** Listed options are hedged with the same shares, so
their prices carry the same `q + b`. For each strike near the money, the yield `y` at
which the American implied vols of the call and of the put agree is found (a European
reading of American quotes mistakes the early-exercise premium of the put for carry). The
median over strikes is shown as *Parity q + b* with its dispersion, and
`b = max(y − q, 0)`. Parity only measures `r − y`: with `r` from the Treasury curve, the
premium of the options' funding rate over Treasuries lands in `y`. On an easy-to-borrow
stock `y − q` can therefore come out slightly negative (Amazon, December 2026: −0.57%),
which is not a borrow cost; it is floored at 0. On a hard-to-borrow stock the estimate is
the useful order of magnitude: still confirm it with a prime broker quote.

### 4.2 Hedge model (AFV 2003, Poisson default)

These inputs are not published anywhere: not in EDGAR filings, not on Yahoo, not on
Bloomberg. They are **model assumptions**. Bloomberg OVCV has equivalent fields that the
user fills in.

| Input | Meaning | Default (CB Pricer Arb) | How to calibrate |
|---|---|---|---|
| **R, recovery** | Fraction recovered on default | From the term sheet's seniority: senior secured 60%, **senior unsecured 40%**, subordinated 20% | ISDA CDS conventions (40% / 20%); recovery studies by seniority; for a distressed issuer, the prices of its bonds near default |
| **Recovery basis** | R applied to the face value (`face`) or to the bond component (`bond_component`, AFV eqs. 4.13–4.14) | `face` | `face` is the CDS and bankruptcy-law convention (claim = face + accrued) |
| **η, share jump on default** | 1 = the share falls to zero; 0 = no jump (AFV "partial default") | **1** | In practice the share is worth almost nothing after default, so η ≈ 0.9–1. Finer: long-dated deep out-of-the-money puts price the jump to zero; fit η together with σ on the skew. |
| **α, hazard exponent** | p(S) = p0 · (S / S_ref)^α, S_ref = conversion price. α < 0: credit risk rises as the share falls, so the Delta rises too (*Credit Delta (α model)*). | **0** (constant hazard), or the term sheet's desk value `credit_model.alpha` | Desk value in the term sheet (fixed by the joint fit), or implied: *Fit default to smile + spread* fits it to the option skew together with σ, pulled towards −1 with weight 0.2, because the smile alone leaves α in a flat valley (notes 17 and 19). Typical values: −2 to −0.5. |

**When they matter.** For a high-grade issuer such as Amazon (AA), default is remote: η, R
and α barely move the price, and TF and the hedge model agree closely. For a high-yield
issuer whose convertible trades near its bond floor they are decisive, and α in
particular changes the delta a lot.

**R and p0 are linked.** p0 = r_c / (1 − R). For a fixed spread, a higher R means a higher
hazard rate: the price barely moves; what changes is the split between default and
recovery. The observable credit input remains the spread.

### 4.3 Numerical settings

| Setting | Recommendation |
|---|---|
| PDE space nodes / time steps | 800 / 500 for daily use; 1600 / 1000 to check convergence (the difference should be below 0.01) |
| Tree steps N | 1000 or more, with last-step smoothing |
| PDE constraints (TF) | `implicit` by default (AFV appendix A.1: linear complementarity problem solved by penalty iteration). `projection` is faster but less accurate near the exercise boundaries. |

---

## 5. Defaults when a bond is selected

Every time the bond changes in CB Pricer Arb:
- model TF PDE 800 × 500;
- hedge model: η = 1, R from the seniority (`rank` in the term sheet), α = the term sheet's desk value `credit_model.alpha` (0 without one), basis `face`;
- borrow cost 0, market price empty, note empty;
- most recent snapshot, which fills S, σ, r, q and r_c, and b when it has puts.

**Load** on a saved parameter set replaces all of these.

---

## 6. Parameter sets

Sets are saved in `library/params/<id>.json`: one file per bond, several named sets per
file (for example "base case", "credit stress", "special borrow").

| Button | Effect |
|---|---|
| **Load** | Restores everything: date, market, market price, modes, model and settings, note, source snapshot |
| **Save** | Overwrites the selected set, or acts as *Save as…* when none is selected |
| **Save as…** | Saves under a new name (asks before replacing an existing one) |
| **Delete** | Removes the set (asks for confirmation) |

**Content of a set:** `valuation_date`, `market` (spot, volatility, rate, dividend_yield,
credit_spread, borrow_cost), `market_price`, `model` (model, numerical settings, η, R, α,
recovery basis), `conversion_mode`, `vol_choice`, `snapshot`, `note`, `updated`.

**Rules:**
- picking another snapshot or volatility type updates S, σ, r, q and r_c, and the
  borrow cost only when the snapshot has puts (its put-call parity estimate);
- values are saved as shown in the form (for example σ = 37.3025%);
- the JSON file can be edited by hand. A missing key takes its default and an unknown
  key is ignored;
- the file is versioned with Git, so the history of your assumptions is kept.

**Good practice:** write in the *note* where every hand-set value comes from, for
example "borrow 3%: IB quote 2026-12-12" or "α = −1.5: 2-year CDS regression".

---

## 7. Comparison with the market (rich or cheap)

With a market price, *Price* shows:
- **Market − model**: positive means the bond is *rich* (expensive); negative means
  *cheap*;
- **Implied volatility**: the σ that reproduces the market price, all other inputs
  fixed. Its gap to the option-implied vol is the volatility-arbitrage signal;
- **Implied credit spread**: the r_c that reproduces the price, σ fixed (searched in
  0–30%).

**One price gives one implied input.** The implied vol assumes the spread is right, and
the implied spread assumes the vol is right. Desks fix the credit (CDS, straight bonds,
comparables) and read the implied vol, or the other way round for an issuer without
listed options.

**Fit default to smile + spread** (column 2, needs a snapshot with options) prices
the options in the hedge model with total default. It fits σ, the default intensity p0
at the conversion price and its exponent α to the smile of the expiry nearest to the
bond's horizon, and to the credit spread of column 3. It then puts the *Hedge model PDE*
model, η = 1, the fitted σ and α, and the spread p0 (1 − R) in the form (R: the model
frame's value, 40% if it is 0). Press *Price*. The results panel shows the fit: smile
error against a flat vol, and the spread the options imply on their own. Why: in the
hedge model part of the implied vol is the default jump, so pricing it with the
surface's vol and the spread counts the default risk twice. The fitted σ is lower
(AMZN 33.6% against 35.3%, ASTS 88.2% against 95.6% on 2026-12-21), and so is the
price (ASTS: 91.28 against 96.57). Theory note 17. α comes from the term sheet's
desk value when there is one; otherwise it is fitted with a prior at −1 (weight 0.2),
and the panel also shows the free fit for comparison, with the line *α source*.

**Credit Delta (α model)** (column 2, after *Price*) splits the Delta of the priced
bond with the hedge model of the form (η, R, α, p0 from the spread), whatever the
pricing model. It adds a section at the top of the results:
- the Deltas of TF, of the hedge model with α = 0 and with α, in shares per bond and
  as a fraction of the conversion shares;
- the part due to α (the short put sliding down with the share) and ∂Δ/∂α;
- the default intensity at the spot;
- the jump-to-default hedge h_J, the minimum-variance hedge h_MV (shares only), and
  h_J − Δ, the jump left to hedge with a CDS or a put.

Out of the money the α part dominates. MSTR on 2026-12-11 (spot 60, conversion price
433, α = −0.43): Delta 32.7% of the conversion shares against 5.5% for TF, with
∂Δ/∂α = 50% per −0.5 of α. Theory note 19.

With the **Heston** volatility choice, the same button fits Heston and a constant
default intensity together on every expiry. It then puts *Monte Carlo*, η = 1, α = 0,
the fitted Heston parameters and the spread p (1 − R) in the form. Use it rather than
the pure Heston fit whenever the model has defaults (theory note 18). Changing the
snapshot or the volatility choice goes back to the pure Heston fit.

**Example: Amazon 0.75% 2030 on 2026-12-11, hypothetical price 100** (TF, σ = 37.3%,
r_c = 0.69%):

| Borrow cost | Model | Market − model | Implied vol |
|---|---|---|---|
| 0% | 102.51 | −2.51 (cheap) | 32.45% |
| 0.5% | 101.95 | −1.95 (cheap) | 33.49% |

### 7.1 Hedging the position (*Hedging* tab)

Once the bond is priced, the *Hedging* tab (bottom right, after the Greeks) simulates the
book **long one bond, short Δ shares**, rebalanced daily, weekly or monthly, over the
horizon (capped at maturity):

| Setting | Meaning | Default |
|---|---|---|
| Realised vol | Volatility of the simulated share | The pricing vol (follows it until you type another value) |
| Horizon, paths, seed | Years simulated, number of paths, random seed | 1 y, 2000, 1 |
| Share cost | Cost of each share trade, bps of the notional | 0 |
| Hedge ratio | Fraction of the model Δ sold short | 100% |
| Funding spread | Paid over r on the bond financing | 0 |
| Purchase price | Dirty price paid | CB Pricer Arb: market price + accrued if typed; else the model price |
| Simulate defaults | Poisson defaults of the hedge model (hedge-model PDE and Monte Carlo only) | off |
| Heston world | The share follows the calibrated Heston model, so the realised vol is stochastic; the bond is still marked and hedged at the flat pricing vol. Needs the *Heston* volatility choice; *Realised vol* is then not used | off |
| Share drift | Expected return of the share, a view on it (% per year) | blank: risk-neutral r − q − b |
| Implied vol shock | Change of the implied vol at the shock date, in vol points (−5: 5 points lower) | 0 |
| Shock date | When the shock happens, in years | blank: half the horizon |
| Realised vol after | Realised vol of the share after the shock date | blank: unchanged |

The value surface (price, Δ, Γ over time) comes from one PDE solve: the hedge-model PDE for
the *Hedge model PDE* and *Monte Carlo* models, the TF PDE otherwise. The tab shows the mean
P&L and the break-even volatility; the **results window** shows the book value over time
(median and 5–95% band, discounted), the histogram of the final P&L and the full table:
P&L distribution, the volatility scenario if any, attribution (initial edge, theta, gamma,
rebalancing slippage, vega, carry, costs, default, residual), exits (held, conversion, call, put, default) and the break-even
volatility and daily move.

How to read it:
- realised vol = pricing vol and a consistent model: mean P&L ≈ 0. With the TF model and a
  credit spread, no default is simulated, so the spread is earned as carry (break-even vol
  below the pricing vol);
- a purchase below the model value shows as *initial edge*;
- realised vol above the break-even vol: gamma beats theta + carry;
- implied vol shock: on the shock date the bond is re-marked on a second surface solved at
  the shocked vol (one more PDE solve) and hedged with its Delta from then on; the jump of
  the mark is the *vega* line. With *Realised vol after* equal to the shocked vol, the
  mean P&L is about that vega line; leave it blank to see a re-marking that the share
  does not justify bleed back through theta and gamma;
- Heston world: the realised vol is random and moves against the share (ρ < 0); the
  *Volatility scenario* table gives the Heston parameters and the 5% / median / 95%
  realised vol over the paths. Compare the P&L dispersion with the flat world: the
  extra spread is the cost of hedging a stochastic vol with a flat-vol Delta (theory
  note 10);
- share drift: the delta hedge removes the first-order effect, so the mean P&L barely
  moves; the drift changes where the share ends (book value band, exits: a rising share
  converts or is called sooner).

Example (*CALLABLE* bond, pricing vol 25%, no credit, 1 year, daily, 2000 paths): base
−0.00; +5 vol points at mid-horizon with the realised vol staying at 25%: vega +2.10,
mean P&L +1.47; with the realised vol rising to 30%: +2.05; −5 points: vega −2.03, mean
−1.40; drift +15%: −0.00.

Theory: `docs/theory/10_delta_hedging.md`; library and notebook: `cbresearch.hedging`,
notebook 12.

---

## 8. Dividends: what is modelled and what is not

**Two modes** (*Dividends* in the market data column):
- *Continuous yield*: q = trailing 12-month dividends / spot, applied over the whole life
  of the bond. It can be overridden by hand, for example with an *expected* yield.
- *Discrete*: every dividend of the last 12 months is repeated each year on the same day
  up to maturity, as a cash amount; the share drops by D on each ex-date (jump condition
  V(S, t⁻) = V(S − D, t⁺) in the PDEs, escrowed model in the trees). q is then set to 0.
  It needs a snapshot downloaded since the discrete-dividend release (older ones keep the
  yield). Theory note 13.

**Dividend protection** (`dividend_protection.type` in the term sheet) is applied when the
market is filled from a snapshot:
- `full`: the conversion rate is raised for every cash dividend (the usual US clause
  CR' = CR0 · SP0 / (SP0 − C)); the holder is compensated, so the bond is priced with
  **q = 0**;
- `threshold`: only dividends above the threshold are compensated; q is capped at
  `threshold_yield`, and each discrete dividend at `threshold_amount` (or its share of the
  yearly threshold);
- `none` or `unknown`: the full trailing yield is used (conservative for the holder).

**Not yet modelled** (planned):
1. **Forecasts from announcements or option prices.** The projection repeats the last 12
   months without growth.
2. **Exact protection mechanics.** Full protection is priced as no dividend, not dividend
   by dividend on the conversion ratio along each path (κ as a second state variable).

---

## 9. Adding a bond to the library

See [`library/README.md`](../../library/README.md). In short:
1. Find the closing filing. For US issuers it is the 8-K on EDGAR, with the indenture as
   Exhibit 4.1. For European issuers it is the offering memorandum or terms and
   conditions on the issuer's website.
2. Copy `library/terms/AMZN_0.75_2030.json` and fill it in. Set `rank` (seniority, which
   drives R), `credit_rating` (FRED bucket: AAA, AA, A, BBB, BB, B, CCC), `currency` (USD or EUR),
   `dividend_protection` and the `calls` / `puts` (field table in `library/README.md`). List what is
   still unchecked in `to_verify`.
3. `export SEC_USER_AGENT="Name email"`, then `python scripts/fetch_edgar.py <id>`.
4. Open CB Pricer Arb: the bond is in the list. *Download today*, set the inputs, then
   *Save as…*.

---

## 10. Known limits and roadmap

| Limit | Effect | Planned |
|---|---|---|
| Triggers applied instantaneously (except in Monte Carlo) | The lattices and PDEs ignore the 20-of-30-day counts and the quarterly look-back; the Monte Carlo model counts them, with a regression bias of about 0.1–0.2 per 100 | Parity condition of the contingent conversion |
| Local vol or Heston | Local vol: the long end is extrapolated, the forward smile flattens (soft call). Heston: Monte Carlo only; with default, a constant intensity only (α = 0). The trees and closed forms keep a flat σ; the hedge-model joint fit uses one constant σ on one expiry | Share-dependent intensity with Heston |
| Deterministic rates; credit curve per rating bucket | Risk-free curve from government bonds (Treasury, ECB AAA), not OIS (SOFR, €STR); credit curve of the rating bucket (US-dollar indices, also for EUR issuers), not of the issuer; no rate–equity correlation | CDS or straight-bond spread curves; short-rate model |
| Discrete dividends repeated from the last 12 months; protection as "no dividend" | See § 8 | Forecasts from announcements; κ as a state variable |
| Borrow cost from put-call parity, floored at 0 | Funding basis of the options mixed with b | IB API rate |
| No automatic market price | Typed in | TRACE |
| Event-driven clauses (cleanup call, fundamental-change put) | Not priced; make-whole on call priced, takeover as a scenario (`cbresearch.pricing.events`) | Takeover intensity |
| Hedging tab: one deterministic vol shock, constant rates and spread | No stochastic implied vol, no vega or credit hedge | Stochastic vol (Heston); spread scenarios |

---

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A launcher app does nothing | Read `/tmp/cbresearch-*.log`. The `.app` must stay in the project folder. |
| *Download today* fails | No network, or Yahoo changed its format: `pip install -U yfinance` |
| `CERTIFICATE_VERIFY_FAILED` | python.org build without root certificates: `pip install certifi` (included in the `market` extra) |
| The SEC refuses the download | `SEC_USER_AGENT` missing or without an email address |
| "Implied volatility: outside 1%–200%" | The market price is out of the model's reach (below the floor, or above any sensible vol): check the price, the spread and the borrow cost |
| "Implied credit spread: outside 0–30%" | A negative spread would be needed (rich bond): read the implied vol instead |

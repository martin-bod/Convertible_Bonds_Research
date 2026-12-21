# 15. Rate and credit term structures

Implementation: `market/curves.py` (`ZeroCurve`, `FlatCurve`, `SpreadedCurve`),
`MarketData.rate_curve` / `credit_curve` (`forward_rates`, `forward_spreads`,
`with_curves`, `flattened`), the PDEs, `pricing/trees/lattice.py` and `engine.py`,
`pricing/monte_carlo/lsm.py`, `pricing/bond/bond_floor.py`, `hedging/`,
`market/rate_curves.py` (official curves), `MarketSnapshot.rate_curve`,
`gui/library_service.py` (`curve_market`), `scripts/refresh_rate_curves.py`.

Up to now a single rate $r$ and a single spread $r_c$ priced every cash flow,
whatever its date. A real curve is not flat: in December 2026 the US Treasury curve
went from about 4.2% at 3 months to 4.8% at 10 years. A 5-year convertible discounts
its early coupons below the 5-year rate and its redemption at about the 5-year rate.
The equity part grows at the forward rates along the way.

## Curves

All rates are continuously compounded. A curve is described by its integrated
forward rate

$$
I(t) = \int_0^t f(u)\,du = z(t)\,t, \qquad P(0, t) = e^{-I(t)},
$$

with $z(t)$ the zero rate and $f$ the instantaneous forward rate. The forward rate
over a step $[t_0, t_1]$ is $\big(I(t_1) - I(t_0)\big)/(t_1 - t_0)$.

`ZeroCurve(times, rates)` interpolates $I$ **linearly** between the pillars, with
$(0, 0)$ added. The forward rate is then flat between pillars ("raw"
interpolation). This interpolation has two useful properties:

- the forward rates do not oscillate, unlike a spline;
- the discount factor at each pillar is exact.

Outside the pillars the zero rate is held flat: $z(t) = z_1$ before the first pillar,
and $z(t) = z_n$ after the last. Times before 0 extend the first forward rate
backward; the Greeks lattice uses two such levels.

A **credit curve** is the same object, read as zero spreads $s(t)$ over the risk-free
curve. The risky discount factor is $P(0,t)\,e^{-s(t)t}$ (`SpreadedCurve`), and the
forward spread of a step is defined like the forward rate.

## How the pricers use them

All the numerical methods go through time step by step. Each step
$[t_n, t_{n+1}]$ uses the forward rate $r_n$ and the forward spread $r_{c,n}$ of
its own interval (`MarketData.forward_rates`, `forward_spreads`). Because each
forward is an exact integral of the curve, the step discount factors multiply back to
the curve's discount factors:
$\prod_n e^{-r_n \Delta t_n} = P(0, t_N)$.

| Method | What changes |
|---|---|
| Bond floor | Each flow is discounted at the risky discount factor of its date. The put-adjusted floor uses ratios of discount factors. |
| TF PDE | Each step uses the drift $r_n - q - \sigma^2/2$, discounts the cash component at $r_n + r_{c,n}$ and the equity at $r_n$, and has source term $-r_{c,n} C$. The operators are rebuilt only when $(r_n, r_{c,n})$ changes. |
| Hazard PDE | Each step uses $r_n$ and the hazard $p_{0,n} = r_{c,n}/(1-R)$, so $p(S) = p_{0,n}(S/S_\text{ref})^\alpha$. A negative forward spread is refused. |
| Trees | The nodes keep a constant spacing. The transition probabilities use the level drift $r_n - q$, and the discount factors use $r_n$ and $r_n + r_{c,n}$. The escrowed dividends are valued on the risk-free curve, and so is the forward in the Beneder–Vorst volatility. |
| Monte Carlo | The simulation uses the forward rate and hazard of each decision interval, for both the drift and the survival-weighted discounting. |
| Closed forms | The bond floor is computed on the curves. The European call uses the zero rates at maturity (`flattened(T)`), which is exact for a European payoff when rates are deterministic. In the TF closed form the early coupons are discounted on the risky curve, so it stays exact. |
| Hedging | The paths drift at $r_k - q - b$ (`risk_neutral_drifts`). The cash account earns the forward rate of each step, and the break-even carry uses the forward rate of the step. |

Without curves, every forward is exactly $r$, and the prices are **bit for bit**
those of the flat model. A one-pillar curve at the same level gives the same prices
to within $10^{-9}$.

## Bumps and Greeks

`MarketData.bumped(rate=…)` and `bumped(credit_spread=…)` shift the curves in
parallel: every zero rate moves by the bump. Rho and the credit sensitivity are
therefore **parallel-shift** sensitivities, and the implied spread of the Arb window is
a parallel shift of the credit curve. Key-rate sensitivities (one pillar at a time)
are not computed.

## `rate` and `credit_spread` when a curve is given

The flat fields remain as a summary. `with_curves(…, horizon=T)` sets them to the
zero rates at $T$, normally the bond maturity. They are what the closed forms and
the displays use, and what `flattened(T)` returns. The numerical pricers ignore them
in favour of the curves.

## Data

- **Risk-free** (`market/rate_curves.py`). A snapshot stores the official curve of
  its date as `zero_curve`, `(years, zero rate)` pairs, together with the raw inputs
  in `treasury_yields`. Neither source needs an API key.
  - **USD: US Treasury par yield curve.** The Treasury publishes it every business
    day: 14 par yields from 1 month to 30 years (semi-annual, bond-equivalent). They
    are bootstrapped into zero rates:
    - up to 6 months there is no coupon, so $P(t) = (1 + y/2)^{-2t}$;
    - beyond, par yields are interpolated linearly on the half-year grid, and each
      par bond is priced at 1: $(y_k/2)\sum_{i \le k} P(t_i) + P(t_k) = 1$.

    The tests check that the par bonds reprice at par to $10^{-12}$.
  - **EUR: ECB Svensson curve.** The ECB publishes its six daily parameters
    $(\beta_0, \beta_1, \beta_2, \beta_3, \tau_1, \tau_2)$, fitted to AAA euro-area
    government bonds. The spot rate

    $$
    z(m) = \beta_0 + \beta_1 \tfrac{1 - e^{-m/\tau_1}}{m/\tau_1}
      + \beta_2\Big(\tfrac{1 - e^{-m/\tau_1}}{m/\tau_1} - e^{-m/\tau_1}\Big)
      + \beta_3\Big(\tfrac{1 - e^{-m/\tau_2}}{m/\tau_2} - e^{-m/\tau_2}\Big)
    $$

    reproduces the ECB's published spot rates to $10^{-11}$. The curve is sampled at
    43 points: monthly up to 5 months, then quarterly to 1.75 years, half-yearly to
    4.5 years and yearly to 30 years. Between the sampled points it stays within 1 bp
    of the Svensson curve.
  - **Fallback.** If a download fails, the earlier sources are used: the three Yahoo
    Treasury points (13 weeks, 5 and 10 years) or seven ECB tenors. The snapshot then
    has no `zero_curve`, and so do the snapshots saved before this change.
    `scripts/refresh_rate_curves.py` adds the official curve of their date to saved
    snapshots.
  - **Effect.** On the snapshots of 2026-12-11, the old interpolation between 3 months
    and 5 years missed the hump of the curve around 2–3 years. The rate at the
    maturity of AMZN and MSTR (about 3 years) rose by 17–18 bp.
- **Credit.** No free source gives a spread curve per issuer, so the snapshot
  builds one for the issuer's **rating bucket** from FRED (`fred_credit_curve`):
  - *level*: the ICE BofA option-adjusted spread of the bucket, all maturities
    ($L_r$);
  - *shape*: the six ICE BofA US Corporate maturity indices $b(t)$ (1–3, 3–5, 5–7,
    7–10, 10–15 and 15+ years, placed at 2, 4, 6, 8.5, 12.5 and 20 years), relative
    to the investment-grade index $L$;
  - investment grade: $s_r(t) = L_r\,b(t)/L$ (spreads move in proportion across
    ratings);
  - high yield: $s_r(t) = \max(L_r + b(t) - L, 0)$. Their curves are flat or
    inverted, so a proportional slope would overstate them.

  The pillars are used as zero spreads (an OAS is close to a zero spread for a
  bullet bond), and `credit_spread` is the curve's zero spread at the bond maturity.
  This is still a rating proxy: a CDS curve or a curve of the issuer's straight
  bonds would replace it as is (`credit_curve=ZeroCurve(...)`).
  `scripts/refresh_credit_curves.py` adds the curve of their date to saved
  snapshots.
- **GUI (Arb window).** The *Rates* menu has two choices:
  - *Flat (zero rate at maturity)*: the previous behaviour;
  - *Curves (snapshot: risk-free and credit)*: the snapshot curve, rolled to the
    valuation date and shifted in parallel so that its zero rate at the bond maturity
    equals the form's rate. The two modes then agree at maturity, and editing the rate
    moves the whole curve. The snapshot's credit curve is attached the same way,
    shifted to the form's credit spread (flat for the snapshots without one). The
    implied credit spread then moves the whole credit curve in parallel.

## Size of the effect

On the test contract (callable, 5 years, $\kappa = 1$, $\sigma = 25\%$), compare a
rising curve (2% → 3.5% → 4.5% → 5% at 0.25, 2, 5 and 10 years; spread 1% → 3% at 1
and 5 years) with the flat market at the same 5-year zero rates. The curves add about
+0.48 to the price. There are two reasons:

- the early coupons are discounted at lower rates;
- the cash component is discounted at lower rates in the early years.

The trees reproduce the effect of the PDE to within 0.01.

## Limits

- The rates are deterministic. There is no short-rate model (Hull–White), so the
  correlation between rates and the share or the credit is ignored. For long-dated
  convertibles, stochastic rates mainly matter for the call and put decisions.
- The hedging simulator draws defaults with a flat hazard
  (`DefaultScenario.from_model`), even when a credit curve is given.
- After the last pillar the zero rate is held flat, so the forward rate jumps at that
  pillar.

# 13. Discrete dividends

Implementation: `market/dividends.py` (`DividendSchedule`, `ex_dividend_values`,
`escrowed_spot`), `MarketData.dividends`, `pricing/tsiveriotis_fernandes/tf_pde.py`,
`pricing/credit/hazard_pde.py`, `pricing/trees/engine.py` (`build_geometry`),
`pricing/trees/lattice.py` (`EscrowedGeometry`), `hedging/`, `market/yahoo.py`
(`MarketSnapshot.dividend_history`, `projected_dividends`),
`TermSheet.priced_dividends`.

A continuous yield $q$ spreads the dividends evenly over time. A real share pays cash
amounts $D_i$ on ex-dates $t_i$ and drops by about $D_i$ on each one. The difference
matters for a convertible in three places:

- **early conversion**: just before an ex-date, converting collects the dividend;
- **dates relative to the call and put windows**;
- **the size of the dividend relative to the share price**: a cash amount weighs more
  when the share is low.

`MarketData.dividends` holds the cash dividends per share (ex-dates in years). They
come on top of $q$, which is usually set to 0 when they are given.

## Jump condition (PDEs)

Between ex-dates the PDE is unchanged. Across an ex-date $t_d$, the share falls from
$S$ to $S - D$, and no-arbitrage gives

$$
V(S, t_d^-) = V(S - D, t_d^+).
$$

The PDE solvers, going backward in time, do the following at an ex-date:

1. Step to $t_d$ and apply the exercise rights there: this is $t_d^+$, the ex-dividend
   share.
2. Apply the jump. The value at $S - D$ is interpolated linearly in $S$ on the grid.
   Below the first node, and for $S \le D$, it takes the first node's value.
3. Apply the rights again: this is $t_d^-$, the cum-dividend share, where conversion
   collects the dividend.
4. Pay the coupon, if any, as before.

The ex-dates are put on the time grid (`event_aligned_times(..., extra)`). They restart
the Rannacher steps. In the TF model, the cash component $C$ takes the same jump as
$V$. In the hedge model the bond component $B$ does (recovery of the bond component).
Before default, the default source is unchanged.

**Check.** For a European zero-coupon convertible with one dividend and no credit, the
exact value is

$$
V_0 = F e^{-rT} + e^{-r t_d}\, \mathbb E\big[\kappa\, C_{BS}(S_{t_d} - D,\, T - t_d)\big],
$$

computed by Gauss–Hermite quadrature. The TF PDE error falls from $2.8\cdot10^{-3}$ to
$7\cdot10^{-4}$ to $1.8\cdot10^{-4}$ on $400$, $800$ and $1600$ nodes (second order).

## Escrowed dividend model (trees and closed forms)

A lattice with cash dividends does not recombine. The trees therefore use the
**escrowed** model: the random part is $S^* = S - PV_t$, where $PV_t$ is the value at
$t$ of the dividends going ex in $[t, T)$. The lattice is built on $S^*$, starting from
$S_0 - PV_0$, and each node adds $PV_{t_n}$ back. A node on an ex-date is
cum-dividend.

$S^*$ is less volatile than $S$ in absolute terms. With the Beneder–Vorst (2001)
correction, the lattice volatility is

$$
\sigma^{*2} = \sigma^2 \cdot \frac1{N+1}\sum_n \left(\frac{F_n}{F_n - PV_{t_n}}\right)^2,
\qquad F_n = S_0 e^{(r-q)t_n},
$$

so that the variance of $S$ matches on average over the bond's life. Scaling by
$S_0/(S_0 - PV_0)$ alone overstates the volatility of a long bond: with 1.5 paid every
quarter for 5 years, it gave 119.26 against 116.69 for the PDE. The time-averaged
correction gives 116.23. With one dividend of 5 the gap falls to 0.02.

The smoothing of the last tree step is switched off when a dividend falls in it.

The closed forms (Black–Scholes approximation, TF European) write the option on
$S_0 - PV_0$ (escrowed, without the volatility correction).

## Dividend protection

`TermSheet.priced_dividends` applies the same rule as `priced_dividend_yield`:

| `dividend_protection.type` | Dividends priced |
|---|---|
| `full` | none: the conversion rate rises at each dividend, $CR' = CR \cdot S/(S - D)$, so the holder is compensated |
| `threshold` | each dividend capped at `threshold_amount` per share, or at its share of `threshold_yield` $\times S_0$ |
| `none`, `unknown` | all |

Treating full protection as "no dividend" is exact only if the adjusted conversion
value is continuous across the ex-date: $\kappa' (S - D) = \kappa S$. It is. But the
call and put prices stay in cash while $\kappa$ grows, so the exact value would need
$\kappa$ as a second state variable. The approximation is standard.

## Forecasts

`MarketSnapshot.dividend_history` keeps the ex-dates and amounts of the last two years
(Yahoo, snapshots downloaded from this release on). `projected_dividends` repeats every
dividend of the last 365 days each year on the same day, with the same amount and no
growth. This keeps the pattern of interim and final dividends (VINCI, for example). In
CB Pricer Arb the *Dividends* choice is either *Continuous yield* or *Discrete*. In
discrete mode the projected, protection-adjusted dividends are attached to the market
and $q$ is set to 0. Older snapshots without history keep the yield.

## Hedging

- `simulate_paths(..., dividends=...)` drops each path by the dividend at the end of the
  step containing the ex-date. `hedge_times(..., extra=ex_dates)` puts the ex-dates on
  the grid.
- The short share position pays the dividend: it appears in the carry.
- `ValueSurface` reads the cum-dividend value just before an ex-date. Conversion to
  collect a dividend is not simulated: the bond is marked ex-dividend at the ex-date.

## Tests

- `tests/unit/test_dividends.py`: schedule, jump interpolation, escrowed spot, grid,
  protection, projection and snapshot round trip, GUI inputs.
- `tests/integration/test_dividends_pricing.py`:
  - TF and hedge-model PDEs against the exact jump model;
  - early conversion before a large dividend;
  - escrowed trees within 0.1 (one dividend) and 0.6 (quarterly) of the PDE;
  - closed forms on the escrowed spot;
  - paths dropping on the ex-date;
  - zero mean P&L of a consistent hedge.

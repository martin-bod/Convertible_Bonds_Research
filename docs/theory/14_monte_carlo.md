# 14. Least-squares Monte Carlo

Implementation: `pricing/monte_carlo/lsm.py` (`MonteCarloPricer`); in the GUI, the
model *Monte Carlo (Longstaff–Schwartz, hedge model)*.

The lattices and PDEs carry one state variable, $S$. Three clauses of real
convertibles depend on the path, and the other pricers approximate them:

- **soft call**: callable only if the share closed above the trigger on 20 of the last
  30 trading days. The other pricers apply the trigger instantaneously;
- **contingent conversion**: convertible during a quarter only if the condition held
  over the last 30 trading days of the previous quarter. The other pricers apply it
  instantaneously;
- **full dividend protection**: $\kappa$ rises at each dividend,
  $\kappa \leftarrow \kappa S/(S - D)$. The other pricers price it as "no dividend".

The Monte Carlo pricer follows each path, so it handles all three exactly.

## Model

The model is the AFV hedge model (note 9) with recovery on the face. Before default,

$$
dS/S = (r + p(S)\eta - q)\,dt + \sigma\,dW .
$$

Instead of drawing default times, each path discounts at $r + p(S)$. It collects the
default payment $\max(\kappa S(1-\eta)\mathbf 1_{\text{conversion allowed}},\, R F)$ as
a flow $p\,dt$. This is the Feynman–Kac form of the hedge-model PDE and has less noise
than drawing defaults. With $p = 0$ the pricer gives the risk-free model of the trees.
Discrete dividends drop the share on their ex-dates (note 13).

Paths move in daily steps (252 per year), so the trading-day conditions can be
counted. Each path keeps a rolling memory of the last 30 days above the trigger. The
exercise decisions use a weekly grid that contains every contract event and ex-date.

## Backward induction (Longstaff–Schwartz)

At each decision node $t_k$, going backward:

1. **Continuation.** The pathwise future value $Y$, discounted with the default flows,
   is regressed on the parity $x = \kappa_{path} S / F$. The basis is
   $1, x, x^2, x^3$, plus hinges $\max(x - x_q, 0)$ at the 10, 25, 40, 50, 60, 75 and
   90% quantiles of $x$. When a path-dependent trigger is on, its state $c$ (soft-call
   day count) or $f$ (contingent conversion flag) is added, with $c, cx, f, fx$.
2. **Rights**, applied in the order of the shared policy (note 5):
   - the issuer calls where allowed and where the estimated continuation exceeds
     $\max(\text{call}, \kappa_{call} S + c_{conv})$;
   - the holder puts or converts where that beats the continuation.
3. **Hold.** Elsewhere, $Y$ keeps its realised value.
4. **Coupon.** The coupon is added.

### Bias

- **Foresight bias.** Fitting and valuing on the same paths lets the rule see the
  future and biases the price up by about 0.3. By default the regressions are fitted
  on an independent set (seed + 1) and the price is computed on the main set.
- **Rule error.** The estimated rule is never optimal. The holder converts a little
  too early (low bias). The issuer calls a little off the boundary, which biases up
  because the issuer is the one who loses.
- **Choice of basis.** A cubic alone placed the conversion boundary so badly that an
  American bond came out 1.9 below its European value, when with $q = 0$ they are
  equal. The hinges remove most of that error.

### Control variate

On a long, very volatile bond the path values have a heavy right tail: the mean is
set by the few paths where the share explodes before the call protection ends. Two
symptoms on ASTS 1.625% 2034 ($\sigma = 99\%$, 7.5 years): the standard error grew
from 0.39 to 0.77 between 20,000 and 80,000 paths, and the price moved by 1.5 from
one seed to the next, at 20,000 as at 80,000 paths. More paths did not help.
The regressions were chasing those tail paths: they underestimated the continuation
at high parity and the holder converted too early.

The conversion shares stopped at the bond's exercise time $\tau$,

$$
Z = D_\tau \kappa_\tau S_\tau
  + \sum_{t<\tau} D_t \kappa_t S_t \bigl(1 - e^{-(p(1-\eta)+q)h}\bigr)
  + \sum_{t_i<\tau} D_{t_i} \kappa\, d_i ,
$$

with $D$ the discount at $r + p$ and $d_i$ the discrete dividends, form a
martingale stopped at a stopping time. Under the hedge model the share
earns $r + p\eta - q$ and is discounted at $r + p$, so it pays out
$p(1-\eta) + q$: the default payment and the dividend yield. Hence
$E[Z] = \kappa S_0$ exactly, in the discrete scheme too, and from any node
$E[Z \mid t_k] = \kappa_k S_k$. Under full dividend protection $\kappa S$ does not
move on the ex-dates, so the $d_i$ term drops. $Z$ is used twice:

- **In the regressions.** The fit targets the time value $Y - Z$, then $\kappa S_k$ is
  added back. At high parity $Y \approx Z$, so the tail paths no longer drive the fit.
- **In the price.** $\bar Y - \beta(\bar Z - \kappa S_0)$, with
  $\beta = \operatorname{cov}(Y, Z)/\operatorname{var}(Z)$, estimated on the
  antithetic pairs.

ASTS, six seeds, instantaneous triggers (hazard PDE: 81.08):

| | 20,000 paths | 80,000 paths |
|---|---|---|
| Without control | 78.91 ± 1.55 | 79.52 ± 1.38 |
| With control | 80.44 ± 0.06 | 80.50 ± 0.05 |

(mean ± standard deviation over seeds). The reported standard error drops from
0.4–0.9 to under 0.1, at the same cost. The control is on by default
(`control_variate=True`); the diagnostics keep `price_without_cv`,
`stderr_without_cv` and `cv_beta`.

**Accuracy** against the TF PDE (no credit, $\sigma = 25\%$, $r = 4\%$, $T = 5$):

| Contract | 20,000 paths | 100,000 paths |
|---|---|---|
| European (exact) | −0.02 ± 0.29 | −0.01 ± 0.13 |
| American, no call | −0.21 ± 0.26 | −0.01 / −0.05 ± 0.12 |
| Callable 110 from year 2 | +0.31 ± 0.14 | +0.14 / +0.20 ± 0.06 |

The two values in a cell are two seeds; ± is one standard error. The callable keeps
about 0.15 per 100 of rule bias. The tests allow four standard errors plus 0.35.

A run with 20,000 paths takes about 1.7 s.

## The three path-dependent clauses

| Option | Effect |
|---|---|
| `soft_call_days=(20, 30)` (default) | callable when the day count reaches 20 of 30; `None` for the instantaneous trigger. Calling is harder: on a bond with a 130% trigger from year 1 the holder gains +1.2 |
| `coco_days=(20, 30)` (default) | conversion allowed during a quarter if the condition held over the last 30 days of the previous quarter; `ContingentConversion.quarter_start` places the calendar quarters (filled by the library). Before the first quarter end the condition is read on $S_0$ |
| `adjust_conversion_ratio=True` | full dividend protection, $\kappa \leftarrow \kappa S/(S-D)$ at each dividend of the market |

**Check of the protection.** $\kappa S$ is continuous across every dividend, so the
parity path is the same as without dividends. With the same random numbers, the
protected price equals the no-dividend price to $10^{-9}$, even with a call and a put
in cash. The "no dividend" rule of the other pricers is therefore exact for these
contracts. It would stop being exact for a clause that depends on $S$ alone, such as
a call trigger on $S$ while $\kappa$ grows.

## Greeks in the GUI

Greeks are computed by central bumps with common random numbers (same seed): the
spot is bumped by 2% and the vol by 2 points. The profiles against $S$ are switched
off for this model, because they would need 13 × 9 Monte Carlo prices.

**Frozen exercise rule.** Each price fits its own exercise rule (the regressions).
Refitted on the up and down markets, the rule moves between the two prices, and
the finite difference divides that noise by a small bump. The bump Greeks therefore
fit the rule once, on the base market, and value every bumped market with it
(`MonteCarloPricer.with_frozen_rule`). The optimal rule is stationary, so keeping
it fixed changes the price only to second order (envelope theorem). The contract
rolled by a day for Theta has another decision grid and keeps its own fit.

Standard deviation over seeds, AMZN 0.75% 2030 (snapshot of 2026-12-21), 20,000
paths, 2% spot bump:

| | Refitted rule | Frozen rule |
|---|---|---|
| Delta / κ, flat σ, trading-day triggers | 4.7 pts | 1.7 pts |
| Delta / κ, Heston | 1.8 pts | 1.1 pts |
| Minimum-variance Delta / κ, Heston | 2.8 pts | 1.0 pt |
| Vega √θ, Heston | 0.036 | 0.007 |

On ASTS 1.625% 2034 (σ = 99%, four seeds, 20,000 paths, frozen rule, hazard PDE
in brackets), the control variate makes the Delta and the Vega usable:

| | Without control | With control |
|---|---|---|
| Delta (PDE 1.004) | 0.931 ± 0.324 | 0.969 ± 0.010 |
| Vega (PDE 0.185) | 0.152 ± 0.147 | 0.166 ± 0.006 |
| Gamma (PDE 0.0067) | 0.177 ± 0.984 | 0.033 ± 0.036 |

What remains comes from paths whose decision flips with the bump: their value jumps
between the realised value and the conversion value, a discontinuity that only more
paths reduce. **Gamma is not usable**: its standard deviation over seeds exceeds
its value, with or without the control. The GUI says so next to it. Read the Delta to about ±1 point of the conversion shares at 20,000
paths.

## Tests

`tests/integration/test_monte_carlo.py`:

- European against the closed form;
- American, callable and callable-putable against the TF PDE;
- hedge model against the hazard PDE for two default models;
- discrete dividends against the PDE;
- reproducibility and validation;
- soft call on 20 of 30 days;
- trading-day contingent conversion bounded by the free-period and any-time values;
- full protection equal to no dividend;
- Strategy 2030B from the library.

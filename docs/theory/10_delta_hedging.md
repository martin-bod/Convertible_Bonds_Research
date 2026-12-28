# 10. Delta hedging and P&L attribution

Implementation: `hedging/surface.py` (`ValueSurface`, `breakeven`),
`hedging/paths.py` (`simulate_paths`, `DefaultScenario`),
`hedging/simulator.py` (`delta_hedge`).

## Why a simulator

A model price compared with a market price is a *static* statement: the bond is
cheap by so much. A convertible arbitrageur earns that edge only by holding the bond
and hedging it, and on the way pays the time decay, the carry, the stock borrow
fee and the trading costs. The P&L depends on the volatility the share actually
realises. The simulator replays this trade along share price scenarios.

## Value surface

The PDE (note 6, or the hedge model of note 9) is solved once with
`keep_history=True`, so the value is available on the whole grid
$(t_n, S_j)$. Row $n$ is the value just after $t_n$: exercise applied, the coupon
paid at $t_n$ excluded. Between two time nodes the value is interpolated between
the ex-coupon value at $t_n$ and the cum-coupon value at $t_{n+1}$, so the coupon
accretes into the price and drops out on its payment date. In $S$, the value is
interpolated linearly in $S$ (exercise values $\kappa S$ are then exact), and
Delta and Gamma come from centred differences in $x = \ln S$:

$$
\Delta = \frac{V_x}{S}, \qquad \Gamma = \frac{V_{xx} - V_x}{S^2}.
$$

At $t = 0$ and $S_0$ these are exactly the grid Greeks of `pde_greeks` (note 7).

## Scenarios

Before default the share follows a geometric Brownian motion with the *realised*
volatility $\sigma_{real}$, which need not equal the pricing volatility. Default
(optional) arrives with intensity $p(S) = p_0 (S/S_{ref})^\alpha$, and the share
then jumps to $S(1 - \eta)$, as in the hedge model:

$$
\frac{dS}{S} = (\mu + p\eta)\,dt + \sigma_{real}\,dW - \eta\,dN.
$$

$\mu$ is the expected total return of the share, jump included. Under the hedger's
risk-neutral measure $\mu = r - q - b$; a real-world drift (a view on the share)
can replace it. `DefaultScenario.from_model` builds the scenario of a `HazardModel`
(recovery of the face only). $\sigma_{real}$ may change from step to step (a regime
change, `volatility` given as one value per step).

### Implied volatility shock

The marks need not stay on the surface solved at $t = 0$. With
`Remark(time, surface)` the hedger re-marks the bond at $t_s$ on a second surface,
normally solved at a shocked implied volatility $\sigma + \delta\sigma$
(`market.bumped(volatility=δσ)`). From $t_s$ on the book is valued, rebalanced to
the new Delta and exercised on that surface. The jump of the mark at $t_s$,

$$
\text{vega} = V_{\sigma+\delta\sigma}(t_s, S_{t_s}) - V_\sigma(t_s, S_{t_s}),
$$

is booked as its own P&L component. When the realised volatility follows the new
implied level after the shock, the expected P&L is this vega jump, accrued at $r$ to
the horizon (test below). A shock with an unchanged realised vol, by contrast, turns
into a gamma-versus-theta loss (or gain) over the remaining life.

### Heston world

`simulate_paths(..., heston=HestonParameters)` makes the realised volatility
stochastic: the variance follows $dv = \kappa(\theta - v)\,dt + \xi\sqrt{v}\,dW_v$
with $d\langle W, W_v\rangle = \rho\,dt$, in full truncation Euler as in the Monte
Carlo pricer (note 18), and each share step uses $\sqrt{v^+}$ of the start of the
step. The bond stays marked and hedged on the flat-volatility surface. The study
measures what a desk that hedges at one implied volatility loses when the realised
volatility is stochastic and moves against the share ($\rho < 0$). It does not give
a Heston Delta. The marks would need $V(t, S, v)$, which neither a 1-D PDE nor a
Monte Carlo price on every path and date provides. A PDE solved at the Heston
effective volatility $\sqrt{\theta + (v - \theta)(1 - e^{-\kappa\tau})/(\kappa\tau)}$
misses the Monte Carlo Heston price by 0.6 to 3.5 points on the library bonds
(AMZN, BABA, MSTR). The smile matters too much for one effective volatility.

GUI: *Heston world* in the Hedging tab, with the *Heston* volatility choice.
Library bonds, snapshot of 2026-12-21, hedge-model PDE surface, 1 year, daily
rebalancing, 4,000 paths, no default:

| Bond | P&L std, flat world | P&L std, Heston world | Realised vol 5% / median / 95% |
|---|---|---|---|
| AMZN 0.75% 2030 | 0.29 | 0.49 | 35 / 40 / 47% |
| BABA 0% 2032 | 0.19 | 1.28 | 30 / 51 / 74% |
| MSTR 0% 2030 | 0.38 | 1.00 | 68 / 105 / 148% |

The flat world uses the pricing volatility as the realised one. The mean P&L is
positive in both worlds because the surviving paths earn the credit spread without
any default. It is higher in the Heston world because the median realised
volatility is above the pricing volatility ($\sqrt{v_0}$ above it). The gamma
P&L is then paid on a random volatility, so the dispersion grows with $\xi$:
×1.7 on AMZN ($\xi = 0.12$), ×7 on BABA ($\xi = 0.47$).

## The book

At $t = 0$: buy one bond at the purchase price $P_0$, short $h\Delta_0$ shares
($h$ is the hedge ratio), and fund the cash at $r$ ($r + $ funding spread while it
is negative). Over each step $(t_{k-1}, t_k]$:

| Flow | Amount |
|---|---|
| Interest on cash | $\text{cash}\,(e^{r\,dt} - 1)$ |
| Dividends paid on the short | $-q\,\Delta S\,dt$ |
| Stock borrow fee | $-b\,\max(\Delta, 0)\,S\,dt$ |
| Coupons | coupons paid in the step (the final coupon is part of the payoff) |
| Rebalancing | every `rebalance_every` steps, the short is reset to $h\Delta(t_k, S_k)$ |
| Trading costs | `share_cost_bps` of the traded share notional |

The position ends at maturity ($\max(\kappa S + c_{conv}, R + c_N)$), on exercise
(the surface value equals the conversion, put or call value of the first PDE node
at or after $t_k$), or on default (the holder gets $\max(RF, \kappa S(1-\eta))$,
conversion only while it is allowed). The short is then bought back; on conversion
the shares received cover it.

## P&L attribution

With the Greeks of the previous date, the change in the book over a step splits into

$$
\Delta\Pi =
\underbrace{V(t_k, S_{k-1}) - V(t_{k-1}, S_{k-1})}_{\text{theta}}
+ \underbrace{\tfrac12 \Gamma\,\Delta S^2}_{\text{gamma}}
+ \underbrace{(\Delta - h_{held})\,\Delta S}_{\text{delta slippage}}
+ \text{vega} + \text{carry} + \text{costs} + \text{residual}.
$$

The final P&L is the sum of these components over the steps, plus the initial
edge $V_0 - P_0$ (`HedgeResult.components`; the sum is exact). The default steps
are booked as a whole in `default`.

## Break-even volatility

Over $dt$ the expected P&L of the hedged book is
$(\theta + \text{carry})\,dt + \tfrac12\Gamma S^2\sigma_{real}^2\,dt$, so it breaks
even at

$$
\sigma_{be} = \sqrt{\frac{-2(\theta + \text{carry})}{\Gamma S^2}},
\qquad
\text{carry} = r(\Delta S - V) - q\Delta S - b\max(\Delta, 0)S .
$$

For the TF model the pricing equation gives
$\theta + \text{carry} = -\tfrac12\sigma^2S^2\Gamma - r_c C$: without credit
spread $\sigma_{be} = \sigma$, and with a spread the cash component's carry
$r_c C$ pays part of the decay, so $\sigma_{be} < \sigma$. Of course this carry
is the price of the default risk, which a TF book never sees on paths without
default. `breakeven` reports $\sigma_{be}$ and the daily break-even move
$\sigma_{be} S/\sqrt{365}$.

## Checks (`tests/integration/test_hedging.py`)

* Surface: price and grid Greeks at $(0, S_0)$ equal the pricer's; the coupon
  drops out on its payment date.
* Consistent scenario (realised = pricing volatility, risk-neutral drift, no
  credit or the hedge model's own default process): mean discounted P&L zero
  within four standard errors, for TF and for the hedge model with defaults.
* Discrete hedging error: the P&L standard deviation scales as
  $1/\sqrt{\text{number of rebalancings}}$ (weekly against daily, ratio
  $\sqrt{252/52}$).
* Realised volatility above or below the pricing volatility gives a significant
  gain or loss; costs and a cheaper purchase price shift the P&L as expected.
* Exercise: forced conversion on a call and holder put are detected on their dates.
* Volatility scenarios: a realised-vol regime change is reproduced by the paths; an
  implied vol shock books exactly the difference of the two surfaces as vega, the
  components still sum to the P&L, and with the realised vol following the shock the
  mean P&L equals the vega jump accrued at $r$.

## Credit hedge: which Delta when the spread moves with the share

`hedging.compare_hedges` (`scripts/credit_hedge_study.py`) sets a **world**: the
hedge model with $p(S) = p_0 (S/S_{ref})^\alpha$, so the spread widens as the share
falls. The bond is marked and exercised on the world's surface, and each hedger
shorts the Delta of its own model (`delta_hedge(..., hedge_surface=)`). Paths,
defaults and marks are common, so the gaps between hedgers are not Monte Carlo
noise. The hedgers are TF, the hedge model with $\alpha = 0$ (same $p_0$), and the
hedge model with several $\alpha$, including the world's (note 9, *Credit part of
the Delta*).

AFV bond, world $\alpha = -1.5$, η = 1, R = 40 %, one year hedged daily, 4,000
paths. The table gives the P&L standard deviation per bond, over all paths and then
over the paths without default:

| Hedge | spot 40 | spot 70 | spot 100 |
|---|---|---|---|
| TF | 19.03 / 2.19 | 11.54 / 1.05 | 4.86 / 0.86 |
| α = 0 | 19.23 / 2.32 | 11.69 / 1.12 | 4.38 / 0.47 |
| α = −0.5 | 17.97 / 1.71 | 11.09 / 0.72 | 4.19 / 0.41 |
| α = −1.0 | 15.99 / 0.78 | 10.35 / 0.35 | 3.98 / 0.43 |
| **α = −1.5 (world)** | **13.61 / 0.52** | **9.52 / 0.63** | **3.75 / 0.52** |
| α = −2.5 | 9.87 / 2.68 | 7.92 / 1.92 | 3.30 / 0.87 |

The mean P&L is zero for every hedger (±0.08), as it should be when the world is
the pricing model.

- Out of the money, the world's Delta cuts the P&L dispersion by 30 % over all
  paths and by 75 % without default, against TF or a constant hazard. These two
  hedges hold almost no shares at spot 40 (0.035 and 0.022 against 0.48), while the
  spread there moves the bond with the share. TF and $\alpha = 0$ are equally poor.
  Near the money, $\alpha = 0$ already captures most of the gain over TF, because the
  default jump η raises its Delta.
- An $\alpha$ that is wrong by about 0.5 loses part of the gain, but stays well
  ahead of TF. Without default, the neighbouring $\alpha$ of −1.0 sometimes does
  slightly better (spot 70 and 100), which is daily-hedging noise and grid
  effects. Too steep an $\alpha$ (−2.5) brings the diffusion error back to the TF
  level or worse.
- **The model Delta is not the minimum-variance hedge.** Over all paths, the
  dispersion keeps falling with a steeper $\alpha$ than the world's: the extra
  shares offset part of the default jump, which no Delta hedge removes (−38 per
  bond on default at spot 40 with the world's Delta).

### Minimum-variance hedge

With shares alone there are two risks, the diffusion and the jump, for one hedge
ratio $h$. Over $dt$ the diffusion moves the hedged book by
$(V_S - h)\sigma S\,dW$, and a default (probability $p\,dt$) moves it by
$V_D - V + h\eta S$. Here $V_D$ is the bond just after default: $RF$, or the
shares $\kappa S(1-\eta)$ when converting is allowed and worth more. The variance
per unit of time,
$(V_S - h)^2\sigma^2 S^2 + p\,(V_D - V + h\eta S)^2$, is smallest at

$$h_{MV} = \frac{\sigma^2\, V_S + p\,\eta^2\, h_J}{\sigma^2 + p\,\eta^2},
\qquad h_J = \frac{V - V_D}{\eta S}.$$

It is a weighted mean of the model Delta $V_S$ and the jump-to-default hedge
$h_J$, which leaves the book flat on default. The weights are the share variances
from the diffusion ($\sigma^2$) and from the jump ($p\eta^2$).
`hedging.JumpAwareHedge` gives either ratio, and `credit_hedgers(...,
jump_aware=True)` adds both to the study (labels `h_MV`, `h_J`). World
$\alpha = -1.5$, same paths as above:

| Spot | Hedge | Δ0 | std | std no default | mean default |
|---|---|---|---|---|---|
| 40 | α = −1.5 (model Delta) | 0.48 | 13.61 | 0.52 | −37.8 |
| 40 | $h_{MV}$ | 1.17 | **6.91** | 6.14 | −8.6 |
| 40 | $h_J$ | 1.38 | 8.07 | 8.33 | +1.1 |
| 70 | α = −1.5 (model Delta) | 0.41 | 9.52 | 0.63 | −39.5 |
| 70 | $h_{MV}$ | 0.73 | **6.19** | 4.95 | −15.9 |
| 70 | $h_J$ | 0.95 | 8.13 | 8.22 | +0.9 |
| 100 | α = −1.5 (model Delta) | 0.71 | 3.75 | 0.52 | −13.5 |
| 100 | $h_{MV}$ | 0.77 | **2.61** | 2.04 | −6.4 |
| 100 | $h_J$ | 0.83 | 3.80 | 3.82 | +0.4 |

- $h_{MV}$ cuts the total dispersion by a further 30 to 50 % from the model Delta.
  The jump hedge $h_J$ removes the default loss, but it swaps it for diffusion noise
  that is just as large.
- The cost is visible: out of the money, $h_{MV}$ shorts more shares than the
  conversion ratio (1.17 for 1 at spot 40). The P&L without default becomes ten
  times noisier, and becomes a bet on default. Only the default pays for that
  short. If the real intensity is lower than the model's $p$, the hedger carries a
  large short for nothing.
- It all rests on $p(S)$, so on $p_0$ and $\alpha$, more than the Delta does: the
  weight $p\eta^2$ grows as the share falls.
- In practice the Delta of the model with a calibrated $\alpha$ is the hedge of
  the diffusion and the spread. The jump is hedged apart, with a CDS or a put,
  sized from $h_J - V_S$. $h_{MV}$ is the best one can do with shares alone; it is
  a ceiling on what a share-only hedge can achieve, rather than a desk rule.

## Limits

* The hedge uses shares only: no credit hedge (CDS) or vega hedge. The
  minimum-variance ratio trades the diffusion against the default jump, and does
  not remove either.
* Rates and spread stay constant along a path, so the credit P&L of a real book is
  absent; the implied volatility moves only through the single deterministic shock
  (no stochastic implied vol, no vega hedge). The Heston world makes the *realised*
  volatility stochastic, but the marks and the Delta stay at the flat pricing vol.
* Exercise is checked on the hedge dates only, with the rights of the next PDE
  node; soft-call path conditions (20 of 30 days) are not modelled.
* Default recovery on the face only (no bond-component recovery in the scenario).

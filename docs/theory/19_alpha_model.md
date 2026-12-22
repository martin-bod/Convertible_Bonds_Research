# 19. The alpha model: the credit in the Delta

This note gathers in one place what the library implements and has measured on the
"alpha model" of convertible desks. In this model the default risk of the issuer
rises as its share falls, and the hedge shorts more shares to cover it. The details
are in notes 9 (model and credit Delta), 10 (hedge study) and 17 (calibration of
$\alpha$); this note keeps the reasoning and the results.

## 1. The desk problem

A convertible arbitrage book is long the bond and short shares. The textbook Delta
treats the bond floor as fixed: when the share falls, the bond tends to its floor
and the Delta to zero. In practice the floor is not fixed. A falling share
signals a weaker issuer: the credit spread widens and the floor sinks with the
share. A book hedged with the textbook Delta is then under-hedged exactly when the
share collapses. The loss comes from the credit, through the share.

Desks correct for this with a credit-adjusted Delta that rises as the share falls,
behaving like a short put whose strike slides down with the spot. The link between
the share and the default risk is an exponent $\alpha$, calibrated bond by bond.

## 2. The model

The hedge model of Ayache, Forsyth and Vetzal (2003) gives that link a precise
form (note 9). Default arrives as a Poisson event with intensity

$$p(S) = p_0 \left(\frac{S}{S_{ref}}\right)^{\alpha}, \qquad \alpha < 0,$$

with $S_{ref}$ the conversion price and $p_0 = r_c/(1-R)$ implied from the credit
spread $r_c$ at that level. On default the share jumps by a fraction $\eta$ and
the bond pays the recovery $RF$, or the post-default shares if converting is worth
more. The spread implied by the model at spot $S$ is $p(S)(1-R)$. With
$\alpha = -1.2$ it is 2.3 times wider when the share halves.

Three models make three different hedges:

| Model | Credit | Link to the share |
|---|---|---|
| Tsiveriotis–Fernandes (note 5) | spread discounts the cash part | none |
| Hedge model, $\alpha = 0$ | constant hazard, share jumps by $\eta$ | through the jump only |
| Hedge model, $\alpha < 0$ | hazard rises as the share falls | jump and intensity |

## 3. The credit part of the Delta

`risk.credit_delta(bond, market, model)` solves the three models on one grid and
splits the Delta (note 9). For the AFV bond (5 years, conversion price 100,
$\sigma$ = 20 %, spread 2 %), with $\eta = 1$, $R = 40$ % and $\alpha = -1.2$:

| Spot | Δ TF | Δ α = 0 | Δ α = −1.2 | α part | ∂Δ/∂α |
|---|---|---|---|---|---|
| 40 | 0.035 | 0.022 | 0.364 | +0.342 | −0.386 |
| 70 | 0.264 | 0.258 | 0.372 | +0.115 | −0.114 |
| 100 | 0.634 | 0.686 | 0.703 | +0.017 | −0.017 |
| 130 | 0.881 | 0.916 | 0.907 | −0.009 | +0.004 |

- Out of the money the credit is the whole hedge: at spot 40 the alpha Delta is ten
  times the TF Delta. Its Delta no longer falls to zero as the share falls.
- Near the money the difference is a few points. Deep in the money it turns
  slightly negative, because default is then less likely than at $S_{ref}$.
- $\partial\Delta/\partial\alpha$ is largest where the effect is largest, so the
  hedge out of the money is only as good as $\alpha$.

## 4. Calibrating α bond by bond

The listed options carry information on the credit: a default makes low-strike
puts pay their full strike, which lifts the low strikes of the smile, and
$\alpha < 0$ steepens the skew. `calibration.calibrate_hazard_model` fits
$(\sigma, p_0, \alpha)$ to the smile and the credit spread together (note 17).

**The smile alone does not pin $\alpha$.** A steeper $\alpha$ with a lower $p_0$
or $\sigma$ gives an almost identical smile, so the objective has a flat valley
along $\alpha$. Even on a synthetic smile made with $\alpha = -1.5$, a light prior
at −0.5 moves the fit to −0.72 at a cost below 0.3 vol point. On real snapshots
the free fit lands anywhere from −4.5 (AMZN) to −0.1 (ASTS).

Two remedies, as on desks:

- **a prior**: $\alpha$ is pulled towards −1, the middle of the usual −2 to −0.5
  range, with a weight of 0.2 (a gap of 1 in $\alpha$ costs 0.2 vol point per
  strike). It moves $\alpha$ where the smile asks for it, and holds it near −1
  along the flat valley;
- **a desk value**: `credit_model.alpha` in the term sheet fixes $\alpha$, and the
  fit keeps only $\sigma$ and $p_0$.

| Bond | α free | α, prior weight 0.2 | α, prior weight 1 |
|---|---|---|---|
| AMZN | −4.47 | −2.48 | −1.05 |
| MSTR | −0.43 | −0.43 | −0.46 |
| BABA | −0.75 | −0.81 | −0.97 |
| ASTS | −0.07 | −0.12 | −0.46 |

**What $\alpha$ is for.** It serves the hedge. If $\alpha$ is calibrated to the
convertible's own price, the model matches the market by construction and no
arbitrage signal is left. A rich or cheap signal must come from inputs that do not
use the bond's price (the option surface, the credit curve), and the bond's price
is then compared with the model.

## 5. Does the alpha Delta hedge better?

`hedging.compare_hedges` answers it by simulation (note 10). The **world** is the
hedge model with a given $\alpha$: the spread widens as the share falls, and
defaults happen at the rate $p(S)$. The bond is marked and exercised on the
world's surface, so only the Delta differs between hedgers. Paths and defaults are
common, so the gaps are not Monte Carlo noise. AFV bond, world $\alpha = -1.5$,
one year hedged daily, 4,000 paths. The table gives the P&L standard deviation per
bond, over all paths and then over the paths without default:

| Hedge | spot 40 | spot 70 | spot 100 |
|---|---|---|---|
| TF | 19.03 / 2.19 | 11.54 / 1.05 | 4.86 / 0.86 |
| α = 0 | 19.23 / 2.32 | 11.69 / 1.12 | 4.38 / 0.47 |
| α = −1.0 (calibration error) | 15.99 / 0.78 | 10.35 / 0.35 | 3.98 / 0.43 |
| **α = −1.5 (world)** | **13.61 / 0.52** | **9.52 / 0.63** | **3.75 / 0.52** |
| α = −2.5 (too steep) | 9.87 / 2.68 | 7.92 / 1.92 | 3.30 / 0.87 |

The mean P&L is zero for every hedger (±0.08), as it must be when the world is the
pricing model. This checks the set-up.

1. **The alpha Delta works.** Out of the money it cuts the P&L dispersion by 30 %
   over all paths and by 75 % without default, against TF. TF and $\alpha = 0$ are
   equally poor there: they hold almost no shares (0.035 and 0.022 at spot 40,
   against 0.48).
2. **A calibration error costs part of the gain, not all of it.** An $\alpha$
   wrong by 0.5 still does clearly better than TF. Too steep an $\alpha$ brings
   the diffusion error back to the TF level or above.
3. **No Delta removes the default jump.** With the world's Delta, a default still
   costs 38 per bond at spot 40.

## 6. The minimum-variance hedge

Shares alone face two risks, the diffusion and the jump, with one hedge ratio $h$.
Over $dt$ the variance of the hedged book is

$$(V_S - h)^2\sigma^2 S^2 + p\,(V_D - V + h\eta S)^2 ,$$

with $V_D$ the bond just after default. It is smallest at

$$h_{MV} = \frac{\sigma^2\, V_S + p\,\eta^2\, h_J}{\sigma^2 + p\,\eta^2},
\qquad h_J = \frac{V - V_D}{\eta S}.$$

$h_{MV}$ is a weighted mean of the model Delta $V_S$ and of the jump-to-default
hedge $h_J$, which leaves the book flat on default. The weights are the share
variances from the diffusion and from the jump (`hedging.JumpAwareHedge`). Same
world and paths as above:

| Spot | Hedge | Δ0 | std | std no default | mean default |
|---|---|---|---|---|---|
| 40 | model Delta, α = −1.5 | 0.48 | 13.61 | 0.52 | −37.8 |
| 40 | $h_{MV}$ | 1.17 | **6.91** | 6.14 | −8.6 |
| 40 | $h_J$ | 1.38 | 8.07 | 8.33 | +1.1 |
| 70 | model Delta, α = −1.5 | 0.41 | 9.52 | 0.63 | −39.5 |
| 70 | $h_{MV}$ | 0.73 | **6.19** | 4.95 | −15.9 |
| 100 | model Delta, α = −1.5 | 0.71 | 3.75 | 0.52 | −13.5 |
| 100 | $h_{MV}$ | 0.77 | **2.61** | 2.04 | −6.4 |

- $h_{MV}$ cuts the total dispersion by a further 30 to 50 %.
- It pays for it out of the money: it shorts more shares than the conversion ratio
  (1.17 for 1 at spot 40), and the P&L without default becomes about ten times
  noisier. The large short is a bet on default. If the real intensity is lower than
  the model's $p$, the hedger carries it for nothing.
- It depends on $p(S)$, so on $p_0$ and $\alpha$, even more than the Delta does.

## 7. What a desk takes from it

- Hedge the diffusion and the spread with the Delta of the hedge model, using a
  calibrated $\alpha$: smile fit with a prior, or a desk value. This is where the
  measured gain is, and it survives a calibration error of the size seen on real
  snapshots.
- Hedge the jump apart with a second instrument (CDS, put), sized from
  $h_J - V_S$. Shares alone cannot hedge both risks. $h_{MV}$ is the best they can
  do, and is a ceiling on what shares achieve rather than a rule to trade.
- Look for arbitrage with prices built from independent inputs, never with an
  $\alpha$ taken from the bond's own price.

## 8. Limits

- The world in the study is the model itself: real spreads also move without the
  share (spread shocks, rating events), and $\alpha$ may change over time.
- One bond (AFV), $\eta = 1$, $R$ = 40 %, constant implied volatility, daily
  rebalancing without costs.
- $p_0$ is anchored to a rating-bucket spread (note 15), not to the issuer's own
  spread.

## Code map

| Step | Function |
|---|---|
| Credit Delta | `risk.credit_delta`, `risk.CreditDelta` |
| Calibration of α | `calibration.calibrate_hazard_model(..., alpha_prior=, alpha_weight=, fix_alpha=)`, `gui.library_service.joint_calibration` |
| Desk α | term sheet `credit_model.alpha`, `TermSheet.desk_alpha` |
| Hedge study | `hedging.compare_hedges`, `hedging.credit_hedgers`, `scripts/credit_hedge_study.py` |
| Jump-aware hedges | `hedging.JumpAwareHedge`, `hedging.MinVariance` |

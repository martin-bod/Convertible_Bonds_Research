# 17. Joint calibration of volatility and credit

`cbresearch.calibration.joint` (`calibrate_hazard_model`). CB Pricer Arb: *Fit default to
smile + spread*.

## Why calibrate both at once

The hedge model (note 9) adds a Poisson default to the share. With total default
($\eta = 1$) the share drops to zero, and between defaults it drifts up to make up
for that:

$$
\frac{dS}{S} = (r - y + p(S))\,dt + \sigma\,dW - dN,
\qquad p(S) = p_0 \left(\frac{S}{S_{ref}}\right)^{\alpha}.
$$

The same process prices the listed options. The options then carry part of the
credit risk. A default makes an out-of-the-money put pay its whole strike, so $p_0$
lifts the low strikes of the smile, and $\alpha < 0$ (default more likely when the
share falls) steepens the skew. Read this way, the Black–Scholes implied
volatility of an option has two parts: the diffusion $\sigma$ and the default jump.

The usual practice prices the convertible with the surface's implied volatility at
the conversion price **and** a hazard rate taken from the credit spread. This counts
the default risk twice: once in the implied vol, once in the hazard rate. The joint
calibration finds the $\sigma$, $p_0$ and $\alpha$ that reproduce the smile and the
spread together, so that each risk is counted once.

## European calls in the model

After default a call is worth nothing. Its value solves, in $x = \ln S$ and time to
expiry $\tau$,

$$
V_\tau = \tfrac12\sigma^2 V_{xx} + \big(r - y + p - \tfrac12\sigma^2\big) V_x - (r + p)\,V,
$$

with $V = 0$ at the bottom of the grid and $V = S e^{-y\tau} - K e^{-(r + p)\tau}$
at the top. All the strikes of an expiry share the operator, so they are solved
together (one right-hand side per strike). There are two fully implicit (Rannacher)
steps, then Crank–Nicolson, with upwinding where the hazard drift dominates. Puts
follow from put-call parity, which still holds: the discounted share, jump included,
is a martingale.

**Check.** With a constant hazard a call is the Black–Scholes call at the rate
$r + p$:

$$
C = e^{-rT}\,\mathbb{E}\big[(S_T - K)^+ \mathbf 1_{\text{no default}}\big]
  = \mathrm{BS}(S, K, T;\ r + p,\ y,\ \sigma).
$$

The PDE matches it within 0.01 (test `test_constant_hazard_calls_are_black_scholes_at_r_plus_p`).

## Objective

The model prices are converted to Black–Scholes implied volatilities and compared
with the calibrated surface (note 11, whose volatilities are de-Americanised). Over
the $n$ strikes of the chosen expiries the fit minimises

$$
\sum_{i=1}^{n} \big(\sigma^{model}_i - \sigma^{market}_i\big)^2
+ n\,w^2 \big(p_0(1 - R) - s\big)^2 .
$$

Here $s$ is the market credit spread and $p_0(1 - R)$ the spread of the calibrated
hazard at $S_{ref}$, the link of the hedge model (AFV 2003, eq. 3.6):

- with $w = 1$, a 100 bp spread gap costs as much as a 1 vol point error on every
  strike;
- with $w = 0$, the hazard comes from the options alone: this is the **credit
  implied by the equity options**;
- with a large $w$, $p_0$ is pinned to the spread, and $\sigma$ and $\alpha$ are fitted
  to the smile.

Bounds: $\sigma \in [1\%, 300\%]$, $p_0 \in [0, 2]$, $\alpha \in [-5, 1]$. `fix_alpha`
holds $\alpha$ fixed (0: constant hazard). The GUI fits the slice nearest to the
bond's horizon (first put, else maturity), with $S_{ref}$ the conversion price and
$w = 1$. It also runs $w = 0$ and shows the equity-implied spread.

## Results on the snapshots of 2026-12-21

$R = 40\%$, expiry nearest the horizon. RMS error in vol points.

| Bond | Spread (FRED curve) | Options alone: spread | Fitted σ / α | RMS fit / flat vol | Surface σ |
|---|---|---|---|---|---|
| AMZN | 0.59% | 1.07% | 33.6% / −1.74 | 0.38 / 1.40 | 35.3% |
| MSTR | 3.95% | 5.87% | 79.8% / −0.22 | 0.36 / 2.35 | 85.9% |
| BABA | 0.82% | 0.46% | 42.0% / −0.28 | 0.20 / 1.02 | 43.2% |
| ASTS | 4.20% | 4.79% | 88.2% / −0.14 | 0.35 / 1.87 | 95.6% |

- One $\sigma$ and a default intensity explain the whole skew of an expiry within
  0.2–0.4 vol point; a flat vol misses it by 1–2.4 points.
- The spread implied by the options alone is of the same order as the market spread
  for all four issuers. For AMZN and MSTR the options price more default risk than
  the rating index; for BABA, less.
- $\alpha$ is poorly identified. The smile constrains $p_0$ and $\sigma$ well, but a
  steeper $\alpha$ with a lower $p_0$ fits almost as well (the objective has a flat
  valley). Read it as an order of magnitude.

Clean prices (TF PDE and hedge-model PDE, 600 × 400):

| Bond | TF, surface σ and spread | Hedge model, surface σ (double count) | Hedge model, joint fit |
|---|---|---|---|
| AMZN | 103.92 | 104.35 | 102.05 |
| MSTR | 90.55 | 90.69 | 88.20 |
| BABA | 87.69 | 88.01 | 87.03 |
| ASTS | 92.32 | 96.57 | 91.28 |

The joint fit gives a lower price than both usual set-ups. Its diffusion $\sigma$
is lower than the surface's, by 1 to 7 points, because the default jump already
accounts for part of the implied vol. The double count is largest for ASTS (+5.3).

## Prior on α and desk value

The flat valley along $\alpha$ is there even with an exact smile. On a synthetic
smile made with $\alpha = -1.5$, a light prior at −0.5 moves the fit to −0.72 and
the smile error stays below 0.3 vol point. The smile alone cannot pin $\alpha$, and
an unconstrained fit lands wherever the optimiser stops along the valley. Two
remedies, as on convertible desks:

- **Prior** (`calibrate_hazard_model(..., alpha_prior=, alpha_weight=)`). The
  objective gains $n\,(0.01\,w_\alpha)^2(\alpha - \alpha_{prior})^2$: with
  $w_\alpha = 1$ a gap of 1 in $\alpha$ costs a 1 vol point error on every strike.
  The defaults are $\alpha_{prior} = -1$, the middle of the usual −2 to −0.5 range,
  and $w_\alpha = 0.2$.
- **Desk value.** `credit_model.alpha` in the term sheet (`TermSheet.desk_alpha`)
  fixes $\alpha$, and the fit keeps only $\sigma$ and $p_0$.

The library fit (`gui.library_service.joint_calibration`) uses the desk value when
there is one, and the prior otherwise. It also runs the free fit, to show how far
the prior moves $\alpha$. Snapshots of 2026-12-11, anchored fit:

| Bond | α free | smile error | α, w = 0.2 | smile error | α, w = 1 | smile error |
|---|---|---|---|---|---|---|
| AMZN | −4.47 | 0.22 | −2.48 | 0.38 | −1.05 | 0.55 |
| MSTR | −0.43 | 0.74 | −0.43 | 0.74 | −0.46 | 0.75 |
| BABA | −0.75 | 0.74 | −0.81 | 0.74 | −0.97 | 0.74 |
| ASTS | −0.07 | 1.32 | −0.12 | 1.32 | −0.46 | 1.38 |

(smile errors in vol points). The AMZN smile asks for a steep $\alpha$ and keeps
part of it at $w = 0.2$. The others barely move, even though their smile barely
pins $\alpha$ either. A weight of 1 brings every bond near −1. The weight is a
judgment call, which is why the desk value exists.

$\alpha$ serves the hedge (note 9, *Credit part of the Delta*). The rich or cheap
signal of a convertible must come from inputs that do not use its own price.

## Limits

- One constant $\sigma$: the term structure of the implied vol is not reproduced
  across expiries, so the GUI fits one expiry. The local volatility (note 16) is not
  combined with the hazard here.
- Total default only ($\eta = 1$), recovery on the face, $R$ fixed (not identified by
  the options).
- The credit spread is a rating-bucket curve (note 15), not the issuer's.
- Not a stochastic volatility model. Heston remains on the list. With a CB, it would
  need a two-factor PDE or Monte Carlo.

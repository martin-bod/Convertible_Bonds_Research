# 16. Local volatility

Implementation: `calibration/local_vol.py` (`SmoothSmile`, `SmoothSurface`,
`dupire_local_vol`), `market/local_vol.py` (`LocalVolSurface`),
`MarketData.local_vol` / `vol_at`, `pricing/finite_difference/operators.py`
(volatility per node), the TF and hedge-model PDEs, `pricing/monte_carlo/lsm.py`,
`gui/library_service.py` (`local_vol_market`).

The pricers used a single volatility: the calibrated surface read at the conversion
price and the bond's horizon (note 11). A convertible, however, is exposed to the
whole smile:

- near the bond floor, the option is far out of the money and sees the high
  volatilities of the low strikes;
- deep in the money, the option sees the lower volatilities of the high strikes;
- calls, puts and early conversion make the exposure path-dependent.

A local volatility $\sigma(S, t)$ is the simplest model that reprices every
listed European option and moves the volatility with the share price.

## Dupire's formula

With the total implied variance $w(k, T) = \sigma_\text{imp}^2(k, T)\,T$ against the
forward log-moneyness $k = \ln(K/F(T))$, the local variance at $(S, t) = (F(T)e^k, T)$
is (Gatheral 2006, eq. 1.10)

$$
\sigma_\text{loc}^2 = \frac{\partial_T w}
{1 - \frac{k}{w}\partial_k w + \frac14\Big(-\frac14 - \frac1w + \frac{k^2}{w^2}\Big)
(\partial_k w)^2 + \frac12 \partial_{kk} w}.
$$

The numerator is positive when there is no calendar arbitrage. The denominator is
positive when there is no butterfly arbitrage.

## From quotes to a usable surface

The raw surface interpolates linearly in $k$ between quoted strikes. Its second
derivative is therefore zero between strikes and infinite at each strike, which
Dupire's formula cannot use. Three choices make the formula usable:

1. **Quadratic smile per expiry.** Each expiry is replaced by
   $\sigma_i(k) = a + bk + ck^2$, fitted by least squares to its quotes.
2. **Smooth wings.** Beyond the quoted strikes the smile levels off as
   $\sigma_e + \sigma'_e L \tanh((k - k_e)/L)$. Value and slope are continuous,
   and the wing stays bounded. The width is $L = \max(0.25,\ 2\sigma_e|\sigma'_e|T)$.
   - Keeping $\sigma$ flat beyond the quotes, as the raw surface does, leaves a kink
     that no local volatility reproduces. On a 3-year option 20% in the money, it
     cost 1.4% of the price.
   - With a fixed $L = 0.25$, the steep, high-volatility smile of MSTR made the
     denominator vanish.
3. **Time.** The total variance is linear in $T$ between expiries, and
   $\sigma_1(k)^2 T$ before the first one. **After the last expiry** the smile is
   held in standardised moneyness $k/\sqrt{T}$: $w = \sigma_n(k\sqrt{T_n/T})^2 T$.
   - Holding it in $k$ instead makes $\partial_{kk} w$ grow like $T$. The
     denominator then crosses zero within a few years.
   - This matters because listed options stop at 2–2.5 years in the snapshots,
     while the bonds run to 2030–2034. In standardised moneyness the smile flattens
     with the horizon, as observed in markets.

All derivatives are analytic, and $\partial_T w$ is piecewise constant. The local
volatilities are computed on a grid:

- 161 points of $k$ over $\pm\min(\max(1.5,\ 4\sigma\sqrt{T}),\ 4)$;
- 24 rows a year, plus every expiry.

They are clipped to $[3\%, 200\%]$, and the number of clipped points is kept
(`LocalVolSurface.clipped`). It is 0 on the synthetic tests and on the four
snapshots with options.

`LocalVolSurface` stores the grid against $k$, with the forward of the options it
came from. The surface therefore follows the forward rather than staying at fixed
share prices. Values are bilinear between grid points and flat outside.

## In the pricers

| Pricer | Local volatility |
|---|---|
| TF PDE, hedge-model PDE | $\sigma(S, t)$ at the nodes, read at the middle of each time step, in both the diffusion and the drift $-\sigma^2/2$. The operator takes a volatility per node. The TF PDE upwinds where a low local volatility makes the Péclet number exceed 1. |
| Monte Carlo | $\sigma(S, t)$ at the start of each daily step (log-Euler). |
| Trees, closed forms | Not used: the flat `MarketData.volatility` (a recombining lattice needs a constant volatility). |
| Hedging tab | The value surface and the Greeks come from the PDE, so they use the local volatility. The scenarios still simulate a flat realised volatility. |

`MarketData.bumped(volatility=…)` shifts the whole local volatility surface in
parallel, so Vega is the sensitivity to a parallel shift of the local volatilities.

## Validation (`tests/integration/test_local_vol.py`)

- **Flat surface.** A flat implied surface gives a flat local volatility to
  $10^{-10}$. The PDEs and Monte Carlo then give the flat prices to $10^{-6}$.
- **Term structure without skew.** $\sigma_\text{loc}^2 = \partial_T(\sigma^2 T)$
  exactly.
- **Skew plus term structure.** European options at strikes 80, 100 and 125, with
  maturities of 1.5 years (between expiries) and 3 years (beyond the last expiry),
  are priced by the PDE in local volatility. They match Black–Scholes at the
  smoothed implied volatility to within 0.014, or 0.1%.
- **Monte Carlo against the PDE.** Monte Carlo and the hedge-model PDE find the same
  skew effect on an American convertible, to within 4 standard errors.

## Effect on the library (snapshots of 2026-12-11, default model)

| Bond | Flat σ | Local vol | Difference |
|---|---|---|---|
| AMZN 0.75% 2030 | 102.07 | 102.17 | +0.11 |
| MSTR 0% 2030 | 90.26 | 90.18 | −0.08 |
| BABA 0% 2032 | 88.75 | 89.08 | +0.33 |
| ASTS 1.625% 2034 | 83.77 | 83.77 | +0.01 |

Each snapshot has a single usable expiry, so the local volatility has no term
structure from the quotes. Its time dependence comes only from the standardised
moneyness extrapolation.

## Limits

- **Local volatility dynamics.** The smile moves the wrong way when the share moves:
  the forward smile flattens. This mostly affects path-dependent features, here the
  soft call. Stochastic volatility (Heston) or a mixed model would correct it.
- **Smoothing.** A quadratic smile cannot follow a wavy set of quotes. The local
  volatility reprices the smoothed surface, not each quote.
- **One expiry.** With a single expiry per snapshot, the long end depends entirely on
  the extrapolation.
- **No credit–equity link in the smile.** The hedge model adds default on top of the
  local volatility, so the low-strike volatilities count both. With a large spread
  the total downside risk is therefore overstated. A proper treatment calibrates the
  local volatility jointly with the hazard rate (Andersen–Buffum 2003).

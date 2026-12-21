# 11. Calibration of the market inputs

Implementation: `calibration/vanilla.py`, `calibration/carry.py`,
`calibration/vol_surface.py`, `calibration/implied.py`; snapshots in
`market/yahoo.py` (`MarketSnapshot.vol_surface`, `implied_carry`,
`implied_borrow_cost`).

The pricers take flat inputs (note 0). Calibration decides **which** flat volatility,
equity carry, spread or hazard rate a given bond should be priced with, from the
prices the market shows.

## American options

Listed US equity options are American. The put can be worth exercising early, so a
European reading of its price mistakes the early-exercise premium for volatility or
for carry. American prices come from a CRR tree centred on the drift, with the yield
$y = q + b$:

$$
u = e^{(r-y)\Delta t + \sigma\sqrt{\Delta t}}, \quad
d = e^{(r-y)\Delta t - \sigma\sqrt{\Delta t}}, \quad
p = \frac{e^{(r-y)\Delta t} - d}{u - d} = \frac{1}{1 + e^{\sigma\sqrt{\Delta t}}}.
$$

Unlike the textbook $u = 1/d$ tree, $p$ stays in $(0, 1)$ for every volatility, which
the implied-volatility search needs (it starts at $\sigma = 0.1\%$). Implied
volatilities are found by Brent's method on $[0.1\%, 500\%]$.

## Equity carry from put-call parity

Market makers hedge options with the same shares as the convertible hedger, so option
prices carry the same $y = q + b$.

* European: $C - P = S e^{-yT} - K e^{-rT}$, so
  $y = -\ln\big((C - P + K e^{-rT})/S\big)/T$, exactly.
* American: parity is only an inequality. At each strike, $y$ is the yield at which
  the American implied volatilities of the call and the put agree. The call vol rises
  with $y$ (a lower forward needs more volatility) and the put vol falls, so the root
  is unique.

The expiry's yield is the **median** over the strikes in $[0.8 S, 1.25 S]$ quoted on
both sides; the median absolute deviation measures how well the quotes agree. The
borrow cost is $b = \max(y - q, 0)$ with $q$ the trailing dividend yield.

**Caveat.** Parity measures $r - y$, not $y$. With $r$ from the Treasury curve, the
premium of the options' funding rate over Treasuries (the box-spread rate) lands in
$y$. On easy-to-borrow stocks $y - q$ can come out slightly negative: that is the
funding basis, not a borrow cost, hence the floor at 0.

On synthetic American quotes with a skew ($y = 1.2\%$), the American reading recovers
$y$ to $10^{-5}$; the European reading of the same quotes gives $1.67\%$, a 47 bp bias
(`tests/unit/test_calibration.py`).

## Volatility surface

For each expiry $T_i$, the forward is $F_i = S e^{(r-y)T_i}$. Each strike is read from
its **out-of-the-money** option: puts below the forward, calls above. These are the
liquid quotes and, for American options, the ones with the smallest early-exercise
premium. When the out-of-the-money quote is missing (wide spread, no bid), the
in-the-money option stands in only near the forward, $|\ln(K/F)| \le 5\%$. Deep in
the money, quotes are wide and stale and their implied volatility is meaningless: on
Amazon at two months (December 2026), the puts 30–40% in the money were quoted up to
16 above intrinsic value and read as 48% and 107% volatilities against 32% for the
neighbouring calls. Those two points bent the smoothed smile of the expiry (10.6 vol
points of fit error) and made 763 local volatilities clip (note 16); without them the
fit error is 0.5 point and nothing clips.

Interpolation is done in total variance $w = \sigma^2 T$ against log-moneyness
$k = \ln(K/F)$:

* within an expiry, $\sigma$ is linear in $k$, flat beyond the outermost strikes;
* across expiries, $w$ is linear in $T$ at fixed $k$; outside the quoted expiries the
  volatility is held flat.

Linear interpolation of $w$ in $T$ adds no calendar arbitrage. `calendar_violations`
lists the points where the quotes themselves make $w$ decrease between two expiries.

## Volatility of a convertible

The embedded option is struck at the **conversion price** $F/\kappa$. Its effective life
is the **first holder put** if there is one (the holder then gets the bond back at par),
else the maturity. `convertible_volatility` reads the surface there. Listed options
rarely go beyond 2–3 years, so a 5-year convertible uses the last expiry's volatility at
the same log-moneyness.

This is a single-point reading. The local-volatility models use the whole surface
(note 16).

## Implied inputs

`implied_input` solves one field of `MarketData` (Brent's method) so that a pricer
returns a given clean (default) or dirty price: `implied_volatility`,
`implied_credit_spread`, and `implied_hazard` for the hedge model's $p_0$ at fixed
$\eta$, $R$ and $\alpha$. When the price is out of reach over the bracket (for example
below the bond floor for the volatility), the solvers return `None`.

What cannot be calibrated from free data: $\alpha$ (the hazard rate's dependence on the
share price) and $\eta$ (the share jump on default) need a CDS term structure, or CDS
and equity prices over time.

## Real data (Amazon, 2026-12-21)

There are 6 expiries up to June 2029, with 238 calls and 222 puts. Parity on the
2.48-year expiry gives $y = -0.57\% \pm 0.06\%$ (European reading $+0.11\%$), so
$b = 0$. The surface volatility at the conversion price and the 3.07-year horizon is
35.2%, against 36.2% from the single-expiry European reading, so the model price falls
by about 0.55 point.

# 0. Conventions and notation

## Notation

| Symbol | Meaning | Code |
|---|---|---|
| $t$ | time in years from the valuation date ($t = 0$) | |
| $T$ | maturity | `ConvertibleBond.maturity` |
| $S$ | share price; $S_0$ = spot | `MarketData.spot` |
| $\sigma$ | share volatility | `MarketData.volatility` |
| $r$ | risk-free rate, continuously compounded, flat | `MarketData.rate` |
| $q$ | continuous dividend yield | `MarketData.dividend_yield` |
| $r_c$ | issuer credit spread | `MarketData.credit_spread` |
| $y = r + r_c$ | risky rate | `MarketData.risky_rate` |
| $\kappa$ | conversion ratio (shares per bond) | `conversion_ratio` |
| $F$ | face value | `face` |
| $R$ | redemption amount (default $F$) | `redemption_amount` |
| $c_i, t_i$ | coupon amounts and dates | `CouponSchedule` |
| $K_c, K_p$ | dirty call and put prices | `CallSchedule`, `PutSchedule` |
| $V, C, E$ | TF total value, cash component, equity component | `PricingResult` |
| $B$ | bond floor | `PricingResult.bond_floor` |

## Units and prices

* **Times** are year fractions from the valuation date. Dates can be converted with
  the ACT/365F helper `year_fraction`.
* **Prices are dirty, per 100 of face.** A price includes the interest accrued
  since the last coupon date.
* **Call and put prices** are quoted clean in the contract (`ExercisePeriod.price`).
  The pricers use the dirty value $K = K^{clean} + \text{accrued}(t)$.
* **Rates** are flat and continuously compounded. The `DiscountCurve` protocol
  allows term structures later; Version 1 uses `FlatCurve`.

## Credit model

Credit risk enters only through the spread $r_c$, in the Tsiveriotis–Fernandes
sense: promised cash is discounted at $y = r + r_c$, shares at $r$. In the
interpretation of Ayache, Forsyth and Vetzal (2003), this corresponds to a hazard
rate $p$ with recovery $\mathcal R$ and $r_c = p(1-\mathcal R)$. The share price
does **not** jump on default in this model. AFV discuss why that is a weakness
(note 5).

## Contract conventions

**Conversion.** At any time $t$ in the conversion window, the holder can exchange
the bond for $\kappa$ shares. By default, **accrued interest is forfeited** on
conversion (`accrued_on_conversion=False`), which is the market standard. With
`accrued_on_conversion=True`, the holder receives $c_{conv} = \text{accrued}(t)$ in
cash with the shares. The conversion value is therefore

$$
V_{conv} = \kappa S + c_{conv}.
$$

**Maturity payoff.** With $c_N$ the final coupon,

$$
V(S, T) = \max\big(\kappa S + c_{conv},\; R + c_N\big).
$$

The final coupon is paid only on redemption.

**Coupon dates (ex-coupon exercise).** Before maturity, rights are exercised
*ex-coupon* at a coupon date (AFV 2003, eq. 6.4). The accrued interest there is 0,
so call and put prices are clean, and the coupon is added *after* the exercise
decision:

$$
V(t_i^-) = V(t_i^+) + c_i .
$$

The holder therefore always receives a coupon that falls due, and the issuer
cannot call just before a payment to avoid it.

**Soft call.** A call period can carry a trigger $S^*$. The call is then only
available when $S \ge S^*$. The trigger is treated as an instantaneous condition:
no "$m$ out of $n$ days" path dependence in Version 1.

**Exercise policy.** Every lattice and PDE pricer applies the same rule
(`pricing/policy.py`):

$$
V = \max\Big(V_{conv},\; K_p,\; \min\big(V_h,\; \max(K_c, V_{conv})\big)\Big),
$$

where $V_h$ is the continuation (holding) value. The order is: the issuer calls if
$V_h > \max(K_c, V_{conv})$, and the holder then takes the better of cash and
conversion; then the holder puts; then the holder converts. Each node is labelled
with its region: `HOLD`, `CONVERT`, `CALL`, `FORCED_CONVERSION` or `PUT`.

## Events on discrete grids

Trees use uniform time steps, so event dates generally fall between nodes. Each
node $t_n$ owns the cell $[\tfrac{t_{n-1}+t_n}{2}, \tfrac{t_n+t_{n+1}}{2})$:

* a coupon is paid at the single node whose cell contains it;
* an exercise period is active at every node whose cell intersects it.

This snapping costs $O(\Delta t)$, and the cost vanishes when event dates fall on
nodes. The canonical contracts have coupon dates on multiples of 0.5, which are
nodes whenever $N$ is a multiple of 10. The PDE time grid puts every event on a
node, so the mapping is exact there.

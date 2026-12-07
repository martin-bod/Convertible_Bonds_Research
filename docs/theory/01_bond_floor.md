# 1. Bond floor

## Definition

The bond floor (investment value) is the value of the convertible **without its
conversion right**. It is the straight bond with the same coupons and redemption,
issued by the same credit, so it is discounted at the risky rate $y = r + r_c$:

$$
B = \sum_{t_i > 0} c_i\, e^{-y t_i} + R\, e^{-yT}.
$$

$B$ does not depend on $S$. With flat, continuously compounded rates, the yield to
maturity of $B$ is $y$ itself (`yield_to_maturity` recovers it by root finding,
which is a consistency check). The modified duration equals the Macaulay duration

$$
D = \frac{1}{B}\sum_i t_i\, a_i\, e^{-y t_i}, \qquad
\frac{\partial B}{\partial y} = -D\,B,
$$

where $a_i$ are all the cash flows, redemption included.

## Put-adjusted floor

When the holder has a put, the straight bond is worth at least the put.
`put_adjusted_bond_floor` values the *straight bond with the put*. Rates are
deterministic, so the put is exercised at the first opportunity where the dirty put
price exceeds the value of continuing to hold the straight bond. Candidate times
are the ends of each put period and the coupon dates inside it.

## What the bond floor is and is not

* For a **non-callable** convertible, $V \ge B$ in every model of this library.
  Never converting is an admissible policy: it pays exactly the cash flows of $B$,
  and in the TF model all of them are discounted at $y$. The optimal policy is
  worth at least as much.
* With **calls**, $V < B$ is possible. The issuer can force an early exchange for
  $K_c$, which is worth less than the remaining coupons.
* $B$ is a **benchmark, not a component** of the TF price. The TF cash component
  $C$ counts only the cash paid in the states where the bond is not converted, so
  $C \le B$ for a non-callable, non-putable bond. In the conversion region, $C$
  tends to the conversion cash (0 by default) while $B$ is unchanged (note 5).

## Market metrics (`analytics/metrics.py`)

| Metric | Formula |
|---|---|
| parity (conversion value) | $\kappa S$ |
| conversion premium | $V / (\kappa S) - 1$ |
| investment premium | $V / B - 1$ |
| break-even spot | $V / \kappa$ |

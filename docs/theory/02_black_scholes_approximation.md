# 2. Black–Scholes approximation

## Decomposition of the maturity payoff

With conversion allowed only at $T$, the payoff splits into a bond and $\kappa$
calls:

$$
\max(\kappa S_T + c_{conv},\, R + c_N)
= (R + c_N) + \kappa \max(S_T - K, 0),
\qquad
K = \frac{R + c_N - c_{conv}}{\kappa}.
$$

$K$ is the *maturity conversion strike* (`ConvertibleBond.maturity_conversion_strike`).
With the default conventions ($R = F$, $c_{conv} = 0$), $K = (F + c_N)/\kappa$:
the final coupon raises the strike.

## The approximation

$$
V_{BS} = B + \kappa\, C_{BS}(S, K, T;\, r, q, \sigma),
\qquad
C_{BS} = S e^{-qT} N(d_1) - K e^{-rT} N(d_2),
$$

$$
d_{1,2} = \frac{\ln(S/K) + (r - q \pm \tfrac12\sigma^2) T}{\sigma\sqrt T}.
$$

The bond floor $B$ is discounted at $y = r + r_c$ and the call at $r$.

## Assumptions and limitations

* **Conversion only at maturity.** Early conversion, calls and puts are ignored.
  With `strict=True` (the default), a bond with calls or puts is rejected rather
  than silently mispriced. Even for an American-convertible bond, early conversion
  is never optimal when $q = 0$ and there are no coupons, so the approximation is
  then exact *in the risk-free world*. This is the analytic anchor for the trees
  (note 8).
* **Inconsistent discounting.** On conversion the holder gives up the bond, so the
  strike is paid with a credit-risky asset. Discounting it at $r$ inside the call
  while discounting the bond at $y$ mixes two credit assumptions. The TF European
  closed form (note 5) resolves this, and the gap is known exactly:

$$
V_{TF} - V_{BS} = \kappa K\, N(d_2)\,\big(e^{-rT} - e^{-yT}\big) \;\ge\; 0 .
$$

  The gap vanishes when $r_c = 0$ and grows with moneyness ($N(d_2)$) and maturity.

## Analytic Greeks

`BlackScholesApproximation.greeks` differentiates $B + \kappa C_{BS}$, with
$\partial B / \partial y = -D B$ for the rate and credit sensitivities. Theta is the
instantaneous rate with the payment calendar fixed: between coupon dates the floor
accretes at $y$, so

$$
\Theta = y B + \kappa\, \Theta_{BS}\quad(\text{per year, then divided by 365}).
$$

The generic bump engine reproduces these Greeks to within $10^{-5}$
(`tests/integration/test_greeks.py`).

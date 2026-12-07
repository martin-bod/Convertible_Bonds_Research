# 3. CRR binomial tree

## Geometry

Cox–Ross–Rubinstein (1979), with $N$ steps of $\Delta t = T/N$:

$$
u = e^{\sigma\sqrt{\Delta t}},\quad d = 1/u,\quad
p = \frac{e^{(r-q)\Delta t} - d}{u - d}.
$$

Level $n$ has the nodes $S_0 u^{2j-n}$, $j = 0..n$. The tree matches the first two
moments of $\ln S$ up to $O(\Delta t^2)$. The probability $p$ lies in $(0,1)$ only
if $\Delta t < \sigma^2/(r-q)^2$. Otherwise `ArbitrageError` is raised, with the
advice to increase $N$.

## Backward induction (`roll_back`)

One engine serves every tree. At each level, from $n = N-1$ down to 0:

1. compute the continuation value $V_h$ from the expectations of the next level,
   using the **discounting scheme**;
2. apply the exercise policy (note 0);
3. add the coupon paid at this node, if any (ex-coupon convention).

At maturity, the holding value is $R + c_N$ and the policy applies conversion.

## Discounting schemes

| Scheme | Continuation value | Comment |
|---|---|---|
| `risk_free` | $V_h = e^{-r\Delta t}\,\mathbb E[V']$ | ignores credit |
| `risky` | $V_h = e^{-y\Delta t}\,\mathbb E[V']$ | treats the equity upside as credit-risky |
| `blended` | $V_h = e^{-(\pi r + (1-\pi) y)\Delta t}\,\mathbb E[V']$ | Goldman Sachs (1994) |
| `tf` | $C_h = e^{-y\Delta t}\mathbb E[C']$, $V_h = C_h + e^{-r\Delta t}\mathbb E[V'-C']$ | Tsiveriotis–Fernandes (note 5) |

For `blended`, $\pi$ is the risk-neutral probability of ending in conversion,
propagated backwards: $\pi = 1$ at converted nodes, 0 at nodes called or put for
cash or redeemed, and $\mathbb E[\pi']$ at held nodes. With $r_c = 0$, all four
schemes give the same price. `CRRPricer` exposes the first three, and
`TFBinomialPricer` is the `tf` scheme on the CRR geometry.

## Smoothing of the last step (Broadie–Detemple)

On the last step, the share price is lognormal, so the expectations of the
maturity values at the nodes of level $N-1$ have closed forms. With
$R_c = R + c_N$, $K = (R_c - c_{conv})/\kappa$ and $F = S e^{(r-q)\Delta t}$:

$$
\mathbb E[C_T] = R_c\,N(-d_2) + c_{conv}N(d_2), \qquad
\mathbb E[E_T] = \kappa F\, N(d_1), \qquad
\mathbb P[\text{conversion}] = N(d_2),
$$

with $d_{1,2}$ computed over one step. This removes the kink of $V$ at the strike,
which is the source of the CRR odd–even oscillation. It also removes the
*discontinuity* of the TF cash component, a digital payoff that otherwise makes
the TF tree converge erratically. The smoothing is skipped when a call or put is
active at maturity or conversion is not allowed there (`smoothing=True` by
default).

## Convergence

* Without smoothing: first order with an oscillating, $N$-parity-dependent error.
  `average_odd_even=True` averages $N$ and $N+1$.
* With smoothing: monotone first order, with an error constant about 6 times
  smaller on the canonical zero-coupon bond (see the validation report).
* Event snapping (note 0) adds an $O(\Delta t)$ error unless event dates are nodes.
* With early exercise constraints on the TF cash component (calls), convergence
  becomes erratic, about $O(N^{-1/2})$. This is a known limitation of TF trees:
  the cash component jumps across a free boundary that moves between nodes. Use
  the PDE for callable bonds (note 6).

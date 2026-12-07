# 5. The Tsiveriotis–Fernandes model

## Idea

A convertible pays either **cash** (coupons, redemption, put and call prices),
which is exposed to issuer default, or **shares**, which in this model are not.
Tsiveriotis and Fernandes (1998) split the value into two parts, each discounted at
its own rate:

* the **cash component** $C$ (also called the cash-only part, or COCB): the value
  of the cash payments the holder receives under the optimal policy, discounted at
  $y = r + r_c$;
* the **equity component** $E = V - C$: the value of the shares the holder
  receives, discounted at $r$.

## Equations

In the continuation region, with $\mathcal L u = \tfrac12\sigma^2S^2u_{SS} + (r-q)Su_S$:

$$
C_t + \mathcal L C - (r + r_c)\,C = 0,
\qquad
V_t + \mathcal L V - r(V - C) - (r + r_c)\,C = 0 .
$$

Subtracting the first from the second gives the decoupled system

$$
C_t + \mathcal L C - (r + r_c)\,C = 0,\qquad
E_t + \mathcal L E - r\,E = 0,
$$

so the two parts are coupled **only through the exercise constraints**.

| Event | $V$ | $C$ |
|---|---|---|
| maturity, redeemed | $R + c_N$ | $R + c_N$ |
| maturity or any time, converted | $\kappa S + c_{conv}$ | $c_{conv}$ |
| put | $K_p$ | $K_p$ |
| call, forced conversion | $\kappa S + c_{conv}$ | $c_{conv}$ |
| call paid in cash, `EQUITY` treatment (TF original) | $K_c$ | $0$ |
| call paid in cash, `CASH` treatment | $K_c$ | $K_c$ |
| coupon date | $+c_i$ | $+c_i$ |

## Treatment of calls (`CallTreatment`)

In the original TF formulation, as restated by Ayache, Forsyth and Vetzal (2003,
eqs. 5.6–5.7), the bond component is set to zero whenever $V \ge B_c$. The call
value is then booked entirely in the equity component and discounted at $r$. This
is `CallTreatment.EQUITY`, the default, and it reproduces the AFV benchmark.

AFV (section 5.2) show that this treatment is inconsistent. A call paid in cash
just before maturity is a promised cash payment, yet it would carry no credit
risk. `CallTreatment.CASH` books the call price in $C$ instead. The difference is
small when calls end in forced conversion, which is the common case, and visible
when the issuer redeems in cash.

## Ayache–Forsyth–Vetzal criticism

AFV embed TF in a hazard-rate framework, with hazard rate $p$, recovery $\mathcal R$
and $r_c = p(1-\mathcal R)$, and show that:

* TF is not a model of default: the share price does not jump on default and
  recovery is implicit. Under their "hedge model" with a share jump, values differ
  and can be inconsistent with TF in some limits;
* the TF split into $C$ and $E$ is the solution of a well-posed system, which they
  solve with a partially implicit treatment of the constraints (note 6);
* the TF cash component jumps across the conversion and call boundaries. This
  "time-dependent knock-out barrier" is what makes naive trees converge slowly.

Version 1 implements TF only. Hazard-rate and structural models are planned for
later versions (`notebooks/08–10`).

## European closed form (`TFEuropeanClosedForm`)

Without calls or puts and with conversion only at $T$, the backward induction can
be solved in closed form. With $K$ the maturity conversion strike (note 2):

$$
E = \kappa S e^{-qT} N(d_1),
\qquad
C = \sum_{t_i < T} c_i e^{-y t_i} + c_{conv} e^{-yT} + \kappa K e^{-yT} N(-d_2),
$$

where $d_{1,2}$ use $r$ and $q$. Compared with the Black–Scholes approximation,

$$
V_{TF} - V_{BS} = \kappa K N(d_2)\,(e^{-rT} - e^{-yT}) \ge 0 .
$$

This formula is the analytic anchor for the TF trees and the TF PDE.

## Bond floor, cash component, equity component

For a non-callable, non-putable bond:

$$
0 \le C \le B, \qquad V \ge \max(B, \kappa S).
$$

* Deep out of the money, $C \to B$ and $E \to 0$: the bond behaves like a straight
  bond.
* Deep in the money, $C \to$ coupons before conversion plus $c_{conv}$, and
  $E \to \kappa S$ (or $\kappa S e^{-qT}$ for European conversion).

$B$ is therefore the limit of $C$ in one regime only. It is never a component of
$V$.

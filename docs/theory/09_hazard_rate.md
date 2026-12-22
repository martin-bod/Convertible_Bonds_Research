# 9. Poisson default: the AFV hedge model

Implementation: `pricing/credit/default_model.py` (`HazardModel`),
`pricing/credit/hazard_pde.py` (`HazardPDEPricer`).
Reference: Ayache, Forsyth and Vetzal (2003), sections 3, 4, 6 and appendix A.2.

## Why another credit model

The TF model (note 5) discounts the cash component at $r + r_c$ and the equity
component at $r$, but it never says **what happens on default**. AFV show that
this leaves the model internally inconsistent. For example, a call an instant
before maturity removes all credit risk, and the delta hedge is not
self-financing: in the risk-neutral measure, the expected gains of a TF hedge do
not offset the expected default losses (their Table 5).

The hedge model starts from an explicit default event and derives the PDE from a
hedging argument. No part of the value is assigned a discount rate by hand.

## Assumptions

* Default arrives as a Poisson event with intensity (hazard rate) $p(S, t)$.
  Default risk is diversifiable, so the real-world and risk-neutral intensities
  coincide.
* On default the share jumps: $S^+ = S^-(1 - \eta)$, with $0 \le \eta \le 1$.
  $\eta = 0$ is **partial default** (no jump). $\eta = 1$ is **total default** (the
  share becomes worthless).
* On default the holder takes the better of the recovery $RX$ and conversion
  into $\kappa S(1 - \eta)$. Conversion on default is only possible while
  conversion is allowed.

## Pricing equation

With $\tau = T - t$ and

$$
\mathcal{M}V = -V_\tau + \tfrac12\sigma^2S^2V_{SS} + (r + p\eta - q)SV_S - (r + p)V,
$$

the value solves, in the continuation region (AFV eq. 4.6–4.8),

$$
\mathcal{M}V + p\max\big(\kappa S(1-\eta),\, RX\big) = 0,
$$

subject to the constraints of note 0:
$\max(B_p, \kappa S) \le V \le \max(B_c, \kappa S)$. The equation has three
features:

* **drift** $r + p\eta - q$: before default the share must drift up by $p\eta$ to
  compensate for its expected jump;
* **discounting** at $r + p$: the claim disappears at rate $p$;
* **source** $p \max(\cdot)$: what the holder receives on default.

### Special cases

| Case | Equation | Remark |
|---|---|---|
| $p = 0$ | no-default problem | same as TF with $r_c = 0$ (AFV Table 3) |
| $\eta = 1$, $R = 0$ | $\mathcal{M}V = 0$ | no-default problem with $r \to r + p$ (Takahashi et al. 2001, Andersen–Buffum 2003) |
| $\eta = 0$, $R = 0$ | $\mathcal{L}V - p(V - \kappa S) = 0$ | rate $r + p$ where $V \gg \kappa S$, $r$ where $V \approx \kappa S$ (Ayache 2001) |
| straight zero-coupon bond, $X = B$ | $B = F e^{-\int (r + p(1-R))}$ | spread $s = p(1 - R)$ (AFV eq. 3.6) |

## Recovery basis

**`face`** ($X = F$). $X$ is known, so a single linear complementarity problem
(LCP) gives $V$. A risky zero-coupon bond is then worth

$$
F e^{-(r+p)T} + \frac{pRF}{r+p}\left(1 - e^{-(r+p)T}\right).
$$

**`bond_component`** ($X = B$, AFV section 4.2). The holder recovers a fraction of
the bond component of the convertible. $B$ and the equity component $C = V - B$
solve

$$
\mathcal{M}B + pRB = 0, \quad B \le B_c, \qquad
\mathcal{M}C + p\max\big(\kappa S(1-\eta) - RB,\, 0\big) = 0,
$$

with the constraints $B + C \ge \max(B_p, \kappa S)$ and $B + C \le \max(B_c, \kappa S)$.
At maturity $B = F + K_{last}$ and $C = \max(\kappa S - B, 0)$.

With $R = 0$ both bases give the same $V$ (the tests check equality to the last
digit).

## Hazard rate

The hazard rate is constant or depends on the share price (AFV eq. 6.5,
Muromachi 1999):

$$
p(S) = p_0\left(\frac{S}{S_{ref}}\right)^{\alpha},
$$

with $\alpha$ typically between $-1.2$ and $-2.0$, so default becomes more likely as
the share falls. $S_{ref}$ defaults to the conversion price $F/\kappa$. This is a
contract constant, so the hazard curve does not move when the spot is bumped.

**Link with the market spread.** Unless `hazard` is given, $p_0$ is implied from the
market credit spread by $p_0 = r_c/(1 - R)$. This is exact for a straight bond
recovering a fraction of its pre-default value. Two consequences:

* the AFV benchmark ($r_c = 2\%$, $R = 0$) gives $p_0 = 2\%$ directly;
* `credit_rho` of the Greeks engines moves the hazard rate. It is 0 when $p_0$ is
  fixed.

## Numerical method

The grid, time stepping, Rannacher start-up, cell averaging and penalty LCP solver
are those of the TF PDE (note 6). The differences are:

* **Node-wise coefficients.** $p(S)$ enters the drift $\nu_j$ and the discount
  rate $\rho_j$ node by node. `BlackScholesOperator` takes arrays for both; scalars
  give exactly the constant-coefficient case.
* **Upwinding where needed.** With $\alpha < 0$, $p$ grows without bound as
  $S \to 0$, so $p\eta$ can push the cell Péclet number above 1 on the lower part
  of the grid. At those nodes only, the convection term uses a one-sided upwind
  difference, which keeps the scheme monotone. Everywhere else it stays central
  ("central as much as possible", Forsyth and Vetzal). The count of upwinded
  nodes is reported in the diagnostics (`upwind_nodes`).
* **Boundary conditions.** As $S \to 0$: $V_\tau = -(r + p)V + s$. As $S \to \infty$,
  $V$ is linear in $S$, which gives $V_\tau = -(q + p(1-\eta))V + s$. Here $s$ is the
  default source. Both are integrated implicitly over each step, then the
  exercise policy is applied at every node.
* **`face` basis.** Each step is one LCP solved by penalty iteration (with the
  source term), followed by the exercise policy.
* **`bond_component` basis** (AFV algorithm A.2), at each step:
  1. unconstrained $B$, then unconstrained $C$, with the $B$ path as explicit source;
  2. the constraints: $B \leftarrow \min(B, B_c)$ where callable; $B \leftarrow \max(B, B_p - C)$
     where the put dominates conversion, otherwise $C \leftarrow \max(\kappa S - B, C)$;
     then $C \leftarrow \min(C, \max(B_c, \kappa S) - B)$;
  3. $V$ is re-solved as an LCP with $p\max(\kappa S(1-\eta), RB)$ as explicit source;
  4. $B \leftarrow \min(B, V)$, $C = V - B$.

  As AFV note, applying the constraints partly explicitly gives first-order
  convergence in $\Delta\tau$.

## Validation

| Check | Where | Result |
|---|---|---|
| AFV Table 2, partial default ($\eta = 0$) | `tests/regression/test_afv2003.py` | 124.9180 at 6400 × 6400 vs 124.9178 |
| AFV Table 2, total default ($\eta = 1$) | same | Richardson 3200/6400: 122.7313 vs 122.7316 |
| Ordering of AFV Figure 2 | `tests/integration/test_hazard_pde.py` | no default > $\eta = 0$ > TF > $\eta = 1$ |
| AFV Figure 4, $R = 100\%$ above no default | same | both bases |
| $\eta = 1$, $R = 0$ ≡ no default at $r + p$ | same | equal to $10^{-9}$ |
| Zero-coupon closed forms, both bases | same | error $< 10^{-4}$ at 400 × 400 |
| Exercise constraints at $t = 0$ | same | every canonical contract, both bases |

The total-default value converges at first order in $\Delta\tau$ (the gaps between
successive refinements halve). The partial-default value is converged to
$2 \cdot 10^{-4}$ from 800 × 800. AFV find the same pattern.

## Credit part of the Delta

With $\alpha < 0$ the default intensity rises as the share falls, so the bond
floor sinks with the share. Seen from the holder, the convertible is the share plus
a short put whose strike slides down with the spot, and its Delta is higher than
with a credit unrelated to the share. The hedger shorts more shares; the extra
shares hedge the credit as well (the "alpha model" of convertible desks).

`cbresearch.risk.credit_delta(bond, market, model)` measures it. It solves on one
spatial grid, so the differences carry no grid noise:

- `delta_tf`: Tsiveriotis–Fernandes, where the spread discounts the cash flows with
  no link to the share;
- `delta_flat`: the hedge model with $\alpha = 0$, same $p_0$, $\eta$ and $R$;
- `delta`: the hedge model with the given $\alpha$;
- `alpha_slope`: $\partial\Delta/\partial\alpha$, a central bump of $\pm 0.1$.

`alpha_part = delta − delta_flat` is the part due to $\alpha$ (the sliding put).

AFV bond (5 years, σ = 20 %, r = 5 %, spread 2 %), η = 1, R = 40 %, α = −1.2,
800 × 500 grid, Delta in shares per bond (conversion ratio 1):

| Spot | Δ TF | Δ α = 0 | Δ α = −1.2 | α part | ∂Δ/∂α |
|---|---|---|---|---|---|
| 40 | 0.035 | 0.022 | 0.364 | +0.342 | −0.386 |
| 70 | 0.264 | 0.258 | 0.372 | +0.115 | −0.114 |
| 100 | 0.634 | 0.686 | 0.703 | +0.017 | −0.017 |
| 130 | 0.881 | 0.916 | 0.907 | −0.009 | +0.004 |

Out of the money the credit dominates: at 40 the hedge is ten times the TF hedge,
and its Delta no longer falls to zero as the share falls. Near the money the effect
is a few points. Deep in the money it turns slightly negative, because default is
then rarer than at the reference spot and the bond behaves more like the share.
Since $\partial\Delta/\partial\alpha$ is large out of the money, the hedge there is
only as good as $\alpha$ (note 17 on its calibration).

## Limitations

* $p$ depends on $S$ (and optionally on $t$ through the market spread), not on a
  separate stochastic credit factor.
* No limit on conversion rights after default beyond the conversion window, and
  no recovery of accrued interest.
* The delta hedging simulations of AFV section 7 (expected net gain of the hedge
  model is zero, but not for TF) are not reproduced yet.

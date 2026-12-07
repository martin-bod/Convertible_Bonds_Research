# 6. TF PDE solved by Crank–Nicolson

## Variables and equations

With time to maturity $\tau = T - t$ and $x = \ln S$, the operator is
$Lu = \tfrac12\sigma^2u_{xx} + (r - q - \tfrac12\sigma^2)u_x$, with constant
coefficients. The decoupled TF system (note 5) reads

$$
C_\tau = LC - (r + r_c)C, \qquad E_\tau = LE - rE .
$$

## Grid

* **Space**: a uniform grid in $x$ over $\ln S_0 \pm w\,\sigma\sqrt T$ (default
  $w = 6$), extended if needed to cover the conversion strike and the call, put
  and trigger levels. It is shifted so that $S_0$ is a node, so no interpolation
  is needed at the spot.
* **Time**: a uniform grid refined so that every coupon date and every exercise
  boundary is a node (`event_aligned_times`).
* **Discretisation**: central differences for $u_x$ and $u_{xx}$. The cell Péclet
  number $|\nu|\Delta x / \sigma^2$ is reported in the diagnostics. It is far below 1
  in practice, so central differences need no upwinding.

## Time stepping

**θ-scheme.** The scheme is $(I - \theta\Delta\tau A)u^{n+1} = (I + (1-\theta)\Delta\tau A)u^n$,
with $A$ the discrete operator including the discount term. Crank–Nicolson is
$\theta = \tfrac12$. It is second order and unconditionally stable, but it does
not damp high frequencies.

**Two tridiagonal systems per step.** Because $C$ and $E$ decouple, each step solves
one tridiagonal system for $C$ (rate $r + r_c$) and one for $E$ (rate $r$), with
the Thomas algorithm (`scipy.linalg.solve_banded`).

**Rannacher start-up.** The maturity payoff has a kink in $V$ and a *jump* in $C$.
The exercise constraints re-introduce kinks and jumps after every event date.
Crank–Nicolson would carry the resulting high-frequency errors undamped, which
spoils Delta and Gamma. The first `rannacher_steps` (default 2) steps after
maturity and after each event are therefore replaced by two fully implicit
half-steps each (Rannacher 1984).

**Cell averaging at maturity.** The nodal maturity values are replaced by their
averages over the cells $[x_j - \Delta x/2, x_j + \Delta x/2]$. With $k = \ln K$ and
$f_j$ the fraction of cell $j$ above $k$:

$$
C_j = R_c(1 - f_j) + c_{conv} f_j,\qquad
E_j = \frac{\kappa}{\Delta x}\int_{\max(k,\, x_j - \Delta x/2)}^{x_j + \Delta x/2} e^x\,dx .
$$

Together with Rannacher stepping, this restores second-order convergence for
European conversion, where the raw digital $C$ alone would give first order. The
averaging is skipped when a call or put is active at maturity.

## Boundary conditions

Far from the money, diffusion is negligible, so the boundary values follow the
asymptotic ODEs over each step:

* $C$ decays at $r + r_c$ at both ends;
* $E$ decays at $r$ at the lower end, where it is about 0;
* $E$ decays at $q$ at the upper end, where it behaves like the share, about
  $\kappa S e^{-q\tau}$.

The exercise policy is then applied at the boundary nodes as everywhere else.

## Exercise constraints (`ConstraintMethod`)

**`projection`** (explicit constraints). After each time step, the shared policy
is applied to $(V, C)$, which is operator splitting. This is first order in
$\Delta\tau$. It reproduces the "explicit" column of AFV Table 4.

**`implicit`** (default, partially implicit, AFV 2003 appendix A.1). After the
projection, the total value is re-solved as a linear complementarity problem.
Its source term is the *constrained* cash component, taken explicitly:

$$
V_\tau = LV - rV - r_c C, \qquad \underline V \le V \le \overline V,
$$

where $\underline V = \max(V_{conv}, K_p)$ and $\overline V = \max(K_c, V_{conv})$
where a call is active. The problem is solved by the **penalty method** (Forsyth
and Vetzal 2002): nodes that violate an obstacle get the equation
$u = \text{obstacle}$ with weight $1/\text{tol}$, and the active sets are updated
until they no longer change or the relative change is below tol. Three safeguards
make the iteration robust:

* nodes where both obstacles coincide are pinned;
* an active-set hysteresis avoids flip-flopping;
* a 2-cycle detector stops a period-2 oscillation.

The cash component is then capped, $C = \min(C, V)$. Without active constraints
the method reproduces $C + E$ exactly.

## Convergence (see the validation report)

| Contract | Observed order |
|---|---|
| European conversion | 2 in $(\Delta x, \Delta\tau)$ |
| American conversion | about 1 in $\Delta\tau$, small spatial error |
| callable (moving free boundaries, jump in $C$) | about 1, erratic at coarse grids; the implicit method has a smaller error constant than projection |

On the AFV benchmark, the implicit method gives **123.97029** at 6400 × 6400,
against **123.97050** for AFV. The projection method gives 123.99427 at 3200,
against 123.99433 for AFV.

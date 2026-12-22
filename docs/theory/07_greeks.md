# 7. Greeks

## Definitions and units

All Greeks refer to the dirty price of one bond (per 100 of face).

| Greek | Definition | Unit |
|---|---|---|
| delta | $\partial V/\partial S$ | per unit of share price |
| gamma | $\partial^2 V/\partial S^2$ | per unit² of share price |
| vega | $\partial V/\partial\sigma \times 0.01$ | per volatility point |
| theta | $\partial V/\partial t \,/\, 365$ (calendar time passing) | per calendar day |
| rho | $\partial V/\partial r \times 10^{-4}$, $r_c$ fixed | per basis point |
| credit rho | $\partial V/\partial r_c \times 10^{-4}$ | per basis point |

The rho bump keeps $r_c$ fixed, so $y = r + r_c$ moves with $r$. A
"risky-rate-fixed" rho is rho − credit rho.

## Engines

**Analytic** (`BlackScholesApproximation.greeks`): closed-form derivatives of
$B + \kappa C_{BS}$ (note 2).

**Bump and reprice** (`bump_greeks`): central differences for any pricer.
* Delta and Gamma use a relative spot bump $h_S$ (default 1%).
* Vega, rho and credit rho use central bumps.
* Theta comes from repricing the contract rolled forward by one day.

This engine is exact to $O(h^2)$ for smooth closed forms. Applied to trees it is
noisy, because the nodes move with the bumped inputs.

**Trees, Pelsser–Vorst** (`tree_greeks`): the tree is started two steps *before*
$t = 0$, so that level 2 has three nodes around $S_0$, the middle one exactly at
$S_0$. Delta and Gamma come from a non-uniform three-point formula on those nodes
(`three_point_derivatives`). Theta comes from the same node at two different
times. Vega and the rhos are central bumps with the same number of steps.

**PDE** (`pde_greeks`):
* Delta and Gamma from the grid at $t = 0$, using $x = \ln S$:

$$
\Delta = \frac{V_x}{S}, \qquad \Gamma = \frac{V_{xx} - V_x}{S^2},
$$

  with central differences at the spot node.
* Theta from the first two time levels of the same solution, at the spot node.
  Repricing a contract rolled by one day would build a different time grid, whose
  discretisation noise exceeds a one-day theta.
* Vega and the rhos by repricing on the **same spatial grid** (frozen grid), which
  removes the noise a rebuilt grid would add.

**Heston** (`heston_greeks`, Monte Carlo under `MarketData.heston`): central bumps
with common random numbers, as `bump_greeks`, plus the Heston sensitivities of
note 18 (`Greeks.heston`): the Vega split into $\sqrt{v_0}$ and $\sqrt\theta$, the
sensitivities to $\rho$ and $\xi$, and the minimum-variance Delta.

## Checks (`tests/integration/test_greeks.py`)

* The bump engine reproduces the analytic Black–Scholes Greeks.
* On the European bond, the TF trees and the PDE agree with the TF closed form
  (bumped finely). The tolerance on Delta is $10^{-3}$.
* **PDE identity.** In the continuation region the TF PDE gives

  $$
  \Theta_{year} + \tfrac12\sigma^2S^2\Gamma + (r-q)S\Delta - rV - r_c C = 0 .
  $$

  It is checked on the PDE Greeks, with the cash component taken from the same
  solution.
* No-arbitrage bounds for a non-callable bond: $0 \le \Delta \le \kappa$,
  $\Gamma \ge 0$, vega $\ge 0$ and credit rho $\le 0$.

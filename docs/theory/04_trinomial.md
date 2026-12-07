# 4. Trinomial tree

## Geometry

The tree works in $x = \ln S$, with a constant step $\Delta x = \lambda\sigma\sqrt{\Delta t}$
(Boyle 1988 type). With $\nu = r - q - \tfrac12\sigma^2$, the probabilities that
match the mean and second moment of $\Delta x$ over one step are

$$
a = \frac{\sigma^2\Delta t + \nu^2\Delta t^2}{\Delta x^2},\qquad
p_u = \tfrac12\Big(a + \frac{\nu\Delta t}{\Delta x}\Big),\quad
p_m = 1 - a,\quad
p_d = \tfrac12\Big(a - \frac{\nu\Delta t}{\Delta x}\Big).
$$

Level $n$ has $2n+1$ nodes $S_0 e^{j\Delta x}$, $j = -n..n$.

* **Stretch** $\lambda$: $a \approx 1/\lambda^2$. The default $\lambda = \sqrt3$
  gives $p_m \approx 2/3$, which also matches the fourth moment of the Gaussian
  increment to leading order. That makes the scheme more accurate than CRR at
  equal $N$.
* **Positivity**: $\lambda \ge 1$ is needed for $p_m \ge 0$, and $\Delta t$ small
  enough for $p_d \ge 0$. `ArbitrageError` is raised otherwise.

## Relation to finite differences

The trinomial tree is an explicit finite-difference scheme for the Black–Scholes
PDE in $x$, with the time step tied to the space step. It is stable because the
probabilities are non-negative. The same `roll_back` engine, discounting schemes,
exercise policy and Broadie–Detemple smoothing as the CRR tree apply
(`TrinomialPricer`, and `TFTrinomialPricer` for the `tf` scheme).

## Convergence

On the canonical zero-coupon anchor, the smoothed trinomial tree is first order
with an error constant about 200 times smaller than the smoothed CRR tree: its
error at $N = 100$ is already below $10^{-4}$. The limitations for callable bonds
under TF discounting are the same as for CRR (note 3).

# 8. Convergence and validation

## Observed order and Richardson extrapolation (`analytics/convergence.py`)

For a scheme with error $e(h) \approx c\,h^p$, the resolution $N$ is refined by a
constant ratio $\rho$ between runs, usually $\rho = 2$.

With a reference value $V^*$, the observed order is

$$
p_k = \frac{\ln(|e_{k-1}|/|e_k|)}{\ln\rho}.
$$

Without one, it is computed from successive differences
$d_k = V_k - V_{k-1}$:

$$
p_k = \frac{\ln(|d_{k-1}|/|d_k|)}{\ln\rho}.
$$

The Richardson extrapolation is

$$
V^* \approx V_k + \frac{V_k - V_{k-1}}{\rho^{p} - 1}.
$$

It is only meaningful in the asymptotic regime. The report therefore extrapolates
only when the last two observed orders agree (within 0.3). An erratic sequence is
itself a diagnostic: it means the scheme is not yet in its asymptotic regime, or
never reaches one, as with TF trees on callable bonds.

## Validation hierarchy

1. **Analytic anchors**
   * Trees against $B + \kappa C_{BS}$: zero coupon, $r_c = 0$, $q = 0$, so early
     conversion is never optimal.
   * TF trees and the TF PDE against the TF European closed form, with coupons,
     $q > 0$ and $r_c > 0$.
2. **Published benchmark**: AFV (2003), Tables 2–4, for a callable and putable
   coupon bond, with and without default, using both constraint methods.
3. **Cross-model consistency**
   * With $r_c = 0$, all discounting schemes agree, and with $r_c > 0$ they are
     ordered as expected.
   * The TF binomial and trinomial trees agree without calls.
   * The PDE and the trees agree on American and callable bonds, within the
     documented tree error.
   * The `EQUITY` and `CASH` call treatments coincide without calls (visible in
     the frozen values).
4. **No-arbitrage bounds and orderings**
   * $0 \le C \le B$, $E \ge 0$ and $V \ge \max(B, \kappa S)$ without calls,
     tested with `hypothesis` over spot, volatility and spread.
   * Callable ≤ straight, callable-putable ≥ callable, and American ≥ European.
   * Without calls: $0 \le \Delta \le \kappa$, $\Gamma \ge 0$, vega ≥ 0 and
     credit rho ≤ 0.
5. **Frozen values** (`tests/regression/golden_values.json`): 148 values covering
   every engine × canonical contract × market, plus Greeks. They catch *any*
   change in results; the tolerance is $10^{-8}$. Regenerate them only for an
   intended change, and record it in the CHANGELOG:

   ```bash
   PYTHONPATH=src:. python -m tests.regression.golden_cases --write
   ```

## Reproducing the report

```bash
PYTHONPATH=src python scripts/convergence_report.py          # full, about 35 s
PYTHONPATH=src python scripts/convergence_report.py --quick  # smoke run
```

The script writes `docs/research/validation_report.md`, one CSV per study in
`docs/research/data/`, and figures in `docs/research/figures/` (matplotlib
optional). It records the date, the commit and the library versions.

## Summary of the findings

| Engine | Contract | Observed behaviour |
|---|---|---|
| CRR | zero coupon, American | order 1. Smoothing removes the odd–even oscillation and cuts the error about 6 times |
| trinomial ($\lambda=\sqrt3$) | same | order 1, error constant about 200 times smaller than CRR |
| TF trees | European, coupons | converge to the closed form, non-monotone below $10^{-3}$ |
| TF PDE | European, coupons | order 2.0 |
| TF PDE implicit | AFV (callable, putable) | 123.97029 at 6400 vs 123.97050 (AFV) |
| TF PDE projection | AFV | 123.99427 at 3200 vs 123.99433 (AFV) |
| TF trees | callable | erratic, about $O(N^{-1/2})$, about 0.02 above the PDE at $N = 12800$ |
